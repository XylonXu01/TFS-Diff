"""Tri-modal conditioning and reverse diffusion for TFS-Diff."""

import torch
from torch import nn

from .diffusion import GaussianDiffusion, make_beta_schedule


class TMFA(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(9, 9 // 4),
            nn.ReLU(),
            nn.Linear(9 // 4, 9),
            nn.Sigmoid(),
        )

    def forward(self, inputs):
        return inputs * self.weights(inputs)[:, :, None, None]


class FusionDiffusion(GaussianDiffusion):
    def __init__(self, denoise_fn, **kwargs):
        super().__init__(denoise_fn, **kwargs)
        self.tmfa = TMFA()

    @property
    def sqrt_alphas_cumprod_prev(self):
        return self.levels

    @property
    def num_timesteps(self):
        return self.sigma.numel()

    def set_new_noise_schedule(self, schedule_opt, device):
        betas = torch.as_tensor(make_beta_schedule(**schedule_opt), dtype=torch.float64)
        alpha = 1 - betas
        cumulative = alpha.cumprod(0)
        prev = torch.cat((torch.ones_like(cumulative[:1]), cumulative[:-1]))
        buffers = {
            "levels": torch.cat((prev[:1], cumulative)).sqrt(),
            "residual": (1 - cumulative).sqrt(),
            "coef_start": betas * prev.sqrt() / (1 - cumulative),
            "coef_noisy": (1 - prev) * alpha.sqrt() / (1 - cumulative),
            "sigma": (betas * (1 - prev) / (1 - cumulative)).sqrt(),
        }
        for name, value in buffers.items():
            self.register_buffer(name, value.float().to(device))

    def super_resolution(self, x_in, continous=False):
        return self.sample(x_in["1_2_3_SR"], keep_intermediate=continous)

    def _posterior_mean(self, condition, image, coefficients):
        level, residual, coef_start, coef_noisy = coefficients.unbind()
        inputs = torch.cat((condition, image), dim=1)
        prediction = self.denoise_fn(inputs, level.expand(len(image), 1))
        clean = ((image - residual * prediction.float()) / level).clamp(-1, 1)
        return coef_start * clean + coef_noisy * image

    @torch.inference_mode()
    def sample(self, inputs, generator=None, *, keep_intermediate=False):
        condition = self.tmfa(inputs)
        shape = (len(inputs), 3, *inputs.shape[-2:])
        image = torch.randn(shape, device=inputs.device, generator=generator)
        noise = torch.empty_like(image)
        schedule = torch.stack(
            (self.levels[1:], self.residual, self.coef_start, self.coef_noisy), dim=1
        )
        frames = [inputs[:, :3]] if keep_intermediate else None
        interval = max(self.num_timesteps // 10, 1)
        for t in reversed(range(self.num_timesteps)):
            mean = self._posterior_mean(condition, image, schedule[t])
            if t:
                torch.randn(shape, out=noise, generator=generator)
                noise.mul_(self.sigma[t])
                torch.add(mean, noise, out=image)
            else:
                image.copy_(mean)
            if keep_intermediate and t % interval == 0:
                frames.append(image.clone())
        return torch.cat(frames, dim=0) if keep_intermediate else image
