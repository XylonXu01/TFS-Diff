import logging
from collections import OrderedDict

import torch
import torch.nn as nn
import os
from . import networks
from .base_model import BaseModel
logger = logging.getLogger('base')


MODEL_NAME = "TFS-Diff"


class TFSDiff(BaseModel):
    """TFS-Diff for tri-modal image fusion and super-resolution."""

    name = MODEL_NAME

    def __init__(self, opt):
        super().__init__(opt)
        path = opt['path'].get('resume_state')
        state = None
        if path:
            path = os.fspath(path)
            filename = path if path.endswith('.pth') else path + '_gen.pth'
            state = torch.load(filename, map_location='cpu', weights_only=True)
        self.network = self.set_device(networks.build_network(opt, state))
        self.schedule_phase = None

        self.backbone = networks.backbone_name(opt['model'])
        if self.backbone == 'ddpm':
            self.unwrapped_network.set_loss(self.device)
        phase = 'train' if opt['phase'] == 'train' else 'val'
        schedule = dict(opt['model']['beta_schedule'][phase])
        if state is not None and 'sigma' in state:
            schedule['n_timestep'] = state['sigma'].numel()
        self.set_new_noise_schedule(schedule, schedule_phase=phase)
        if self.opt['phase'] == 'train':
            self.network.train()
            # find the parameters to optimize
            if opt['model']['finetune_norm']:
                trainable_parameters = []
                for name, parameter in self.network.named_parameters():
                    parameter.requires_grad = False
                    if 'transformer' in name:
                        parameter.requires_grad = True
                        parameter.data.zero_()
                        trainable_parameters.append(parameter)
                        logger.info(
                            'Params [{:s}] initialized to 0 and will optimize.'.format(name))
            else:
                trainable_parameters = list(self.network.parameters())

            self.optimizer = torch.optim.Adam(
                trainable_parameters, lr=opt['train']["optimizer"]["lr"])
            self.log_dict = OrderedDict()
        if state is not None:
            self.unwrapped_network.load_state_dict(state, strict=not opt['model']['finetune_norm'])
            if opt['phase'] == 'train' and not path.endswith('.pth'):
                self.load_optimizer(path)
        self.print_network()

    @property
    def unwrapped_network(self):
        if isinstance(self.network, nn.DataParallel):
            return self.network.module
        return self.network

    # Preserve existing callers without changing any state_dict keys.
    netG = property(lambda self: self.network)
    optG = property(lambda self: self.optimizer)
    SR = property(lambda self: self.fused_output)

    def feed_data(self, data):
        self.data = self.set_device(data)

    def optimize_parameters(self):
        self.optimizer.zero_grad()
        # Gather per-sample losses before reducing across devices.
        loss_values = self.network(self.data)
        if self.backbone == 'ddpm':
            loss = loss_values.sum() / self.data['HR'].numel()
        else:
            loss = loss_values.mean()
        loss.backward()
        self.optimizer.step()

        # set log
        self.log_dict['l_pix'] = loss.item()

    @torch.no_grad()
    def test(self, keep_intermediate=False, *, continous=None):
        if continous is not None:  # Legacy keyword.
            keep_intermediate = continous
        self.network.eval()
        self.fused_output = self.unwrapped_network.super_resolution(
            self.data, keep_intermediate
        )
        self.network.train()

    @torch.no_grad()
    def sample(self, batch_size=1, keep_intermediate=False, *, continous=None):
        if continous is not None:
            keep_intermediate = continous
        self.network.eval()
        self.fused_output = self.unwrapped_network.sample(batch_size, keep_intermediate)
        self.network.train()

    def set_new_noise_schedule(self, schedule_opt, schedule_phase='train'):
        if self.schedule_phase != schedule_phase:
            self.unwrapped_network.set_new_noise_schedule(schedule_opt, self.device)
            self.schedule_phase = schedule_phase

    def get_current_log(self):
        return self.log_dict

    def get_current_visuals(self, need_LR=True, sample=False):
        output = self.fused_output.detach().float().cpu()
        if sample:
            return OrderedDict(SAM=output)
        images = OrderedDict(SR=output)
        for index in (1, 2, 3):
            image = self.data[f"{index}_SR"].detach().float().cpu()
            images[f"img{index}"] = image
            images[f"{index}_INF"] = image  # Original visualization key.
            low_res_key = f"{index}_LR"
            if need_LR and low_res_key in self.data:
                images[low_res_key] = self.data[low_res_key].detach().float().cpu()
        images["HR"] = self.data["HR"].detach().float().cpu()
        return images

    def print_network(self):
        description, parameter_count = self.get_network_description(self.network)
        logger.info("%s (%s), %s parameters", self.name,
                    type(self.unwrapped_network).__name__, f"{parameter_count:,}")
        logger.info(description)

    def save_network(self, epoch, iter_step):
        weights_path = os.path.join(
            self.opt['path']['checkpoint'], 'I{}_E{}_gen.pth'.format(iter_step, epoch))
        optimizer_path = os.path.join(
            self.opt['path']['checkpoint'], 'I{}_E{}_opt.pth'.format(iter_step, epoch))
        state_dict = self.unwrapped_network.state_dict()
        for key, param in state_dict.items():
            state_dict[key] = param.cpu()
        torch.save(state_dict, weights_path)
        # opt
        optimizer_state = {'epoch': epoch, 'iter': iter_step,
                     'scheduler': None, 'optimizer': None}
        optimizer_state['optimizer'] = self.optimizer.state_dict()
        torch.save(optimizer_state, optimizer_path)

        logger.info(
            'Saved model in [{:s}] ...'.format(weights_path))

    def load_optimizer(self, prefix):
        state = torch.load(prefix + '_opt.pth', map_location='cpu', weights_only=True)
        self.optimizer.load_state_dict(state['optimizer'])
        self.begin_step = state['iter']
        self.begin_epoch = state['epoch']


# Historical import path for downstream users.
DDPM = TFSDiff
