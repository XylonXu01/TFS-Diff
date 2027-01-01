import functools
import logging
import torch
import torch.nn as nn
from torch.nn import init
from torch.nn import modules
logger = logging.getLogger('base')
####################
# initialize
####################


def weights_init_normal(m, std=0.02):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        init.normal_(m.weight.data, 0.0, std)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('Linear') != -1:
        init.normal_(m.weight.data, 0.0, std)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('BatchNorm2d') != -1:
        init.normal_(m.weight.data, 1.0, std)  # BN also uses norm
        init.constant_(m.bias.data, 0.0)


def weights_init_kaiming(m, scale=1):
    classname = m.__class__.__name__
    if classname.find('Conv2d') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
        m.weight.data *= scale
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('Linear') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
        m.weight.data *= scale
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('BatchNorm2d') != -1:
        init.constant_(m.weight.data, 1.0)
        init.constant_(m.bias.data, 0.0)


def weights_init_orthogonal(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        init.orthogonal_(m.weight.data, gain=1)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('Linear') != -1:
        init.orthogonal_(m.weight.data, gain=1)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('BatchNorm2d') != -1:
        init.constant_(m.weight.data, 1.0)
        init.constant_(m.bias.data, 0.0)


def init_weights(net, init_type='kaiming', scale=1, std=0.02):
    # scale for 'kaiming', std for 'normal'.
    logger.info('Initialization method [{:s}]'.format(init_type))
    if init_type == 'normal':
        weights_init_normal_ = functools.partial(weights_init_normal, std=std)
        net.apply(weights_init_normal_)
    elif init_type == 'kaiming':
        weights_init_kaiming_ = functools.partial(
            weights_init_kaiming, scale=scale)
        net.apply(weights_init_kaiming_)
    elif init_type == 'orthogonal':
        net.apply(weights_init_orthogonal)
    else:
        raise NotImplementedError(
            'initialization method [{:s}] not implemented'.format(init_type))


####################
# define network
####################


def backbone_name(model_config):
    """Read the backbone setting from new and legacy configurations."""
    return model_config.get("backbone", model_config.get("which_model_G", "sr3"))


def build_network(opt, state=None):
    model_config = opt["model"]
    backbone = backbone_name(model_config)
    if backbone == 'ddpm':
        from .ddpm_modules import diffusion, unet
        unet_kwargs = {}
        loss_kwargs = {'loss_type': 'l1'}
        diffusion_cls = diffusion.GaussianDiffusion
    elif backbone == 'sr3':
        from .sr3_modules import diffusion, unet
        from .sr3_modules.fusion import FusionDiffusion
        if state is None:
            fusion = (model_config['unet']['in_channel'] == 12
                      and model_config['diffusion']['conditional'])
        else:
            fusion = 'tmfa.weights.2.weight' in state
        unet_kwargs = {'fusion': fusion}
        loss_kwargs = {'psf_weights': model_config.get('psf_weights')}
        diffusion_cls = FusionDiffusion if fusion else diffusion.GaussianDiffusion
    else:
        raise ValueError("Unsupported diffusion backbone")

    denoiser = unet.UNet(
        in_channel=model_config['unet']['in_channel'],
        out_channel=model_config['unet']['out_channel'],
        norm_groups=model_config['unet'].get('norm_groups') or 32,
        inner_channel=model_config['unet']['inner_channel'],
        channel_mults=model_config['unet']['channel_multiplier'],
        attn_res=model_config['unet']['attn_res'],
        res_blocks=model_config['unet']['res_blocks'],
        dropout=model_config['unet']['dropout'],
        image_size=model_config['diffusion']['image_size'],
        **unet_kwargs,
    )
    network = diffusion_cls(
        denoiser,
        image_size=model_config['diffusion']['image_size'],
        channels=model_config['diffusion']['channels'],
        conditional=model_config['diffusion']['conditional'],
        schedule_opt=model_config['beta_schedule']['train'],
        **loss_kwargs,
    )
    if opt['phase'] == 'train' and state is None:
        init_weights(network, init_type='orthogonal')
    if opt['gpu_ids'] and opt['distributed']:
        assert torch.cuda.is_available()
        network = nn.DataParallel(network)
    return network


# Compatibility with the previous factory name.
define_G = build_network
