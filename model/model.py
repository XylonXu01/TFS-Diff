import logging
from collections import OrderedDict

import torch
import torch.nn as nn
import os
import model.networks as networks
from .base_model import BaseModel
logger = logging.getLogger('base')


class DDPM(BaseModel):
    def __init__(self, opt):
        super(DDPM, self).__init__(opt)
        path = opt['path'].get('resume_state')
        state = None
        if path:
            path = os.fspath(path)
            filename = path if path.endswith('.pth') else path + '_gen.pth'
            state = torch.load(filename, map_location='cpu', weights_only=True)
        self.netG = self.set_device(networks.define_G(opt, state))
        self.schedule_phase = None

        if opt['model']['which_model_G'] == 'ddpm':
            network = self.netG.module if isinstance(self.netG, nn.DataParallel) else self.netG
            network.set_loss(self.device)
        phase = 'train' if opt['phase'] == 'train' else 'val'
        schedule = dict(opt['model']['beta_schedule'][phase])
        if state is not None and 'sigma' in state:
            schedule['n_timestep'] = state['sigma'].numel()
        self.set_new_noise_schedule(schedule, schedule_phase=phase)
        if self.opt['phase'] == 'train':
            self.netG.train()
            # find the parameters to optimize
            if opt['model']['finetune_norm']:
                optim_params = []
                for k, v in self.netG.named_parameters():
                    v.requires_grad = False
                    if k.find('transformer') >= 0:
                        v.requires_grad = True
                        v.data.zero_()
                        optim_params.append(v)
                        logger.info(
                            'Params [{:s}] initialized to 0 and will optimize.'.format(k))
            else:
                optim_params = list(self.netG.parameters())

            self.optG = torch.optim.Adam(
                optim_params, lr=opt['train']["optimizer"]["lr"])
            self.log_dict = OrderedDict()
        if state is not None:
            network = self.netG.module if isinstance(self.netG, nn.DataParallel) else self.netG
            network.load_state_dict(state, strict=not opt['model']['finetune_norm'])
            if opt['phase'] == 'train' and not path.endswith('.pth'):
                self.load_optimizer(path)
        self.print_network()

    def feed_data(self, data):
        self.data = self.set_device(data)

    def optimize_parameters(self):
        self.optG.zero_grad()
        # Gather per-sample losses before reducing across devices.
        values = self.netG(self.data)
        if self.opt['model']['which_model_G'] == 'ddpm':
            l_pix = values.sum() / self.data['HR'].numel()
        else:
            l_pix = values.mean()
        l_pix.backward()
        self.optG.step()

        # set log
        self.log_dict['l_pix'] = l_pix.item()

    def test(self, continous=False):
        self.netG.eval()
        with torch.no_grad():
            if isinstance(self.netG, nn.DataParallel):
                self.SR = self.netG.module.super_resolution(
                    self.data, continous)
            else:
                self.SR = self.netG.super_resolution(
                    self.data, continous)
        self.netG.train()

    def sample(self, batch_size=1, continous=False):
        self.netG.eval()
        with torch.no_grad():
            if isinstance(self.netG, nn.DataParallel):
                self.SR = self.netG.module.sample(batch_size, continous)
            else:
                self.SR = self.netG.sample(batch_size, continous)
        self.netG.train()

    def set_new_noise_schedule(self, schedule_opt, schedule_phase='train'):
        if self.schedule_phase is None or self.schedule_phase != schedule_phase:
            self.schedule_phase = schedule_phase
            if isinstance(self.netG, nn.DataParallel):
                self.netG.module.set_new_noise_schedule(
                    schedule_opt, self.device)
            else:
                self.netG.set_new_noise_schedule(schedule_opt, self.device)

    def get_current_log(self):
        return self.log_dict

    # def get_current_visuals(self, need_LR=True, sample=False):
    #     out_dict = OrderedDict()
    #     if sample:
    #         out_dict['SAM'] = self.SR.detach().float().cpu()
    #     else:
    #         out_dict['SR'] = self.SR.detach().float().cpu()
    #         out_dict['INF'] = self.data['SR'].detach().float().cpu()
    #         out_dict['HR'] = self.data['HR'].detach().float().cpu()
    #         if need_LR and 'LR' in self.data:
    #             out_dict['LR'] = self.data['LR'].detach().float().cpu()
    #         else:
    #             out_dict['LR'] = out_dict['INF']
    #     return out_dict
    def get_current_visuals(self, need_LR=True, sample=False):
        out_dict = OrderedDict()
        if sample:
            out_dict['SAM'] = self.SR.detach().float().cpu()
        else:
            out_dict['SR'] = self.SR.detach().float().cpu()
            out_dict['1_INF'] = self.data['1_SR'].detach().float().cpu()
            out_dict['2_INF'] = self.data['2_SR'].detach().float().cpu()
            out_dict['3_INF'] = self.data['3_SR'].detach().float().cpu()
            out_dict['HR'] = self.data['HR'].detach().float().cpu()
            # if need_LR and 'LR' in self.data:
            #     out_dict['LR'] = self.data['LR'].detach().float().cpu()
            # else:
            #     out_dict['LR'] = out_dict['INF']
        return out_dict
    def print_network(self):
        s, n = self.get_network_description(self.netG)
        if isinstance(self.netG, nn.DataParallel):
            net_struc_str = '{} - {}'.format(self.netG.__class__.__name__,
                                             self.netG.module.__class__.__name__)
        else:
            net_struc_str = '{}'.format(self.netG.__class__.__name__)

        logger.info(
            'Network G structure: {}, with parameters: {:,d}'.format(net_struc_str, n))
        logger.info(s)

    def save_network(self, epoch, iter_step):
        gen_path = os.path.join(
            self.opt['path']['checkpoint'], 'I{}_E{}_gen.pth'.format(iter_step, epoch))
        opt_path = os.path.join(
            self.opt['path']['checkpoint'], 'I{}_E{}_opt.pth'.format(iter_step, epoch))
        # gen
        network = self.netG
        if isinstance(self.netG, nn.DataParallel):
            network = network.module
        state_dict = network.state_dict()
        for key, param in state_dict.items():
            state_dict[key] = param.cpu()
        torch.save(state_dict, gen_path)
        # opt
        opt_state = {'epoch': epoch, 'iter': iter_step,
                     'scheduler': None, 'optimizer': None}
        opt_state['optimizer'] = self.optG.state_dict()
        torch.save(opt_state, opt_path)

        logger.info(
            'Saved model in [{:s}] ...'.format(gen_path))

    def load_optimizer(self, prefix):
        state = torch.load(prefix + '_opt.pth', map_location='cpu', weights_only=True)
        self.optG.load_state_dict(state['optimizer'])
        self.begin_step = state['iter']
        self.begin_epoch = state['epoch']
