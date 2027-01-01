import torch
import data as Data
import model as Model
import argparse
import logging
import core.logger as Logger
import core.metrics as Metrics
from core.wandb_logger import WandbLogger
from tensorboardX import SummaryWriter
import os
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', type=str, default='config/fusion_medical_sr3_128_256.json',
                        help='JSON file for configuration')
    parser.add_argument('-p', '--phase', type=str, choices=['val'], help='val(generation)', default='val')
    parser.add_argument('-gpu', '--gpu_ids', type=str, default=None)
    parser.add_argument('--weights', help='Path to a TFS-Diff .pth file')
    parser.add_argument('--data', help='Directory containing the unpacked dataset')
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--limit', type=int, help='Maximum number of images')
    parser.add_argument('-debug', '-d', action='store_true')
    parser.add_argument('-enable_wandb', action='store_true')
    parser.add_argument('-log_infer', action='store_true')
    
    # parse configs
    args = parser.parse_args()
    opt = Logger.parse(args)
    # Convert to NoneDict, which return None for missing key.
    opt = Logger.dict_to_nonedict(opt)

    if args.weights:
        opt['path']['resume_state'] = args.weights
    dataset_opt = opt['datasets'].get(args.split) or opt['datasets']['val']
    if args.data:
        dataset_opt['dataroot'] = args.data
    if args.limit is not None:
        if args.limit < 1:
            parser.error('--limit must be positive')
        dataset_opt['data_len'] = args.limit
    if not dataset_opt.get('dataroot'):
        parser.error('Set the dataset directory in the config or provide --data')
    if not opt['path'].get('resume_state'):
        parser.error('Set resume_state in the config or provide --weights')

    root = Path(dataset_opt['dataroot'])
    if (args.split == 'test' and not opt['datasets'].get('test') and not args.data
            and not (root / 'splits.json').is_file()):
        parser.error('Provide a test directory or a dataset with splits.json')
    weights = Path(opt['path']['resume_state'])
    for scale in (2, 4, 8):
        if weights.name == f'TFS-Diff-x{scale}.pth':
            resolution = 256 // scale
            if not (root / f'1_lr_{resolution}').is_dir():
                parser.error(f'Expected the x{scale} dataset for {weights.name}')
            dataset_opt.update(l_resolution=resolution, r_resolution=256)
            break
    if not torch.cuda.is_available():
        opt['gpu_ids'] = None
        opt['distributed'] = False

    # logging
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

    Logger.setup_logger(None, opt['path']['log'],
                        'train', level=logging.INFO, screen=True)
    Logger.setup_logger('val', opt['path']['log'], 'val', level=logging.INFO)
    logger = logging.getLogger('base')
    logger.info(Logger.dict2str(opt))
    tb_logger = SummaryWriter(log_dir=opt['path']['tb_logger'])

    # Initialize WandbLogger
    if opt['enable_wandb']:
        wandb_logger = WandbLogger(opt)
    else:
        wandb_logger = None

    # dataset
    val_set = Data.create_dataset(dataset_opt, args.split)
    val_loader = Data.create_dataloader(val_set, dataset_opt, args.split)
    logger.info('Initial Dataset Finished')

    # model
    diffusion = Model.create_model(opt)
    logger.info('Initial Model Finished')

    diffusion.set_new_noise_schedule(
        opt['model']['beta_schedule']['val'], schedule_phase='val')
    
    logger.info('Begin Model Inference.')
    current_step = 0
    current_epoch = 0
    idx = 0

    result_path = '{}'.format(opt['path']['results'])
    os.makedirs(result_path, exist_ok=True)
    for _,  val_data in enumerate(val_loader):
        idx += 1
        diffusion.feed_data(val_data)
        diffusion.test(continous=True)
        visuals = diffusion.get_current_visuals(need_LR=False)

        hr_img = Metrics.tensor2img(visuals['HR'])  # uint8
        fake_VI_img = Metrics.tensor2img(visuals['1_INF'])  # uint8
        fake_IR_img = Metrics.tensor2img(visuals['2_INF'])  # uint8
        third_img = Metrics.tensor2img(visuals['3_INF'])
        # fake_img = Metrics.tensor2img(visuals['SR'])  # uint8
        sr_img_mode = 'grid'
        if sr_img_mode == 'single':
            # single img series
            sr_img = visuals['SR']  # uint8
            sample_num = sr_img.shape[0]
            for iter in range(0, sample_num):
                Metrics.save_img(
                    Metrics.tensor2img(sr_img[iter]), '{}/{}_{}_sr_{}.png'.format(result_path, current_step, idx, iter))
        else:
            # grid img
            sr_img = Metrics.tensor2img(visuals['SR'])  # uint8
            Metrics.save_img(
                sr_img, '{}/{}_{}_sr_process.png'.format(result_path, current_step, idx))
            Metrics.save_img(
                Metrics.tensor2img(visuals['SR'][-1]), '{}/{}_{}_sr.png'.format(result_path, current_step, idx))

        Metrics.save_img(
            hr_img, '{}/{}_{}_hr.png'.format(result_path, current_step, idx))
        Metrics.save_img(
            fake_VI_img, '{}/{}_{}_1_inf.png'.format(result_path, current_step, idx))
        Metrics.save_img(
            fake_IR_img, '{}/{}_{}_2_inf.png'.format(result_path, current_step, idx))
        Metrics.save_img(
            third_img, '{}/{}_{}_3_inf.png'.format(result_path, current_step, idx))

        if wandb_logger and opt['log_infer']:
            wandb_logger.log_eval_data(fake_VI_img, fake_IR_img, Metrics.tensor2img(visuals['SR'][-1]), hr_img)

    if wandb_logger and opt['log_infer']:
        wandb_logger.log_eval_table(commit=True)
