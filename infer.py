import torch
import data
from model import MODEL_NAME, create_model
import argparse
import logging
from core import logger as log_utils
from core import metrics
from core.wandb_logger import WandbLogger
from tensorboardX import SummaryWriter
import os
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=MODEL_NAME)
    parser.add_argument('-c', '--config', type=str, default='config/fusion_medical_sr3_128_256.json',
                        help='JSON file for configuration')
    parser.add_argument('-p', '--phase', type=str, choices=['val'], help='val(generation)', default='val')
    parser.add_argument('-gpu', '--gpu_ids', type=str, default=None)
    parser.add_argument('--weights', help=f'Path to a {MODEL_NAME} .pth file')
    parser.add_argument('--data', help='Directory containing the unpacked dataset')
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--limit', type=int, help='Maximum number of images')
    parser.add_argument('-debug', '-d', action='store_true')
    parser.add_argument('-enable_wandb', action='store_true')
    parser.add_argument('-log_infer', action='store_true')
    
    # parse configs
    args = parser.parse_args()
    opt = log_utils.parse(args)
    # Convert to NoneDict, which return None for missing key.
    opt = log_utils.dict_to_nonedict(opt)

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
        if weights.name == f'{MODEL_NAME}-x{scale}.pth':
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

    log_utils.setup_logger(None, opt['path']['log'],
                        'train', level=logging.INFO, screen=True)
    log_utils.setup_logger('val', opt['path']['log'], 'val', level=logging.INFO)
    logger = logging.getLogger('base')
    logger.info(log_utils.dict2str(opt))
    tb_logger = SummaryWriter(log_dir=opt['path']['tb_logger'])

    # Initialize WandbLogger
    if opt['enable_wandb']:
        wandb_logger = WandbLogger(opt)
    else:
        wandb_logger = None

    # dataset
    inference_dataset = data.create_dataset(dataset_opt, args.split)
    inference_loader = data.create_dataloader(inference_dataset, dataset_opt, args.split)
    logger.info('Initial Dataset Finished')

    # model
    tfs_diff = create_model(opt)
    logger.info('%s initialized', MODEL_NAME)

    tfs_diff.set_new_noise_schedule(
        opt['model']['beta_schedule']['val'], schedule_phase='val')
    
    logger.info('Begin Model Inference.')
    result_path = Path(opt['path']['results'])
    result_path.mkdir(parents=True, exist_ok=True)
    for sample_index, input_batch in enumerate(inference_loader, start=1):
        tfs_diff.feed_data(input_batch)
        tfs_diff.test(keep_intermediate=True)
        images = tfs_diff.get_current_visuals(need_LR=False)

        reference_image = metrics.tensor2img(images['HR'])
        fused_image = metrics.tensor2img(images['SR'][-1])
        sampling_grid = metrics.tensor2img(images['SR'])
        img1 = metrics.tensor2img(images["img1"])
        img2 = metrics.tensor2img(images["img2"])
        img3 = metrics.tensor2img(images["img3"])

        # Preserve output filenames used by eval.py and existing scripts.
        prefix = result_path / f'0_{sample_index}'
        metrics.save_img(sampling_grid, f'{prefix}_sr_process.png')
        metrics.save_img(fused_image, f'{prefix}_sr.png')
        metrics.save_img(reference_image, f'{prefix}_hr.png')
        for index, modality_image in enumerate((img1, img2, img3), start=1):
            metrics.save_img(modality_image, f'{prefix}_{index}_inf.png')

        if wandb_logger and opt['log_infer']:
            wandb_logger.log_eval_data(img1, img2, img3, fused_image, reference_image)

    if wandb_logger and opt['log_infer']:
        wandb_logger.log_eval_table(commit=True)
