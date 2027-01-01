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
import numpy as np

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=MODEL_NAME)
    parser.add_argument('-c', '--config', type=str, default='config/fusion_medical_sr3_16_128.json',
                        help='JSON file for configuration')
    parser.add_argument('-p', '--phase', type=str, choices=['train', 'val'],
                        help='Run either train(training) or val(generation)', default='train')
    parser.add_argument('-gpu', '--gpu_ids', type=str, default=None)
    parser.add_argument('-debug', '-d', action='store_true')
    parser.add_argument('-enable_wandb', action='store_true')
    parser.add_argument('-log_wandb_ckpt', action='store_true')
    parser.add_argument('-log_eval', action='store_true')

    # parse configs
    args = parser.parse_args()
    opt = log_utils.parse(args)
    # Convert to NoneDict, which return None for missing key.
    opt = log_utils.dict_to_nonedict(opt)

    # logging
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    if torch.backends.cudnn.is_available():
        print("cuDNN is available.")
    else:
        print("cuDNN is not available.")
        
    log_utils.setup_logger(None, opt['path']['log'],
                        'train', level=logging.INFO, screen=True)
    log_utils.setup_logger('val', opt['path']['log'], 'val', level=logging.INFO)
    logger = logging.getLogger('base')
    logger.info(log_utils.dict2str(opt))
    tb_logger = SummaryWriter(log_dir=opt['path']['tb_logger'])

    # Initialize WandbLogger
    if opt['enable_wandb']:
        import wandb
        wandb_logger = WandbLogger(opt)
        wandb.define_metric('validation/val_step')
        wandb.define_metric('epoch')
        wandb.define_metric("validation/*", step_metric="val_step")
        val_step = 0
    else:
        wandb_logger = None

    # dataset
    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'train' and args.phase != 'val':
            train_set = data.create_dataset(dataset_opt, phase)
            train_loader = data.create_dataloader(
                train_set, dataset_opt, phase)
        elif phase == 'val':
            val_set = data.create_dataset(dataset_opt, phase)
            val_loader = data.create_dataloader(
                val_set, dataset_opt, phase)
    logger.info('Initial Dataset Finished')

    # model
    tfs_diff = create_model(opt)
    logger.info('%s initialized', MODEL_NAME)

    # Train
    current_step = tfs_diff.begin_step
    current_epoch = tfs_diff.begin_epoch
    n_iter = opt['train']['n_iter']

    if opt['path']['resume_state']:
        logger.info('Resuming training from epoch: {}, iter: {}.'.format(
            current_epoch, current_step))

    tfs_diff.set_new_noise_schedule(
        opt['model']['beta_schedule'][opt['phase']], schedule_phase=opt['phase'])
    if opt['phase'] == 'train':
        while current_step < n_iter:
            current_epoch += 1
            for train_batch in train_loader:
                current_step += 1
                if current_step > n_iter:
                    break
                tfs_diff.feed_data(train_batch)
                tfs_diff.optimize_parameters()
                # log
                if current_step % opt['train']['print_freq'] == 0:
                    logs = tfs_diff.get_current_log()
                    message = '<epoch:{:3d}, iter:{:8,d}> '.format(
                        current_epoch, current_step)
                    for k, v in logs.items():
                        message += '{:s}: {:.4e} '.format(k, v)
                        tb_logger.add_scalar(k, v, current_step)
                    logger.info(message)

                    if wandb_logger:
                        wandb_logger.log_metrics(logs)

                # validation
                if current_step % opt['train']['val_freq'] == 0:
                    avg_psnr = 0.0
                    sample_index = 0
                    result_path = '{}/{}'.format(opt['path']
                                                 ['results'], current_epoch)
                    os.makedirs(result_path, exist_ok=True)

                    tfs_diff.set_new_noise_schedule(
                        opt['model']['beta_schedule']['val'], schedule_phase='val')
                    for validation_batch in val_loader:
                        sample_index += 1
                        tfs_diff.feed_data(validation_batch)
                        tfs_diff.test(keep_intermediate=False)
                        visuals = tfs_diff.get_current_visuals()
                        fused_image = metrics.tensor2img(visuals['SR'])  # uint8
                        reference_image = metrics.tensor2img(visuals['HR'])  # uint8
                        img1 = metrics.tensor2img(visuals["img1"])
                        img2 = metrics.tensor2img(visuals["img2"])
                        img3 = metrics.tensor2img(visuals["img3"])
                        prefix = f'{result_path}/{current_step}_{sample_index}'
                        metrics.save_img(reference_image, f'{prefix}_hr.png')
                        metrics.save_img(fused_image, f'{prefix}_sr.png')
                        for index, modality_image in enumerate((img1, img2, img3), start=1):
                            metrics.save_img(modality_image, f'{prefix}_{index}.png')
                        metrics.save_img(img3, f'{prefix}_inf.png')
                        comparison = np.concatenate(
                            [img1, img2, img3, fused_image, reference_image], axis=1
                        )
                        tb_logger.add_image(
                            f'Iter_{current_step}', comparison.transpose(2, 0, 1), sample_index
                        )
                        avg_psnr += metrics.calculate_psnr(
                            fused_image, reference_image)

                        if wandb_logger:
                            wandb_logger.log_image(
                                f'validation_{sample_index}',
                                comparison
                            )

                    avg_psnr = avg_psnr / sample_index
                    tfs_diff.set_new_noise_schedule(
                        opt['model']['beta_schedule']['train'], schedule_phase='train')
                    # log
                    logger.info('# Validation # PSNR: {:.4e}'.format(avg_psnr))
                    logger_val = logging.getLogger('val')  # validation logger
                    logger_val.info('<epoch:{:3d}, iter:{:8,d}> psnr: {:.4e}'.format(
                        current_epoch, current_step, avg_psnr))
                    # tensorboard logger
                    tb_logger.add_scalar('psnr', avg_psnr, current_step)

                    if wandb_logger:
                        wandb_logger.log_metrics({
                            'validation/val_psnr': avg_psnr,
                            'validation/val_step': val_step
                        })
                        val_step += 1

                if current_step % opt['train']['save_checkpoint_freq'] == 0:
                    logger.info('Saving models and training states.')
                    tfs_diff.save_network(current_epoch, current_step)

                    if wandb_logger and opt['log_wandb_ckpt']:
                        wandb_logger.log_checkpoint(current_epoch, current_step)

            if wandb_logger:
                wandb_logger.log_metrics({'epoch': current_epoch-1})

        # save model
        logger.info('End of training.')
    else:
        logger.info('Begin Model Evaluation.')
        avg_psnr = 0.0
        avg_ssim = 0.0
        sample_index = 0
        result_path = '{}'.format(opt['path']['results'])
        os.makedirs(result_path, exist_ok=True)
        for validation_batch in val_loader:
            sample_index += 1
            tfs_diff.feed_data(validation_batch)
            tfs_diff.test(keep_intermediate=True)
            visuals = tfs_diff.get_current_visuals()

            reference_image = metrics.tensor2img(visuals['HR'])  # uint8
            img1 = metrics.tensor2img(visuals["img1"])
            img2 = metrics.tensor2img(visuals["img2"])
            img3 = metrics.tensor2img(visuals["img3"])
            fused_image = metrics.tensor2img(visuals['SR'][-1])
            sampling_grid = metrics.tensor2img(visuals['SR'])
            prefix = f'{result_path}/{current_step}_{sample_index}'
            metrics.save_img(sampling_grid, f'{prefix}_sr_process.png')
            metrics.save_img(fused_image, f'{prefix}_sr.png')
            metrics.save_img(reference_image, f'{prefix}_hr.png')
            for index, modality_image in enumerate((img1, img2, img3), start=1):
                metrics.save_img(modality_image, f'{prefix}_{index}_inf.png')
                low_res_key = f'{index}_LR'
                if low_res_key in visuals:
                    low_res_image = metrics.tensor2img(visuals[low_res_key])
                    metrics.save_img(low_res_image, f'{prefix}_{index}_lr.png')

            eval_psnr = metrics.calculate_psnr(fused_image, reference_image)
            eval_ssim = metrics.calculate_ssim(fused_image, reference_image)

            avg_psnr += eval_psnr
            avg_ssim += eval_ssim

            if wandb_logger and opt['log_eval']:
                wandb_logger.log_eval_data(
                    img1, img2, img3, fused_image, reference_image, eval_psnr, eval_ssim
                )

        avg_psnr = avg_psnr / sample_index
        avg_ssim = avg_ssim / sample_index

        # log
        logger.info('# Validation # PSNR: {:.4e}'.format(avg_psnr))
        logger.info('# Validation # SSIM: {:.4e}'.format(avg_ssim))
        logger_val = logging.getLogger('val')  # validation logger
        logger_val.info('<epoch:{:3d}, iter:{:8,d}> psnr: {:.4e}, ssim：{:.4e}'.format(
            current_epoch, current_step, avg_psnr, avg_ssim))

        if wandb_logger:
            if opt['log_eval']:
                wandb_logger.log_eval_table()
            wandb_logger.log_metrics({
                'PSNR': float(avg_psnr),
                'SSIM': float(avg_ssim)
            })
