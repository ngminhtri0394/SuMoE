"""
Main training script for Cross-Family Mixture of Expert Tc Prediction.

This script trains the graph neural network model for predicting superconducting
critical temperature with cross-family mixture of expert capabilities.

Usage:
    python main_cross_family.py --run-fold 1 --epochs 150 --batch-size 64
"""

import argparse
import datetime
import itertools
import subprocess
import time
import torch
import numpy as np
from torch_geometric.loader import DataLoader
torch.set_default_dtype(torch.float32)

import os
from logger import FileLogger
from pathlib import Path

from datasets.SuperCon import SC
from features.process_data import get_Path, splitdata
from features.identity_disorder import classify

# AMP
from contextlib import suppress
from timm.utils import NativeScaler

import nets
from nets import model_entrypoint

from timm.utils import ModelEmaV2
from timm.scheduler import create_scheduler
from optim_factory import create_optimizer

from engine import train_one_epoch, train_one_epoch_cross_family, evaluate, evaluate_per_family, compute_stats

# distributed training
import utils
import warnings

warnings.filterwarnings('ignore')
ModelEma = ModelEmaV2


def get_args_parser():
    parser = argparse.ArgumentParser('Cross-Family Mixture of Expert Tc Prediction Training', add_help=False)
    parser.add_argument('--output-dir', type=str, default=None)
    
    # Network architecture
    parser.add_argument('--model-name', type=str, default='graph_attention_transformer_nonlinear_l2_e3_noNorm')
    parser.add_argument('--input-irreps', type=str, default='100x0e')
    parser.add_argument('--radius', type=float, default=8.0)
    parser.add_argument('--num-basis', type=int, default=128)
    parser.add_argument('--output-channels', type=int, default=1)
    
    # Training hyper-parameters
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument('--model-ema', action='store_true')
    parser.add_argument('--no-model-ema', action='store_false', dest='model_ema')
    parser.set_defaults(model_ema=False)
    parser.add_argument('--model-ema-decay', type=float, default=0.9999)
    parser.add_argument('--model-ema-force-cpu', action='store_true', default=False)
    
    # Cross-family mixture of expert parameters
    parser.add_argument('--cross-family', action='store_true', 
                        help='Enable cross-family mixture of expert')
    parser.add_argument('--family-weight', type=float, default=0.1,
                        help='Weight for cross-family mixture of expert loss component')
    
    # Regularization
    parser.add_argument('--drop-path', type=float, default=0.0)
    
    # Optimizer (timm)
    parser.add_argument('--opt', default='adamw', type=str, metavar='OPTIMIZER')
    parser.add_argument('--opt-eps', default=1e-8, type=float, metavar='EPSILON')
    parser.add_argument('--opt-betas', default=None, type=float, nargs='+', metavar='BETA')
    parser.add_argument('--clip-grad', type=float, default=None, metavar='NORM')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M')
    parser.add_argument('--weight-decay', type=float, default=5e-3)
    
    # Learning rate schedule parameters (timm)
    parser.add_argument('--sched', default='cosine', type=str, metavar='SCHEDULER')
    parser.add_argument('--lr', type=float, default=5e-5, metavar='LR')
    parser.add_argument('--lr-noise', type=float, nargs='+', default=None, metavar='pct, pct')
    parser.add_argument('--lr-noise-pct', type=float, default=0.67, metavar='PERCENT')
    parser.add_argument('--lr-noise-std', type=float, default=1.0, metavar='STDDEV')
    parser.add_argument('--warmup-lr', type=float, default=1e-6, metavar='LR')
    parser.add_argument('--min-lr', type=float, default=1e-6, metavar='LR')
    parser.add_argument('--decay-epochs', type=float, default=30, metavar='N')
    parser.add_argument('--warmup-epochs', type=int, default=5, metavar='N')
    parser.add_argument('--cooldown-epochs', type=int, default=10, metavar='N')
    parser.add_argument('--patience-epochs', type=int, default=10, metavar='N')
    parser.add_argument('--decay-rate', '--dr', type=float, default=0.1, metavar='RATE')
    
    # Logging
    parser.add_argument("--print-freq", type=int, default=100)
    
    # Task
    parser.add_argument("--target", type=int, default=0)
    parser.add_argument("--data-path", type=str, default='datasets/SuperCon')
    parser.add_argument('--run-fold', type=int, default=1)
    parser.add_argument('--order-type', type=str, default='all',
                        choices=['all', 'order', 'disorder'])
    parser.add_argument('--feature-type', type=str, default='crystalnet')
    parser.add_argument('--compute-stats', action='store_true', dest='compute_stats')
    parser.set_defaults(compute_stats=False)
    parser.add_argument('--no-standardize', action='store_false', dest='standardize')
    parser.set_defaults(standardize=True)
    parser.add_argument('--loss', type=str, default='l1', choices=['l1', 'l2'])
    
    # Random
    parser.add_argument("--seed", type=int, default=0)
    
    # Data loader config
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument('--pin-mem', action='store_true')
    parser.add_argument('--no-pin-mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)
    
    # AMP
    parser.add_argument('--no-amp', action='store_false', dest='amp')
    parser.set_defaults(amp=False)
    
    # Distributed training parameters
    parser.add_argument('--world_size', default=1, type=int)
    parser.add_argument('--dist_url', default='env://')

    return parser


def main(args):
    """Main training loop for cross-family mixture of expert Tc prediction."""
    
    utils.init_distributed_mode(args)
    is_main_process = (args.rank == 0)
    _log = FileLogger(is_master=is_main_process, is_rank0=is_main_process, output_dir=args.output_dir)
    _log.info(args)
    _log.info('Cross-Family Mixture of Expert for Tc Prediction')
    
    root_path = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(root_path, 'best_models/')

    if not os.path.exists(save_path):
        os.makedirs(save_path, exist_ok=True)

    # Dataset
    data_source = get_Path(args.data_path + '/cif/')

    if args.order_type == 'order':
        order_data, disorder_data = classify(data_source)
        data_source = order_data
        _log.info('Using ordered structures only')
    elif args.order_type == 'disorder':
        order_data, disorder_data = classify(data_source)
        data_source = disorder_data
        _log.info('Using disordered structures only')
    elif args.order_type == 'all':  
        _log.info('Using all structures (ordered + disordered)')
    else:
        raise ValueError('Please input the correct order_type: all, order, or disorder')

    fold_num = 10
    train_idx, valid_idx, test_idx = splitdata(data_source, fold_num, args.run_fold)
    
    train = [data_source[i] for i in train_idx]
    valid = [data_source[i] for i in valid_idx]
    test = [data_source[i] for i in test_idx]

    _log.info(f'Fold {args.run_fold}: Train={len(train)}, Valid={len(valid)}, Test={len(test)}')

    train_dataset = SC(args.data_path, 'train', train, args.run_fold, feature_type=args.feature_type)
    val_dataset = SC(args.data_path, 'valid', valid, args.run_fold, feature_type=args.feature_type)
    test_dataset = SC(args.data_path, 'test', test, args.run_fold, feature_type=args.feature_type)

    _log.info('Training set mean: {:.4f}, std: {:.4f}'.format(
            train_dataset.mean(args.target), train_dataset.std(args.target)))
    
    # Calculate dataset stats for normalization
    task_mean, task_std = 0, 1
    if args.standardize:
        task_mean, task_std = train_dataset.mean(args.target), train_dataset.std(args.target)
    norm_factor = [task_mean, task_std]
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _log.info(f'Using device: {device}')
    
    # Network
    create_model = model_entrypoint(args.model_name)
    model = create_model(
        irreps_in=args.input_irreps, 
        radius=args.radius, 
        num_basis=args.num_basis, 
        out_channels=args.output_channels, 
        task_mean=task_mean, 
        task_std=task_std, 
        atomref=None,
        drop_path=args.drop_path
    )
    _log.info(model)
    model = model.to(device)
    
    model_ema = None
    if args.model_ema:
        model_ema = ModelEma(
            model,
            decay=args.model_ema_decay,
            device='cpu' if args.model_ema_force_cpu else None
        )

    # Distributed training
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.local_rank])

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    _log.info(f'Number of trainable parameters: {n_parameters:,}')
    
    # Optimizer and LR Scheduler
    optimizer = create_optimizer(args=args, model=model)
    lr_scheduler, _ = create_scheduler(args, optimizer)
    
    if args.loss == 'l1':
        criterion = torch.nn.L1Loss()
    elif args.loss == 'l2':
        criterion = torch.nn.MSELoss()
    else:
        raise ValueError(f'Unknown loss: {args.loss}')

    # AMP setup
    amp_autocast = suppress
    loss_scaler = None
    if args.amp:
        amp_autocast = torch.cuda.amp.autocast
        loss_scaler = NativeScaler()
    
    # Data Loader
    if args.distributed:
        sampler_train = torch.utils.data.DistributedSampler(
            train_dataset, num_replicas=utils.get_world_size(), 
            rank=utils.get_rank(), shuffle=True
        )
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, 
            sampler=sampler_train, num_workers=args.workers, 
            pin_memory=args.pin_mem, drop_last=True
        )
    else:
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, 
            shuffle=True, num_workers=args.workers, 
            pin_memory=args.pin_mem, drop_last=True
        )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, num_workers=args.workers)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, num_workers=args.workers)
    
    # Compute stats if requested
    if args.compute_stats:
        compute_stats(train_loader, max_radius=args.radius, logger=_log, print_freq=args.print_freq)
        return

    best_epoch, best_train_err, best_val_err, best_test_err = 0, float('inf'), float('inf'), float('inf')
    best_ema_epoch, best_ema_val_err, best_ema_test_err = 0, float('inf'), float('inf')
    
    _log.info('Starting training...')
    _log.info(f'Cross-family mixture of expert: {args.cross_family}')
    
    for epoch in range(args.epochs):
        epoch_start_time = time.perf_counter()
        lr_scheduler.step(epoch)

        if args.distributed:
            train_loader.sampler.set_epoch(epoch)
        
        # Training with or without cross-family mixture of expert
        if args.cross_family:
            train_err = train_one_epoch_cross_family(
                model=model, criterion=criterion, norm_factor=norm_factor,
                target=args.target, data_loader=train_loader, optimizer=optimizer,
                device=device, epoch=epoch, family_weight=args.family_weight,
                model_ema=model_ema, amp_autocast=amp_autocast, loss_scaler=loss_scaler,
                print_freq=args.print_freq, logger=_log
            )
        else:
            train_err = train_one_epoch(
                model=model, criterion=criterion, norm_factor=norm_factor,
                target=args.target, data_loader=train_loader, optimizer=optimizer,
                device=device, epoch=epoch, model_ema=model_ema, 
                amp_autocast=amp_autocast, loss_scaler=loss_scaler,
                print_freq=args.print_freq, logger=_log
            )
        
        val_err, val_loss = evaluate(
            model, norm_factor, args.target, val_loader, device, 
            amp_autocast=amp_autocast, print_freq=args.print_freq, logger=_log
        )
        
        test_err, test_loss = evaluate(
            model, norm_factor, args.target, test_loader, device, 
            amp_autocast=amp_autocast, print_freq=args.print_freq, logger=_log
        )
        
        # Record the best results
        if val_err < best_val_err:
            best_val_err = val_err
            best_test_err = test_err
            best_train_err = train_err
            best_epoch = epoch
            if best_test_err < 100:
                torch.save(model, save_path + str(args.run_fold) + '_save.pt')
                _log.info(f'Saved best model at epoch {epoch}')

        # Print MAE
        info_str = f'Epoch: [{epoch}] train MAE: {train_err:.5f}, '
        info_str += f'val MAE: {val_err:.5f}, '
        info_str += f'test MAE: {test_err:.5f}, '
        info_str += f'Time: {time.perf_counter() - epoch_start_time:.2f}s'
        _log.info(info_str)
        
        info_str = f'Best -- epoch={best_epoch}, train MAE: {best_train_err:.5f}, '
        info_str += f'val MAE: {best_val_err:.5f}, test MAE: {best_test_err:.5f}\n'
        _log.info(info_str)
        
        # Evaluation with EMA
        if model_ema is not None:
            ema_val_err, _ = evaluate(
                model_ema.module, norm_factor, args.target, val_loader, device, 
                amp_autocast=amp_autocast, print_freq=args.print_freq, logger=_log
            )
            
            ema_test_err, _ = evaluate(
                model_ema.module, norm_factor, args.target, test_loader, device, 
                amp_autocast=amp_autocast, print_freq=args.print_freq, logger=_log
            )
            
            if ema_val_err < best_ema_val_err:
                best_ema_val_err = ema_val_err
                best_ema_test_err = ema_test_err
                best_ema_epoch = epoch

            _log.info(f'Epoch: [{epoch}] EMA val MAE: {ema_val_err:.5f}, EMA test MAE: {ema_test_err:.5f}')
            _log.info(f'Best EMA -- epoch={best_ema_epoch}, val MAE: {best_ema_val_err:.5f}, test MAE: {best_ema_test_err:.5f}\n')
    
    _log.info(f'\nFold {args.run_fold} Final Results:')
    _log.info(f'Best Epoch: {best_epoch}')
    _log.info(f'Best Test MAE: {best_test_err:.5f}')
    
    # Evaluate per-family performance
    _log.info('\nPer-family performance on test set:')
    family_metrics = evaluate_per_family(
        model, norm_factor, args.target, test_loader, device, amp_autocast=amp_autocast
    )
    for family, mae in sorted(family_metrics.items()):
        _log.info(f'  Family {family}: MAE = {mae:.5f}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser('Cross-Family Mixture of Expert Tc Prediction Training', parents=[get_args_parser()])
    args = parser.parse_args()      
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
