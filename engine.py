"""
Training and evaluation engine for Cross-Family Mixture of Expert Tc Prediction.

Contains training loops, evaluation functions, and utility classes for
tracking metrics during cross-family mixture of expert training.
"""

import torch
from typing import Iterable, Optional
from timm.utils import accuracy, ModelEmaV2, dispatch_clip_grad
import time
from torch_cluster import radius_graph
import torch_geometric

ModelEma = ModelEmaV2


class AverageMeter:
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def train_one_data(model: torch.nn.Module, criterion: torch.nn.Module,
                    norm_factor: list,
                    x, y, batch, edge_occu,
                    edge_src, edge_dst, edge_vec, edge_attr, edge_num,
                    optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int,
                    amp_autocast=None,
                    loss_scaler=None,
                    clip_grad=None,
                    print_freq: int = 100,
                    logger=None):
    """Train on a single data sample - useful for debugging and testing."""
    model.train()
    criterion.train()

    mae_metric = AverageMeter()
    start_time = time.perf_counter()

    task_mean = norm_factor[0]
    task_std = norm_factor[1]

    with amp_autocast():
        pred = model(batch=batch,
            edge_occu=edge_occu, f_in=x, edge_src=edge_src, edge_dst=edge_dst, edge_attr=edge_attr,
            edge_vec=edge_vec, edge_num=edge_num)

        pred = pred.squeeze()
        loss = criterion(pred, (y - task_mean) / task_std)
    optimizer.zero_grad()
    if loss_scaler is not None:
        loss_scaler(loss, optimizer, parameters=model.parameters())
    else:
        loss.backward()
        if clip_grad is not None:
            dispatch_clip_grad(model.parameters(),
                value=clip_grad, mode='norm')
        optimizer.step()
    y_pred = pred.detach() * task_std + task_mean
    y_true = y

    mae_metric.update(torch.mean(torch.abs(y_pred - y_true)).item(), n=1)
    return mae_metric.avg


def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    norm_factor: list, 
                    target: int,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, 
                    model_ema: Optional[ModelEma] = None,  
                    amp_autocast=None,
                    loss_scaler=None,
                    clip_grad=None,
                    print_freq: int = 100, 
                    logger=None):
    """
    Train the model for one epoch on the superconductor dataset.
    
    Args:
        model: The neural network model
        criterion: Loss function
        norm_factor: [mean, std] for target normalization
        target: Target column index
        data_loader: Training data loader
        optimizer: Optimizer
        device: Training device
        epoch: Current epoch number
        model_ema: Optional exponential moving average model
        amp_autocast: Automatic mixed precision context
        loss_scaler: Loss scaler for AMP
        clip_grad: Gradient clipping value
        print_freq: Logging frequency
        logger: Logger instance
        
    Returns:
        Average MAE for the epoch
    """
    model.train()
    criterion.train()
    
    loss_metric = AverageMeter()
    mae_metric = AverageMeter()

    start_time = time.perf_counter()
    
    task_mean = norm_factor[0]
    task_std = norm_factor[1]

    for step, data in enumerate(data_loader):
        data = data.to(device)
        with amp_autocast():
            pred = model(batch=data.batch, 
                edge_occu=data.edge_occu, f_in=data.x, edge_src=data.edge_src, edge_dst=data.edge_dst, edge_attr=data.edge_attr,
                edge_vec=data.edge_vec, edge_num=data.edge_num)

            pred = pred.squeeze()
            loss = criterion(pred, (data.y[:, target] - task_mean) / task_std)
        
        optimizer.zero_grad()
        if loss_scaler is not None:
            loss_scaler(loss, optimizer, parameters=model.parameters())
        else:
            loss.backward()
            if clip_grad is not None:
                dispatch_clip_grad(model.parameters(), 
                    value=clip_grad, mode='norm')
            optimizer.step()
        
        loss_metric.update(loss.item(), n=pred.shape[0])
        y_pred = pred.detach() * task_std + task_mean
        y_true = data.y[:, target]

        mae_metric.update(torch.mean(torch.abs(y_pred - y_true)).item(), n=pred.shape[0])

        if model_ema is not None:
            model_ema.update(model)
        
        torch.cuda.synchronize()
        
        # logging
        if step % print_freq == 0 or step == len(data_loader) - 1:
            w = time.perf_counter() - start_time
            e = (step + 1) / len(data_loader)
            info_str = 'Epoch: [{epoch}][{step}/{length}] loss: {loss:.5f}, MAE: {mae:.5f}, time/step={time_per_step:.0f}ms, '.format( 
                epoch=epoch, step=step, length=len(data_loader), 
                mae=mae_metric.avg, 
                loss=loss_metric.avg,
                time_per_step=(1e3 * w / e / len(data_loader))
                )
            info_str += 'lr={:.2e}'.format(optimizer.param_groups[0]["lr"])
            logger.info(info_str)
    return mae_metric.avg


def train_one_epoch_cross_family(model: torch.nn.Module, criterion: torch.nn.Module,
                                  norm_factor: list, 
                                  target: int,
                                  data_loader: Iterable, optimizer: torch.optim.Optimizer,
                                  device: torch.device, epoch: int, 
                                  family_weight: float = 0.1,
                                  model_ema: Optional[ModelEma] = None,  
                                  amp_autocast=None,
                                  loss_scaler=None,
                                  clip_grad=None,
                                  print_freq: int = 100, 
                                  logger=None):
    """
    Train the model for one epoch with cross-family mixture of expert.
    
    This training loop incorporates family-aware learning where the model
    learns to transfer knowledge across different superconductor families.
    
    Args:
        model: The neural network model
        criterion: Loss function
        norm_factor: [mean, std] for target normalization
        target: Target column index
        data_loader: Training data loader
        optimizer: Optimizer
        device: Training device
        epoch: Current epoch number
        family_weight: Weight for family-aware loss component
        model_ema: Optional exponential moving average model
        amp_autocast: Automatic mixed precision context
        loss_scaler: Loss scaler for AMP
        clip_grad: Gradient clipping value
        print_freq: Logging frequency
        logger: Logger instance
        
    Returns:
        Average MAE for the epoch
    """
    model.train()
    criterion.train()
    
    loss_metric = AverageMeter()
    mae_metric = AverageMeter()
    family_loss_metric = AverageMeter()

    start_time = time.perf_counter()
    
    task_mean = norm_factor[0]
    task_std = norm_factor[1]

    for step, data in enumerate(data_loader):
        data = data.to(device)
        with amp_autocast():
            # Forward pass with family information
            if hasattr(model, 'forward_with_family'):
                pred, family_features = model.forward_with_family(
                    batch=data.batch, 
                    edge_occu=data.edge_occu, f_in=data.x, 
                    edge_src=data.edge_src, edge_dst=data.edge_dst, 
                    edge_attr=data.edge_attr, edge_vec=data.edge_vec, 
                    edge_num=data.edge_num, family=data.family)
            else:
                pred = model(batch=data.batch, 
                    edge_occu=data.edge_occu, f_in=data.x, 
                    edge_src=data.edge_src, edge_dst=data.edge_dst, 
                    edge_attr=data.edge_attr, edge_vec=data.edge_vec, 
                    edge_num=data.edge_num)
                family_features = None

            pred = pred.squeeze()
            tc_loss = criterion(pred, (data.y[:, target] - task_mean) / task_std)
            
            # Cross-family mixture of expert regularization loss
            if family_features is not None:
                family_loss = compute_cross_family_loss(family_features, data.family)
                loss = tc_loss + family_weight * family_loss
                family_loss_metric.update(family_loss.item(), n=pred.shape[0])
            else:
                loss = tc_loss
        
        optimizer.zero_grad()
        if loss_scaler is not None:
            loss_scaler(loss, optimizer, parameters=model.parameters())
        else:
            loss.backward()
            if clip_grad is not None:
                dispatch_clip_grad(model.parameters(), 
                    value=clip_grad, mode='norm')
            optimizer.step()
        
        loss_metric.update(loss.item(), n=pred.shape[0])
        y_pred = pred.detach() * task_std + task_mean
        y_true = data.y[:, target]

        mae_metric.update(torch.mean(torch.abs(y_pred - y_true)).item(), n=pred.shape[0])

        if model_ema is not None:
            model_ema.update(model)
        
        torch.cuda.synchronize()
        
        # logging
        if step % print_freq == 0 or step == len(data_loader) - 1:
            w = time.perf_counter() - start_time
            e = (step + 1) / len(data_loader)
            info_str = 'Epoch: [{epoch}][{step}/{length}] loss: {loss:.5f}, MAE: {mae:.5f}, '.format( 
                epoch=epoch, step=step, length=len(data_loader), 
                mae=mae_metric.avg, 
                loss=loss_metric.avg)
            if family_loss_metric.count > 0:
                info_str += 'family_loss: {:.5f}, '.format(family_loss_metric.avg)
            info_str += 'time/step={time_per_step:.0f}ms, '.format(
                time_per_step=(1e3 * w / e / len(data_loader)))
            info_str += 'lr={:.2e}'.format(optimizer.param_groups[0]["lr"])
            logger.info(info_str)
    return mae_metric.avg


def compute_cross_family_loss(family_features, family_labels):
    """
    Compute cross-family contrastive loss to encourage knowledge transfer.
    
    This loss encourages the model to learn representations that:
    1. Are similar for samples within the same family
    2. Capture transferable patterns across different families
    
    Args:
        family_features: Feature representations [batch_size, feature_dim]
        family_labels: Family labels [batch_size]
        
    Returns:
        Cross-family contrastive loss
    """
    batch_size = family_features.shape[0]
    if batch_size < 2:
        return torch.tensor(0.0, device=family_features.device)
    
    # Normalize features
    features_norm = torch.nn.functional.normalize(family_features, dim=1)
    
    # Compute pairwise similarity
    similarity = torch.mm(features_norm, features_norm.t())
    
    # Create mask for same-family pairs
    family_labels = family_labels.view(-1)
    same_family_mask = (family_labels.unsqueeze(0) == family_labels.unsqueeze(1)).float()
    
    # Remove diagonal (self-similarity)
    eye_mask = torch.eye(batch_size, device=family_features.device)
    same_family_mask = same_family_mask * (1 - eye_mask)
    
    # Contrastive loss: encourage high similarity within family
    # while maintaining diversity across families
    positive_sim = (similarity * same_family_mask).sum() / (same_family_mask.sum() + 1e-8)
    
    return 1.0 - positive_sim


def evaluate(model, norm_factor, target, data_loader, device, amp_autocast=None, 
    print_freq=100, logger=None):
    """
    Evaluate the model on a validation/test dataset.
    
    Args:
        model: The neural network model
        norm_factor: [mean, std] for target normalization
        target: Target column index
        data_loader: Evaluation data loader
        device: Evaluation device
        amp_autocast: Automatic mixed precision context
        print_freq: Logging frequency
        logger: Logger instance
        
    Returns:
        tuple: (average MAE, average loss)
    """
    model.eval()
    
    loss_metric = AverageMeter()
    mae_metric = AverageMeter()
    criterion = torch.nn.L1Loss()
    criterion.eval()
    
    task_mean = norm_factor[0]
    task_std = norm_factor[1]
    
    with torch.no_grad():
            
        for data in data_loader:
            data = data.to(device)
            with amp_autocast():
                pred = model(batch=data.batch, 
                    edge_occu=data.edge_occu, f_in=data.x, edge_src=data.edge_src, edge_dst=data.edge_dst, edge_attr=data.edge_attr,
                    edge_vec=data.edge_vec, edge_num=data.edge_num)
                pred = pred.squeeze()
            
            loss = criterion(pred, (data.y[:, target] - task_mean) / task_std)
            loss_metric.update(loss.item(), n=pred.shape[0])
            y_pred = pred.detach() * task_std + task_mean
            y_true = data.y[:, target]
                
            mae_metric.update(torch.mean(torch.abs(y_pred - y_true)).item(), n=pred.shape[0])

    return mae_metric.avg, loss_metric.avg


def evaluate_per_family(model, norm_factor, target, data_loader, device, amp_autocast=None):
    """
    Evaluate the model with per-family metrics.
    
    This evaluation provides insights into model performance across different
    superconductor families, useful for understanding cross-family transfer.
    
    Args:
        model: The neural network model
        norm_factor: [mean, std] for target normalization
        target: Target column index
        data_loader: Evaluation data loader
        device: Evaluation device
        amp_autocast: Automatic mixed precision context
        
    Returns:
        dict: Per-family MAE metrics
    """
    model.eval()
    
    family_metrics = {}
    task_mean = norm_factor[0]
    task_std = norm_factor[1]
    
    with torch.no_grad():
        for data in data_loader:
            data = data.to(device)
            with amp_autocast():
                pred = model(batch=data.batch, 
                    edge_occu=data.edge_occu, f_in=data.x, 
                    edge_src=data.edge_src, edge_dst=data.edge_dst, 
                    edge_attr=data.edge_attr, edge_vec=data.edge_vec, 
                    edge_num=data.edge_num)
                pred = pred.squeeze()
            
            y_pred = pred.detach() * task_std + task_mean
            y_true = data.y[:, target]
            
            # Aggregate by family
            for i, family in enumerate(data.family.cpu().numpy()):
                family = int(family)
                if family not in family_metrics:
                    family_metrics[family] = AverageMeter()
                
                mae = torch.abs(y_pred[i] - y_true[i]).item()
                family_metrics[family].update(mae, n=1)
    
    return {f: m.avg for f, m in family_metrics.items()}


def compute_stats(data_loader, max_radius, logger, print_freq=1000):
    '''
    Compute mean of numbers of nodes and edges in the dataset.
    
    Useful for understanding dataset statistics and tuning hyperparameters.
    '''
    log_str = '\nCalculating statistics with '
    log_str = log_str + 'max_radius={}\n'.format(max_radius)
    logger.info(log_str)
        
    avg_node = AverageMeter()
    avg_edge = AverageMeter()
    avg_degree = AverageMeter()
    
    for step, data in enumerate(data_loader):
        
        pos = data.pos
        batch = data.batch
        edge_src, edge_dst = radius_graph(pos, r=max_radius, batch=batch,
            max_num_neighbors=1000)
        batch_size = float(batch.max() + 1)
        num_nodes = pos.shape[0]
        num_edges = edge_src.shape[0]
        num_degree = torch_geometric.utils.degree(edge_src, num_nodes)
        num_degree = torch.sum(num_degree)
            
        avg_node.update(num_nodes / batch_size, batch_size)
        avg_edge.update(num_edges / batch_size, batch_size)
        avg_degree.update(num_degree / (num_nodes), num_nodes)
            
        if step % print_freq == 0 or step == (len(data_loader) - 1):
            log_str = '[{}/{}]\tavg node: {}, '.format(step, len(data_loader), avg_node.avg)
            log_str += 'avg edge: {}, '.format(avg_edge.avg)
            log_str += 'avg degree: {}, '.format(avg_degree.avg)
            logger.info(log_str)
