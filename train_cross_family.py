"""
Cross-Family Mixture of Expert training script with advanced features.

This script extends the basic training with:
- Cross-family mixture of expert learning
- Family-specific adaptation layers
- Transfer learning from pre-trained models
"""

import argparse
import datetime
import itertools
import subprocess
import time
import torch
import numpy as np
from torch_geometric.loader import DataLoader
from torch.utils.data import WeightedRandomSampler
from torch_geometric.data import Batch
from typing import Iterable, Optional
from timm.utils import ModelEmaV2
from engine import AverageMeter, dispatch_clip_grad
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

from engine import AverageMeter, dispatch_clip_grad

# distributed training
import utils
import warnings

warnings.filterwarnings('ignore')
ModelEma = ModelEmaV2


class CrossFamilyExpert(torch.nn.Module):
    """An expert model, which is a GNN in our case."""
    def __init__(self, gnn_model):
        super(CrossFamilyExpert, self).__init__()
        self.gnn = gnn_model

    def forward(self, data):
        return self.gnn(data.x, data.edge_occu, data.edge_src, data.edge_dst, data.edge_vec, data.edge_attr, data.edge_num, data.batch)

    def get_graph_embedding(self, data):
        return self.gnn.get_graph_embedding(data.x, data.edge_occu, data.edge_src, data.edge_dst, data.edge_vec, data.edge_attr, data.edge_num, data.batch)


class FamilyGatingNetwork(torch.nn.Module):
    """A gating network that selects experts."""
    def __init__(self, input_dim, num_experts):
        super(FamilyGatingNetwork, self).__init__()
        self.layer = torch.nn.Linear(input_dim, num_experts)

    def forward(self, x):
        logits = self.layer(x)
        return torch.nn.functional.softmax(logits, dim=1)


class CrossFamilyTransferModel(torch.nn.Module):
    """A Mixture of Experts model with GNN experts for cross-family transfer learning."""
    def __init__(self, num_experts, k, gnn_model_creator, model_args):
        super(CrossFamilyTransferModel, self).__init__()
        self.num_experts = num_experts
        self.k = k
        
        # Create a single GNN to extract graph embeddings for the router
        # This GNN is not trained, it's just for getting the embeddings.
        # A more advanced implementation could train this "stem" as well.
        self.embedding_gnn = gnn_model_creator(**model_args)
        
        # The input dimension for the gating network is the number of scalar features (0e) 
        # in the GNN's output representation.
        input_dim = 0
        for mul, ir in self.embedding_gnn.irreps_feature:
            if ir.l == 0 and ir.p == 1:  # This checks for '0e' (scalar) irreps
                input_dim += mul
        
        if input_dim == 0:
            raise ValueError("The GNN's feature representation has no scalar (0e) components for the gating network.")

        self.gating_network = FamilyGatingNetwork(input_dim, num_experts)
        
        self.experts = torch.nn.ModuleList([CrossFamilyExpert(gnn_model_creator(**model_args)) for _ in range(num_experts)])

    def forward(self, data):
        # Pass all tensors from the Batch object to the embedding GNN
        graph_embeddings = self.embedding_gnn.get_graph_embedding(
            data.x, data.edge_occu, data.edge_src, data.edge_dst, 
            data.edge_vec, data.edge_attr, data.edge_num, data.batch
        )
        
        routing_weights = self.gating_network(graph_embeddings)
        
        top_k_weights, top_k_indices = torch.topk(routing_weights, self.k, dim=1)
        
        # Normalize the top-k weights
        norm_top_k_weights = torch.nn.functional.softmax(top_k_weights, dim=1)
        
        # Efficient batching for experts
        final_output = torch.zeros_like(data.y, dtype=torch.float)
        
        # Flatten the batch and top-k dimensions
        batch_size = data.num_graphs
        flat_top_k_indices = top_k_indices.flatten()
        
        # Create a combined batch index
        batch_idx_repeated = torch.arange(batch_size, device=data.x.device).repeat_interleave(self.k)
        
        # This will store the outputs from the experts
        expert_outputs = torch.zeros(batch_size * self.k, 1, device=data.x.device)

        # Iterate through each expert and process a mini-batch of all data routed to it
        for i in range(self.num_experts):
            # Find which inputs in the flattened list are routed to this expert
            mask = (flat_top_k_indices == i)
            if mask.any():
                # Get the original batch indices for these inputs
                routed_batch_indices = batch_idx_repeated[mask]
                
                # Create a sub-batch for the current expert
                sub_data_list = [data.get_example(idx.item()) for idx in routed_batch_indices]
                sub_batch = Batch.from_data_list(sub_data_list).to(data.x.device)
                
                # Run the expert on the sub-batch
                output = self.experts[i](sub_batch)
                
                # Store the output
                expert_outputs[mask] = output

        # Reshape and apply weights
        expert_outputs = expert_outputs.view(batch_size, self.k, 1)
        weighted_outputs = expert_outputs.squeeze(-1) * norm_top_k_weights
        final_output = torch.sum(weighted_outputs, dim=1, keepdim=True)

        return final_output, routing_weights


def load_balancing_loss(routing_weights, num_experts):
    """
    Computes the load balancing loss for the MoE model.
    This loss encourages the gating network to distribute inputs evenly across all experts.
    """
    # routing_weights: (batch_size, num_experts)
    
    # f_i: Fraction of items routed to expert i. We use a soft version from the routing weights.
    f_i = torch.mean(routing_weights, dim=0)
    
    # P_i: Average routing probability for expert i
    P_i = torch.mean(routing_weights, dim=0)
    
    # Following some implementations, the loss is the dot product of these two vectors,
    # encouraging both high confidence and balanced load.
    # The multiplication by num_experts is a heuristic to scale the loss.
    loss = torch.dot(P_i, f_i) * num_experts
    return loss


def train_one_epoch_cross_family(model: torch.nn.Module, criterion: torch.nn.Module,
                    norm_factor: list, 
                    target: int,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, 
                    args,
                    model_ema: Optional[ModelEma] = None,  
                    amp_autocast=None,
                    loss_scaler=None,
                    clip_grad=None,
                    print_freq: int = 100, 
                    logger=None):
    
    model.train()
    criterion.train()
    
    loss_metric = AverageMeter()
    mae_metric = AverageMeter()

    start_time = time.perf_counter()
    
    task_mean = norm_factor[0]
    task_std  = norm_factor[1]

    for step, data in enumerate(data_loader):
        data = data.to(device)
        with amp_autocast():
            pred, routing_weights = model(data)
            pred = pred.squeeze()
            
            main_loss = criterion(pred, (data.y[:, target] - task_mean) / task_std)
            aux_loss = load_balancing_loss(routing_weights, args.num_experts)
            loss = main_loss + args.alpha * aux_loss
        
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

        mae_metric.update(torch.mean(torch.abs(y_pred-y_true)).item(), n=pred.shape[0])

        if model_ema is not None:
            model_ema.update(model)
        
        torch.cuda.synchronize()
        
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


def evaluate_cross_family(model, norm_factor, target, data_loader, device, amp_autocast=None, 
    print_freq=100, logger=None):
    
    model.eval()
    
    loss_metric = AverageMeter()
    mae_metric = AverageMeter()
    criterion = torch.nn.L1Loss()
    criterion.eval()
    
    task_mean = norm_factor[0]
    task_std  = norm_factor[1]
    
    with torch.no_grad():
        for data in data_loader:
            data = data.to(device)
            with amp_autocast():
                pred, _ = model(data) # We don't need routing weights for evaluation
                pred = pred.squeeze()
            
            loss = criterion(pred, (data.y[:, target] - task_mean) / task_std)
            loss_metric.update(loss.item(), n=pred.shape[0])
            y_pred = pred.detach() * task_std + task_mean
            y_true = data.y[:, target]
                
            mae_metric.update(torch.mean(torch.abs(y_pred-y_true)).item(), n=pred.shape[0])

    return mae_metric.avg, loss_metric.avg


def create_cross_family_model(args, model_args):
    """Create a cross-family mixture of expert model."""
    create_model = model_entrypoint(args.model_name)
    
    model = CrossFamilyTransferModel(
        num_experts=args.num_experts,
        k=args.k,
        gnn_model_creator=create_model,
        model_args=model_args
    )
    
    return model


if __name__ == "__main__":
    print("Cross-Family Mixture of Expert for Tc Prediction")
    print("=" * 50)
    print("Use main_cross_family.py for training.")
