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
    """
    An expert model specialized for specific superconductor families.
    
    This expert can be fine-tuned for particular families while sharing
    base representations learned from all families.
    """
    def __init__(self, gnn_model, family_id=None):
        super(CrossFamilyExpert, self).__init__()
        self.gnn = gnn_model
        self.family_id = family_id

    def forward(self, data):
        return self.gnn(
            data.x, data.edge_occu, data.edge_src, data.edge_dst, 
            data.edge_vec, data.edge_attr, data.edge_num, data.batch
        )

    def get_graph_embedding(self, data):
        return self.gnn.get_graph_embedding(
            data.x, data.edge_occu, data.edge_src, data.edge_dst, 
            data.edge_vec, data.edge_attr, data.edge_num, data.batch
        )


class FamilyGatingNetwork(torch.nn.Module):
    """
    A gating network that routes samples based on their superconductor family.
    
    This implements a soft routing mechanism that learns to combine
    expert predictions based on input features.
    """
    def __init__(self, input_dim, num_families, hidden_dim=64):
        super(FamilyGatingNetwork, self).__init__()
        self.layer = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, num_families)
        )

    def forward(self, x):
        logits = self.layer(x)
        return torch.nn.functional.softmax(logits, dim=1)


class CrossFamilyTransferModel(torch.nn.Module):
    """
    Cross-Family Mixture of Expert Model.
    
    This model implements cross-family mixture of expert learning for Tc prediction:
    1. A shared encoder learns general crystal structure representations
    2. Family-specific heads adapt to different superconductor families
    3. A gating mechanism routes samples to appropriate experts
    
    The model can be trained in several modes:
    - 'shared': Use only shared encoder (baseline)
    - 'family': Use family-specific heads
    - 'gated': Use soft gating to combine experts
    """
    def __init__(self, num_families, gnn_model_creator, model_args, mode='shared'):
        super(CrossFamilyTransferModel, self).__init__()
        self.num_families = num_families
        self.mode = mode
        
        # Create shared encoder
        self.shared_encoder = gnn_model_creator(**model_args)
        
        # Get feature dimension for scalar components
        input_dim = 0
        for mul, ir in self.shared_encoder.irreps_feature:
            if ir.l == 0 and ir.p == 1:
                input_dim += mul
        
        if input_dim == 0:
            raise ValueError("The encoder has no scalar components for the predictor.")
        
        self.feature_dim = input_dim
        
        if mode in ['family', 'gated']:
            # Family-specific prediction heads
            self.family_heads = torch.nn.ModuleList([
                torch.nn.Sequential(
                    torch.nn.Linear(input_dim, input_dim // 2),
                    torch.nn.SiLU(),
                    torch.nn.Linear(input_dim // 2, 1)
                ) for _ in range(num_families)
            ])
        
        if mode == 'gated':
            # Gating network for soft routing
            self.gating_network = FamilyGatingNetwork(input_dim, num_families)

    def forward(self, batch, edge_occu, f_in, edge_src, edge_dst, 
                edge_vec, edge_attr, edge_num, family=None):
        """Forward pass with optional family-aware prediction."""
        
        # Get graph embeddings from shared encoder
        features = self.shared_encoder.get_graph_embedding(
            f_in, edge_occu, edge_src, edge_dst, 
            edge_vec, edge_attr, edge_num, batch
        )
        
        if self.mode == 'shared' or family is None:
            # Standard prediction
            return self.shared_encoder.head(features)
        
        elif self.mode == 'family':
            # Family-specific prediction
            outputs = []
            for i, fam in enumerate(family):
                fam_idx = int(fam) % self.num_families
                out = self.family_heads[fam_idx](features[i:i+1])
                outputs.append(out)
            return torch.cat(outputs, dim=0)
        
        elif self.mode == 'gated':
            # Gated mixture of experts
            gates = self.gating_network(features)  # [batch, num_families]
            
            # Compute all expert outputs
            expert_outputs = torch.stack([
                head(features) for head in self.family_heads
            ], dim=1)  # [batch, num_families, 1]
            
            # Weighted combination
            output = torch.sum(gates.unsqueeze(-1) * expert_outputs, dim=1)
            return output

    def forward_with_family(self, batch, edge_occu, f_in, edge_src, edge_dst, 
                            edge_vec, edge_attr, edge_num, family=None):
        """Forward pass returning both prediction and family features."""
        
        features = self.shared_encoder.get_graph_embedding(
            f_in, edge_occu, edge_src, edge_dst, 
            edge_vec, edge_attr, edge_num, batch
        )
        
        pred = self.forward(batch, edge_occu, f_in, edge_src, edge_dst,
                           edge_vec, edge_attr, edge_num, family)
        
        return pred, features


def create_cross_family_model(args, num_families, model_args):
    """Create a cross-family mixture of expert model."""
    create_model = model_entrypoint(args.model_name)
    
    model = CrossFamilyTransferModel(
        num_families=num_families,
        gnn_model_creator=create_model,
        model_args=model_args,
        mode=args.transfer_mode if hasattr(args, 'transfer_mode') else 'shared'
    )
    
    return model


if __name__ == "__main__":
    print("Cross-Family Mixture of Expert for Tc Prediction")
    print("=" * 50)
    print("Use main_cross_family.py for training.")
