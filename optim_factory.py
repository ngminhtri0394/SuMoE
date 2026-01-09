'''
    Optimizer Factory with Custom Weight Decay for Cross-Family Mixture of Expert Tc Prediction.
    
    Modified from timm.
    
    Use parameter name to remove weight decay since
    tensor product weight is always one-dimensional.
'''
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim

from timm.optim.adafactor import Adafactor
from timm.optim.adahessian import Adahessian
from timm.optim.adamp import AdamP
from timm.optim.lookahead import Lookahead
from timm.optim.nadam import Nadam
from timm.optim.novograd import NovoGrad
from timm.optim.nvnovograd import NvNovoGrad
from timm.optim.radam import RAdam
from timm.optim.rmsprop_tf import RMSpropTF
from timm.optim.sgdp import SGDP
from timm.optim.adabelief import AdaBelief


def add_weight_decay(model, weight_decay=1e-5, skip_list=()):
    """
    Separate parameters into those with and without weight decay.
    
    Args:
        model: Neural network model
        weight_decay: Weight decay value
        skip_list: List of parameter names to skip
        
    Returns:
        List of parameter groups with/without weight decay
    """
    decay = []
    no_decay = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue  # frozen weights
        if (name.endswith(".bias") or name.endswith(".affine_weight")  
            or name.endswith(".affine_bias") or name.endswith('.mean_shift')
            or 'bias.' in name 
            or name in skip_list):
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {'params': no_decay, 'weight_decay': 0.},
        {'params': decay, 'weight_decay': weight_decay}]


def optimizer_kwargs(cfg):
    """
    Convert optimizer args in argparse args or cfg to kwargs for create fn.
    """
    kwargs = dict(
        optimizer_name=cfg.opt,
        learning_rate=cfg.lr,
        weight_decay=cfg.weight_decay,
        momentum=cfg.momentum)
    if getattr(cfg, 'opt_eps', None) is not None:
        kwargs['eps'] = cfg.opt_eps
    if getattr(cfg, 'opt_betas', None) is not None:
        kwargs['betas'] = cfg.opt_betas
    if getattr(cfg, 'opt_args', None) is not None:
        kwargs.update(cfg.opt_args)
    return kwargs


def create_optimizer(args, model, filter_bias_and_bn=True):
    """
    Legacy optimizer factory for backwards compatibility.
    
    NOTE: Use create_optimizer_v2 for new code.
    """
    return create_optimizer_v2(
        model,
        **optimizer_kwargs(cfg=args),
        filter_bias_and_bn=filter_bias_and_bn,
    )


def create_optimizer_v2(
        model: nn.Module,
        optimizer_name: str = 'sgd',
        learning_rate: Optional[float] = None,
        weight_decay: float = 0.,
        momentum: float = 0.9,
        filter_bias_and_bn: bool = True,
        **kwargs):
    """
    Create an optimizer for cross-family mixture of expert Tc prediction.

    Args:
        model: Model containing parameters to optimize
        optimizer_name: Name of optimizer to create
        learning_rate: Initial learning rate
        weight_decay: Weight decay to apply in optimizer
        momentum: Momentum for momentum based optimizers
        filter_bias_and_bn: Filter out bias, bn and other 1d params from weight decay
        **kwargs: Extra optimizer specific kwargs

    Returns:
        Optimizer instance
    """
    opt_lower = optimizer_name.lower()
    
    if filter_bias_and_bn:
        parameters = add_weight_decay(model, weight_decay)
        weight_decay = 0.
    else:
        parameters = model.parameters()
    
    if 'fused' in opt_lower:
        assert torch.cuda.is_available(), 'CUDA required for fused optimizers'
    
    opt_args = dict(lr=learning_rate, weight_decay=weight_decay, **kwargs)
    
    if opt_lower == 'sgd' or opt_lower == 'nesterov':
        opt_args.pop('eps', None)
        optimizer = optim.SGD(parameters, momentum=momentum, nesterov=True, **opt_args)
    elif opt_lower == 'momentum':
        opt_args.pop('eps', None)
        optimizer = optim.SGD(parameters, momentum=momentum, nesterov=False, **opt_args)
    elif opt_lower == 'adam':
        optimizer = optim.Adam(parameters, **opt_args)
    elif opt_lower == 'adamw':
        optimizer = optim.AdamW(parameters, **opt_args)
    elif opt_lower == 'nadam':
        optimizer = Nadam(parameters, **opt_args)
    elif opt_lower == 'radam':
        optimizer = RAdam(parameters, **opt_args)
    elif opt_lower == 'adamp':
        optimizer = AdamP(parameters, wd_ratio=0.01, nesterov=True, **opt_args)
    elif opt_lower == 'sgdp':
        optimizer = SGDP(parameters, momentum=momentum, nesterov=True, **opt_args)
    elif opt_lower == 'adadelta':
        optimizer = optim.Adadelta(parameters, **opt_args)
    elif opt_lower == 'adafactor':
        opt_args.pop('eps', None)
        optimizer = Adafactor(parameters, **opt_args)
    elif opt_lower == 'adahessian':
        optimizer = Adahessian(parameters, **opt_args)
    elif opt_lower == 'rmsprop':
        optimizer = optim.RMSprop(parameters, alpha=0.9, momentum=momentum, **opt_args)
    elif opt_lower == 'rmsproptf':
        optimizer = RMSpropTF(parameters, alpha=0.9, momentum=momentum, **opt_args)
    elif opt_lower == 'novograd':
        optimizer = NovoGrad(parameters, **opt_args)
    elif opt_lower == 'nvnovograd':
        optimizer = NvNovoGrad(parameters, **opt_args)
    elif opt_lower == 'lookahead_sgd':
        optimizer = optim.SGD(parameters, momentum=momentum, nesterov=True, **opt_args)
        optimizer = Lookahead(optimizer)
    elif opt_lower == 'lookahead_adam':
        optimizer = optim.Adam(parameters, **opt_args)
        optimizer = Lookahead(optimizer)
    elif opt_lower == 'lookahead_adamw':
        optimizer = optim.AdamW(parameters, **opt_args)
        optimizer = Lookahead(optimizer)
    elif opt_lower == 'lookahead_radam':
        optimizer = RAdam(parameters, **opt_args)
        optimizer = Lookahead(optimizer)
    elif opt_lower == 'adabelief':
        optimizer = AdaBelief(parameters, rectify=False, **opt_args)
    else:
        raise ValueError(f"Invalid optimizer: {optimizer_name}")
    
    return optimizer
