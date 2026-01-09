"""
Inference utilities for Cross-Family Mixture of Expert Tc Prediction.

This module provides functions for running inference on trained models
to predict superconducting critical temperatures from crystal structures.
"""

import torch
import os
import argparse
import sys
import json
import math
from torch_geometric.loader import DataLoader
from datasets.SuperCon import SC
from features.process_data import splitdata, get_Path
from features.identity_disorder import classify

parser = argparse.ArgumentParser('Cross-Family Mixture of Expert Tc Prediction Inference', add_help=False)
parser.add_argument("--data_path", type=str, default='datasets/SuperCon')
parser.add_argument('--model', type=str, default='best_models/')
parser.add_argument('--feature_type', type=str, default='crystalnet')
parser.add_argument('--order_type', type=str, default='all', choices=['all', 'order', 'disorder'])
parser.add_argument('--output', type=str, default='pred.json')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
pred_list = []


def get_prediction(model_path, test, args, fold_id):
    """
    Get predictions for a test set using a trained model.
    
    Args:
        model_path: Path to the saved model
        test: List of test data paths
        args: Command line arguments
        fold_id: Current fold ID
        
    Returns:
        List of prediction results with id, predicted Tc, and true Tc
    """
    results = []

    model = torch.load(model_path, map_location=device)
    model = model.to(device)
    model.eval()
    
    test_data = SC(args.data_path, 'test', test, fold_id, feature_type=args.feature_type)

    test_loader = DataLoader(
        test_data,
        batch_size=1,
        shuffle=False,
        drop_last=True,
    )
    
    with torch.no_grad():
        for data in test_loader:
            data = data.to(device)
            pred = model(
                batch=data.batch,
                edge_occu=data.edge_occu,
                f_in=data.x,
                edge_src=data.edge_src,
                edge_dst=data.edge_dst,
                edge_vec=data.edge_vec,
                edge_attr=data.edge_attr,
                edge_num=data.edge_num
            ) 
            pred = pred.squeeze()
            
            # Denormalize prediction
            pred = pred.detach() * model.task_std + model.task_mean
            pred = math.exp(pred)  # Convert from log scale
            
            info = {}
            info["id"] = str(data.name[0])
            info["pred"] = float(pred)
            info['target'] = math.exp(float(data.y))
            info['error'] = abs(info['pred'] - info['target'])
            
            # Include family information if available
            if hasattr(data, 'family'):
                info['family'] = int(data.family[0])
                
            results.append(info)
    return results


def get_one_prediction(model_path, x, batch, edge_occu, edge_src, 
                       edge_dst, edge_vec, edge_attr, edge_num):
    """
    Get prediction for a single crystal structure.
    
    Args:
        model_path: Path to the saved model
        x: Atom features
        batch: Batch indices
        edge_occu: Edge occupancies
        edge_src: Edge source indices
        edge_dst: Edge destination indices
        edge_vec: Edge vectors
        edge_attr: Edge attributes (distances)
        edge_num: Number of edges
        
    Returns:
        Predicted Tc value in Kelvin
    """
    model = torch.load(model_path, map_location=device)
    model = model.to(device)
    model.eval()

    with torch.no_grad():
        pred = model(
            batch=batch,
            edge_occu=edge_occu,
            f_in=x,
            edge_src=edge_src,
            edge_dst=edge_dst,
            edge_vec=edge_vec,
            edge_attr=edge_attr,
            edge_num=edge_num
        )
        pred = pred.squeeze()
        pred = pred.detach() * model.task_std + model.task_mean
        pred = math.exp(pred)

    return pred


def compute_metrics(predictions):
    """
    Compute evaluation metrics from predictions.
    
    Args:
        predictions: List of prediction dictionaries
        
    Returns:
        Dictionary of metrics (MAE, RMSE, etc.)
    """
    import numpy as np
    
    errors = [p['error'] for p in predictions]
    preds = [p['pred'] for p in predictions]
    targets = [p['target'] for p in predictions]
    
    mae = np.mean(errors)
    rmse = np.sqrt(np.mean([e**2 for e in errors]))
    
    # Correlation
    preds_arr = np.array(preds)
    targets_arr = np.array(targets)
    correlation = np.corrcoef(preds_arr, targets_arr)[0, 1]
    
    return {
        'mae': mae,
        'rmse': rmse,
        'correlation': correlation,
        'num_samples': len(predictions)
    }


def compute_per_family_metrics(predictions):
    """
    Compute metrics per superconductor family.
    
    Args:
        predictions: List of prediction dictionaries with family info
        
    Returns:
        Dictionary of per-family metrics
    """
    import numpy as np
    from collections import defaultdict
    
    family_preds = defaultdict(list)
    
    for p in predictions:
        if 'family' in p:
            family_preds[p['family']].append(p)
    
    family_metrics = {}
    for family, preds in family_preds.items():
        errors = [p['error'] for p in preds]
        family_metrics[family] = {
            'mae': np.mean(errors),
            'rmse': np.sqrt(np.mean([e**2 for e in errors])),
            'num_samples': len(preds)
        }
    
    return family_metrics


if __name__ == "__main__":
    args = parser.parse_args(sys.argv[1:])
    
    print("=" * 60)
    print("Cross-Family Tc Prediction - Inference")
    print("=" * 60)
    
    data_source = get_Path(args.data_path + '/cif/')

    if args.order_type == 'order':
        order_data, disorder_data = classify(data_source)
        data_source = order_data
        print(f"Using ordered structures: {len(data_source)}")
    elif args.order_type == 'disorder':
        order_data, disorder_data = classify(data_source)
        data_source = disorder_data
        print(f"Using disordered structures: {len(data_source)}")
    elif args.order_type == 'all':
        print(f"Using all structures: {len(data_source)}")
    else:
        print('Please input the correct order_type: all, order, or disorder')
        sys.exit(1)

    fold_num = 10
    fold_id = 1
    all_model = sorted(get_Path(args.model))
    
    print(f"\nFound {len(all_model)} model(s)")
    
    test_list = [] 
    for fold_idx in range(1, fold_num + 1):
        train_i, valid_i, test_i = splitdata(data_source, fold_num, fold_idx)
        test_data = [data_source[i] for i in test_i]
        test_list.append(test_data)

    all_predictions = []
    for model, test in zip(all_model, test_list):
        print(f"\nProcessing fold {fold_id}...")
        pred = get_prediction(model, test, args, fold_id)
        pred_list.append(pred)
        all_predictions.extend(pred)
        fold_id += 1

    # Compute overall metrics
    print("\n" + "=" * 60)
    print("Overall Results")
    print("=" * 60)
    
    metrics = compute_metrics(all_predictions)
    print(f"MAE: {metrics['mae']:.4f} K")
    print(f"RMSE: {metrics['rmse']:.4f} K")
    print(f"Correlation: {metrics['correlation']:.4f}")
    print(f"Total samples: {metrics['num_samples']}")
    
    # Per-family metrics
    if any('family' in p for p in all_predictions):
        print("\n" + "-" * 40)
        print("Per-Family Results")
        print("-" * 40)
        
        family_metrics = compute_per_family_metrics(all_predictions)
        for family, fm in sorted(family_metrics.items()):
            print(f"Family {family}: MAE={fm['mae']:.4f} K, n={fm['num_samples']}")

    # Save predictions
    output_data = {
        'predictions': all_predictions,
        'metrics': metrics
    }
    
    with open(args.output, 'w') as f:
        json.dump(output_data, f, indent=2)
    print(f"\nPredictions saved to {args.output}")
