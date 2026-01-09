"""
Data processing utilities for Cross-Family Mixture of Expert Tc Prediction.

Provides functions for loading data paths and splitting data for cross-validation.
"""

import numpy as np
import os


def get_Path(rootDir):
    """
    Get all file paths in a directory.
    
    Args:
        rootDir: Root directory path
        
    Returns:
        List of full file paths
    """
    all_path = []
    files = os.listdir(rootDir)
    for file in files:
        path = rootDir + file
        all_path.append(path)
    return all_path


def splitdata(dataset, fold, index):
    """
    Split dataset for k-fold cross-validation.
    
    Uses a fixed random seed (42) for reproducibility across runs.
    
    Args:
        dataset: List of data items
        fold: Total number of folds
        index: Current fold index (1-based)
        
    Returns:
        tuple: (train_idx, val_idx, test_idx) arrays of indices
    """
    length = len(dataset)
    data_indice = np.arange(length)
    data_indices = np.random.default_rng(42).permutation(data_indice)
    fold_length = int(length / fold)

    if index == 1:
        val_idx = data_indices[:fold_length]
        test_idx = data_indices[fold_length * (fold - 1):]
        train_idx = data_indices[fold_length:fold_length * (fold - 1)]
    elif index == fold:
        val_idx = data_indices[fold_length * (fold - 1):]
        test_idx = data_indices[fold_length * (fold - 2):fold_length * (fold - 1)]
        train_idx = data_indices[:fold_length * (fold - 2)]
    else:
        val_idx = data_indices[fold_length * (index - 1):fold_length * index]
        test_idx = data_indices[fold_length * (index - 2):fold_length * (index - 1)]
        train_idx = np.concatenate([
            data_indices[:fold_length * (index - 2)],
            data_indices[fold_length * index:]
        ])
        
    return train_idx, val_idx, test_idx


def stratified_split_by_family(dataset, families, fold, index):
    """
    Split dataset with stratification by superconductor family.
    
    Ensures each fold has representative samples from all families,
    which is important for cross-family transfer learning evaluation.
    
    Args:
        dataset: List of data items
        families: List of family labels for each item
        fold: Total number of folds
        index: Current fold index (1-based)
        
    Returns:
        tuple: (train_idx, val_idx, test_idx) arrays of indices
    """
    from collections import defaultdict
    
    # Group indices by family
    family_indices = defaultdict(list)
    for i, fam in enumerate(families):
        family_indices[fam].append(i)
    
    train_idx = []
    val_idx = []
    test_idx = []
    
    # Split each family separately
    rng = np.random.default_rng(42)
    for fam, indices in family_indices.items():
        indices = np.array(indices)
        indices = rng.permutation(indices)
        
        n = len(indices)
        fold_size = n // fold
        
        if fold_size == 0:
            # Not enough samples for this family, add to training
            train_idx.extend(indices)
            continue
        
        if index == 1:
            val_idx.extend(indices[:fold_size])
            test_idx.extend(indices[fold_size * (fold - 1):])
            train_idx.extend(indices[fold_size:fold_size * (fold - 1)])
        elif index == fold:
            val_idx.extend(indices[fold_size * (fold - 1):])
            test_idx.extend(indices[fold_size * (fold - 2):fold_size * (fold - 1)])
            train_idx.extend(indices[:fold_size * (fold - 2)])
        else:
            val_idx.extend(indices[fold_size * (index - 1):fold_size * index])
            test_idx.extend(indices[fold_size * (index - 2):fold_size * (index - 1)])
            train_idx.extend(indices[:fold_size * (index - 2)])
            train_idx.extend(indices[fold_size * index:])
    
    return np.array(train_idx), np.array(val_idx), np.array(test_idx)
