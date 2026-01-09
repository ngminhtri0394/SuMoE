# Cross-Family Mixture of Expert for Superconducting Critical Temperature Prediction

A graph neural network framework with cross-family mixture of expert for predicting superconducting critical temperature (Tc) from crystal structure. Implementation of **"Cross-Family Knowledge Transfer Improves Prediction of Superconducting Critical Temperature from Crystal Structure"**.

## Overview

This repository implements a novel approach for predicting superconducting critical temperature that leverages knowledge transfer across different superconductor families. Our method:

- Uses a **graph attention transformer** architecture to learn representations from crystal structures
- Implements **cross-family mixture of expert** to improve predictions across superconductor families
- Handles both **ordered and disordered** crystal structures
- Achieves state-of-the-art performance on superconductivity prediction benchmarks

## Requirements

The key packages required are:

```
e3nn                  0.4.4
numpy                 1.22.4
pymatgen              2023.2.28
scipy                 1.8.1
timm                  0.4.12
torch                 1.10.2+cu111
torch-cluster         1.6.0
torch-geometric       2.2.0
torch-scatter         2.0.9
torch-sparse          0.6.13
torch-spline-conv     1.2.1
torchaudio            0.10.2 
torchmetrics          0.8.2
torchvision           0.11.3+cu111
tqdm                  4.65.0 
```

Install all dependencies:
```bash
conda env create -f environment.yml
conda activate cross_family_tc
```

## Dataset

The dataset contains crystal structures of superconductors with their critical temperatures (Tc):
- Crystal structure files (CIF format) are located in `datasets/SuperCon/cif/`
- Tc values and family labels are stored in `datasets/SuperCon/df_all_data1202.csv`
- Family information enables cross-family transfer learning

See `datasets/SuperCon/README.md` for detailed dataset documentation.

## Project Structure

```
CrossFamilyTc/
├── conf/                           # Configuration files
│   └── atom_embedding.json         # Atom feature embeddings
├── datasets/                       # Dataset classes and data
│   └── SuperCon/                   # Superconductor dataset
├── examples/                       # Example scripts
│   └── test.py                     # Quick test for environment
├── features/                       # Feature extraction modules
│   ├── atom_feat.py               # Atom featurization
│   ├── get_radius_graph_cutoff_knn.py  # Graph construction
│   ├── identity_disorder.py       # Order/disorder classification
│   └── process_data.py            # Data preprocessing
├── nets/                           # Neural network architectures
│   ├── graph_attention_transformer.py
│   └── ...
├── scripts/                        # Training and inference scripts
│   ├── SuperCon/                   # Training scripts per fold
│   └── infer/                      # Inference scripts
├── engine.py                       # Training/evaluation loops
├── inference.py                    # Inference utilities
├── logger.py                       # Logging utilities
├── main_cross_family.py            # Main training script
├── train_cross_family.py           # Cross-family transfer training
├── optim_factory.py                # Optimizer factory
└── utils.py                        # Utility functions
```

## Quick Start

### Test Environment

Verify your installation by running the test script:
```bash
cd examples
python test.py
```

### Training

Train the cross-family transfer model with 10-fold cross-validation:

```bash
# Train a specific fold
sh scripts/SuperCon/train_[FOLD].sh

# Train all folds
sh scripts/SuperCon/train_all.sh
```

Training options:
- `--order-type`: `all` (default), `order`, or `disorder` 
- `--run-fold`: Fold number (1-10)
- `--epochs`: Number of training epochs
- `--batch-size`: Training batch size
- `--lr`: Learning rate

### Inference

After training, models are saved in `best_models/`. Run inference:

```bash
sh scripts/infer/infer.sh
```

Results are saved to `pred.json`.

## Model Architecture

Our model uses an **E(3)-equivariant graph attention transformer** that:

1. **Encodes atoms** using learnable embeddings with chemical properties
2. **Constructs graphs** based on atomic neighborhoods within a cutoff radius
3. **Applies equivariant attention** layers to learn structural representations  
4. **Transfers knowledge** across superconductor families for improved generalization
5. **Predicts Tc** using a regression head on the graph-level representation

Key hyperparameters:
- Cutoff radius: 8.0 Å
- Maximum neighbors: 32
- Number of basis functions: 128
- Input irreps: 100x0e

## Cross-Family Mixture of Expert Learning

The cross-family mixture of expert mechanism:
- Learns shared representations across superconductor families
- Uses family-specific adaptation layers
- Improves prediction accuracy especially for underrepresented families

## Citation

If you find this work useful, please cite:

```bibtex
@article{crossfamilytc2025,
  title={Cross-Family Knowledge Transfer Improves Prediction of Superconducting Critical Temperature from Crystal Structure},
  author={Khac Gia Hoang Nguyen, Hoang Long Dang, Minh Tri Nguyen},
  journal={},
  year={2025}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- This work builds upon the [SODNet](https://github.com/) framework for learning from ordered and disordered structures
- Dataset from the SuperCon database
