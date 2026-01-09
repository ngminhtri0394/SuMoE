#!/bin/bash

# Cross-Family Mixture of Expert for Tc Prediction
# Inference script

echo "Cross-Family Mixture of Expert Tc Prediction - Inference"
echo "=========================================================="

export PYTHONNOUSERSITE=True

CUDA_VISIBLE_DEVICES=0 python -u inference.py \
    --model 'best_models/' \
    --data_path 'datasets/SuperCon' \
    --order_type 'all' \
    --output 'predictions.json'

echo "Inference completed. Results saved to predictions.json"
