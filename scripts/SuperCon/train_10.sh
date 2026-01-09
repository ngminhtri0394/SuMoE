#!/bin/bash
#SBATCH --job-name=CrossFamilyTc_10
#SBATCH --output=logs/CrossFamilyTc_10.out
#SBATCH --error=logs/CrossFamilyTc_10.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --qos=batch-short
#SBATCH --cpus-per-task=5
#SBATCH --time=72:00:00

# Cross-Family Mixture of Expert for Tc Prediction
# Training script for fold 10

eval "$(conda shell.bash hook)"
module load Anaconda3
source activate
conda activate cross_family_tc
export PYTHONNOUSERSITE=True    # prevent using packages from base

CUDA_VISIBLE_DEVICES=0 python -u main_cross_family.py \
    --output-dir 'models/SuperCon/' \
    --model-name 'graph_attention_transformer_nonlinear_l2_e3_noNorm' \
    --input-irreps '100x0e' \
    --data-path 'datasets/SuperCon' \
    --order-type 'all' \
    --run-fold 100 \
    --feature-type 'crystalnet' \
    --batch-size 64 \
    --epochs 150 \
    --radius 8.0 \
    --num-basis 128 \
    --drop-path 0.0 \
    --weight-decay 5e-3 \
    --lr 5e-5 \
    --min-lr 1e-6 \
    --cross-family \
    --family-weight 0.1 \
    --no-model-ema \
    --no-amp
