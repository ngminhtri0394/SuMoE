#!/bin/bash

# Cross-Family Knowledge Transfer for Tc Prediction
# Script to train all 10 folds

echo "Starting Cross-Family Tc Prediction Training - All Folds"
echo "=========================================================="

for fold in {1..10}; do
    echo "Training fold $fold..."
    sh scripts/SuperCon/train_${fold}.sh
    echo "Completed fold $fold"
    echo ""
done

echo "All folds completed!"
