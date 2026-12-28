#!/usr/bin/env bash
# ResNet-18 + BatchNorm on CIFAR-100 (Table IV, Fig. 5)
# Reproduces the runs stored in results/resnet18_cifar100/ (200 epochs each).
# Usage: bash scripts/run_resnet18_cifar100.sh   (from the repository root)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/resnet18_cifar100

# 8 values of lambda_max, seeds 0
for LAM in 0 0.5 1 5 10 50 100 500; do
  python src/train.py --arch resnet18 --dataset cifar100 --epochs 200 \
    --lambda_max "$LAM" --seeds 0 --out_dir "$OUT" "$@"
done
