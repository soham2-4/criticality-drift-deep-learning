#!/usr/bin/env bash
# ResNet-18, no normalization, CIFAR-100 (Table IV, Fig. 5)
# Reproduces the runs stored in results/resnet18nobn_cifar100/ (200 epochs each).
# Usage: bash scripts/run_resnet18nobn_cifar100.sh   (from the repository root)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/resnet18nobn_cifar100

# 18 values of lambda_max, seeds 0
for LAM in 0 0.5 1 2 5 10 15 20 30 40 50 60 70 80 90 100 110 150; do
  python src/train.py --arch resnet18nobn --dataset cifar100 --epochs 200 \
    --lambda_max "$LAM" --seeds 0 --out_dir "$OUT" "$@"
done
