#!/usr/bin/env bash
# MLP-10L on CIFAR-100 (Table II, Fig. 4)
# Reproduces the runs stored in results/mlp10_cifar100/ (200 epochs each).
# Usage: bash scripts/run_mlp10_cifar100.sh   (from the repository root)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/mlp10_cifar100

# 25 values of lambda_max, seeds 0
for LAM in 0 2 5 10 15 20 25 30 35 40 45 50 55 60 65 70 75 80 85 90 95 100 105 110 115; do
  python src/train.py --arch mlp --n_hidden 10 --dataset cifar100 --epochs 200 \
    --lambda_max "$LAM" --seeds 0 --out_dir "$OUT" "$@"
done
