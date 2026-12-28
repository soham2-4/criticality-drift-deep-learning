#!/usr/bin/env bash
# MLP-6L on CIFAR-10 (Table II, Fig. 2a)
# Reproduces the runs stored in results/mlp6_cifar10/ (200 epochs each).
# Usage: bash scripts/run_mlp6_cifar10.sh   (from the repository root)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/mlp6_cifar10

# 4 values of lambda_max, seeds 0 1 2 3 4
for LAM in 0 0.1 1 5; do
  python src/train.py --arch mlp --n_hidden 6 --dataset cifar10 --epochs 200 \
    --lambda_max "$LAM" --seeds 0 1 2 3 4 --out_dir "$OUT" "$@"
done
