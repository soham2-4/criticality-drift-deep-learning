#!/usr/bin/env bash
# MLP-6L on CIFAR-100: 23-point lambda sweep (Tables II-III, Figs. 2b, 3)
# Reproduces the runs stored in results/mlp6_cifar100/ (200 epochs each).
# Usage: bash scripts/run_mlp6_cifar100.sh   (from the repository root)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/mlp6_cifar100

# 4 values of lambda_max, seeds 0 1 2 3 4
for LAM in 0 5 50 100; do
  python src/train.py --arch mlp --n_hidden 6 --dataset cifar100 --epochs 200 \
    --lambda_max "$LAM" --seeds 0 1 2 3 4 --out_dir "$OUT" "$@"
done

# 19 values of lambda_max, seeds 0
for LAM in 10 15 20 25 30 35 40 45 55 60 65 70 75 80 85 90 95 105 110; do
  python src/train.py --arch mlp --n_hidden 6 --dataset cifar100 --epochs 200 \
    --lambda_max "$LAM" --seeds 0 --out_dir "$OUT" "$@"
done
