#!/usr/bin/env bash
# Variance-ratio vs mean-field estimator, MLP-6L on CIFAR-100, one seed (Sec. III.D, Table I, Fig. 1).
# Usage: bash scripts/run_diagnostic_mf.sh   (from the repository root)
set -euo pipefail
cd "$(dirname "$0")/.."
for LAM in 0 50; do
  python src/diagnose_mf.py --lambda_max "$LAM" --out_dir results/diagnostic_mlp6_cifar100 "$@"
done
