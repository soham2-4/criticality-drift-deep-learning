"""
smoke_test.py
-------------
Runs every architecture for one epoch on random tensors (CPU is fine, no
dataset download) and checks that training, the regularizer and the chi_hat
estimator produce finite numbers.

    python tests/smoke_test.py
"""

import math
import os
import sys
import types

import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import train  # noqa: E402


def fake_loaders(n=64, n_cls=100):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, 3, 32, 32, generator=g)
    y = torch.randint(0, n_cls, (n,), generator=g)
    dl = DataLoader(TensorDataset(x, y), batch_size=32, shuffle=False)
    return dl, dl, n_cls


def main():
    configs = [("mlp", 6), ("mlp", 10), ("resnet18", 6), ("resnet18nobn", 6), ("resnet18gn", 6)]
    for arch, nh in configs:
        for lam in (0.0, 10.0):
            args = types.SimpleNamespace(arch=arch, n_hidden=nh, epochs=1, lr=3e-4,
                                         weight_decay=1e-4, lambda_max=lam, tau=5.0)
            r = train.train_one_run(args, seed=0, loaders=fake_loaders())
            ok = all(math.isfinite(r[k]) for k in ("final_acc", "final_gnv", "final_chi"))
            print(f"{arch:13s} n_hidden={nh:2d} lambda={lam:4g}  chi_hat={r['final_chi']:.4f}"
                  f"  {'OK' if ok else 'FAILED'}")
            assert ok, (arch, nh, lam)
    print("All smoke tests passed.")


if __name__ == "__main__":
    main()
