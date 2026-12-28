"""
chi_estimation.py
-----------------
Measures the criticality statistic chi_hat with forward hooks on
model.estimator_layers. The global value is the mean over layers, averaged
over test batches.

Layers with a weight (MLP: nn.Linear), with h_in the layer input and
h_out = W h_in + b the layer output (pre-activation):

    chi_hat_l = (||W||_F^2 / N_in) * Var(h_out) / Var(h_in)

ResNet residual blocks (no weight), with h_in the block input and h_out the
block output:

    chi_hat_res = Var(h_out - h_in) / Var(h_in)   same-shape blocks
    chi_hat_res = Var(h_out) / Var(h_in)          downsample blocks

Var(.) is the per-unit variance over the batch, averaged over units.
"""

from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn


def get_leaf_linear_layers(module: nn.Module) -> List[nn.Module]:
    return [m for m in module.modules() if isinstance(m, (nn.Linear, nn.Conv2d))]


class ChiEstimator:
    def __init__(self, model: nn.Module):
        self.model = model
        layers = (getattr(model, "estimator_layers", None)
                  or getattr(model, "layer_list", None)
                  or get_leaf_linear_layers(model))
        self.monitor_layers = layers
        self._pre_cache: Dict[int, torch.Tensor] = {}
        self._out_cache: Dict[int, torch.Tensor] = {}
        self._hooks = []
        self._register()

    def _register(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._pre_cache.clear()
        self._out_cache.clear()

        for idx, layer in enumerate(self.monitor_layers):
            def make_hook(i):
                def hook(module, inp, out):
                    if inp and inp[0] is not None:
                        self._pre_cache[i] = inp[0].detach()
                    self._out_cache[i] = out.detach()
                return hook
            self._hooks.append(layer.register_forward_hook(make_hook(idx)))

    def _chi_for_layer(self, layer, idx: int) -> float:
        if idx not in self._pre_cache or idx not in self._out_cache:
            return float("nan")

        h_in = self._pre_cache[idx]
        h_out = self._out_cache[idx]

        if hasattr(layer, "weight") and layer.weight is not None:
            pre_f = h_in.flatten(1)
            out_f = h_out.flatten(1) if h_out.dim() > 2 else h_out
            var_in = pre_f.var(dim=0).mean().item()
            var_out = out_f.var(dim=0).mean().item()
            if var_in < 1e-10:
                return float("nan")
            W = layer.weight.detach()
            if W.dim() > 2:
                W = W.flatten(1)
            w_term = (W.norm(p="fro") ** 2 / W.shape[1]).item()
            return w_term * (var_out / var_in)

        # residual block
        pre_f = h_in.flatten(1)
        out_f = h_out.flatten(1)
        var_in = pre_f.var(dim=0).mean().item()
        if var_in < 1e-10:
            return float("nan")
        if pre_f.shape == out_f.shape:
            return (out_f - pre_f).var(dim=0).mean().item() / var_in
        return out_f.var(dim=0).mean().item() / var_in

    def compute(self) -> List[float]:
        return [self._chi_for_layer(layer, idx)
                for idx, layer in enumerate(self.monitor_layers)]

    def mean_chi(self) -> float:
        vals = [v for v in self.compute() if not (np.isnan(v) or np.isinf(v))]
        return float(np.mean(vals)) if vals else float("nan")

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


@torch.no_grad()
def measure_chi_on_loader(model, loader, device, n_batches=10):
    """Mean chi_hat over the first n_batches of `loader` (model in eval mode)."""
    estimator = ChiEstimator(model)
    model.eval()
    all_chi = []
    for i, (x, _) in enumerate(loader):
        if i >= n_batches:
            break
        model(x.to(device))
        chi = estimator.mean_chi()
        if not np.isnan(chi) and not np.isinf(chi):
            all_chi.append(chi)
    estimator.remove_hooks()
    return float(np.mean(all_chi)) if all_chi else float("nan")
