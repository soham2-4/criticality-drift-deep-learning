"""
criticality.py
--------------
Criticality regularizer and its warm-up schedule.

    L_crit = (1/L) * sum_l (chi_hat_l - 1)^2
    chi_hat_l = (||W_l||_F^2 / N_in) * s_l

s_l = Var(layer output) / Var(layer input) is read by a forward hook during
the training forward pass and treated as a constant (detached), so the
penalty's gradient flows through ||W_l||_F^2 only.

    lambda(t) = lambda_max * (1 - exp(-t / tau)),   t = epoch
"""

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn


class SlopeCapture:
    """Caches Var(out)/Var(in) for each layer on every forward pass."""

    def __init__(self, layers: List[nn.Module]):
        self.layers = layers
        self._slope_cache: Dict[int, float] = {}
        self._hooks = []
        self._register()

    def _register(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

        for idx, layer in enumerate(self.layers):
            def make_hook(i):
                def hook(module, inp, out):
                    pre = inp[0].detach() if (inp and inp[0] is not None) else None
                    post = out.detach()
                    post_f = post.flatten(1) if post.dim() > 2 else post
                    if pre is not None:
                        var_in = pre.flatten(1).var(dim=0).mean().item()
                        var_out = post_f.var(dim=0).mean().item()
                        self._slope_cache[i] = (var_out / var_in
                                                if var_in > 1e-10 else float("nan"))
                    else:
                        self._slope_cache[i] = post_f.var(dim=0).mean().item()
                return hook
            self._hooks.append(layer.register_forward_hook(make_hook(idx)))

    def slopes(self) -> List[float]:
        return [self._slope_cache.get(i, float("nan")) for i in range(len(self.layers))]

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


class CriticalityLoss(nn.Module):
    """Call after the model's forward pass; returns (L_crit, per-layer chi_hat)."""

    def __init__(self, layers: List[nn.Module]):
        super().__init__()
        self.layers = layers
        self.capture = SlopeCapture(layers)

    def forward(self) -> Tuple[torch.Tensor, List[float]]:
        slopes = self.capture.slopes()
        loss = None
        chi_vals = []
        ref_param = next((p for layer in self.layers for p in layer.parameters()
                          if p.requires_grad), None)

        for idx, layer in enumerate(self.layers):
            s = slopes[idx]
            if np.isnan(s) or s < 1e-8:
                chi_vals.append(float("nan"))
                continue
            if hasattr(layer, "weight") and layer.weight is not None:
                W = layer.weight
                W_flat = W.flatten(1) if W.dim() > 2 else W
                chi_hat = (W_flat.norm(p="fro") ** 2 / W_flat.shape[1]) * s
                penalty = (chi_hat - 1.0) ** 2
                loss = penalty if loss is None else loss + penalty
                chi_vals.append(chi_hat.item())
            else:
                # layer without a weight: logged, contributes no gradient
                chi_vals.append(float(s))
                if ref_param is not None:
                    penalty = ref_param.new_zeros(()) + (float(s) - 1.0) ** 2
                    loss = penalty if loss is None else loss + penalty

        if loss is None:
            loss = ref_param.new_zeros(()) if ref_param is not None else torch.zeros(())
        n_valid = sum(1 for v in chi_vals if not np.isnan(v))
        return loss / max(n_valid, 1), chi_vals

    def remove(self):
        self.capture.remove()


class LambdaSchedule:
    def __init__(self, lambda_max: float, tau: float = 5.0):
        self.lambda_max = lambda_max
        self.tau = tau

    def __call__(self, epoch: int) -> float:
        return self.lambda_max * (1.0 - math.exp(-epoch / self.tau))
