"""
models.py
---------
Architectures used in the paper.

  MLP                     GELU MLP of configurable depth (MLP-6L: n_hidden=6,
                          MLP-10L: n_hidden=10), width 512.
  get_resnet18            ResNet-18 with BatchNorm (CIFAR stem).
  get_resnet18_nobn       ResNet-18 with every BatchNorm2d replaced by Identity.
  get_resnet18_groupnorm  ResNet-18 with every BatchNorm2d replaced by
                          GroupNorm(32) (16 groups if 32 does not divide C).

Every model exposes two layer lists:
  .layer_list        layers penalised by the criticality regularizer
                     (they have a .weight, so the penalty has a gradient)
  .estimator_layers  layers at which chi_hat is measured
For the MLP both lists are the hidden-layer nn.Linear modules (all Linear
layers except the classifier). For ResNet-18, .layer_list is every second
Conv2d inside the residual stages (in module order, 1x1 shortcut convs
included) and .estimator_layers are the eight residual blocks.
"""

from typing import List

import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────
# MLP with GELU
# ─────────────────────────────────────────────────────────────

class MLP(nn.Module):
    def __init__(self,
                 in_dim: int = 3072,
                 hidden: int = 512,
                 n_hidden: int = 6,
                 out_dim: int = 10,
                 activation: str = "gelu"):
        super().__init__()
        act_fn = {"gelu": nn.GELU, "relu": nn.ReLU, "tanh": nn.Tanh}[activation]
        dims = [in_dim] + [hidden] * n_hidden + [out_dim]
        layers = []
        self._linears: List[nn.Linear] = []

        for i in range(len(dims) - 1):
            lin = nn.Linear(dims[i], dims[i + 1])
            self._linears.append(lin)
            layers.append(lin)
            if i < len(dims) - 2:
                layers.append(act_fn())

        self.net = nn.Sequential(*layers)
        self.layer_list = self._linears[:-1]
        self.estimator_layers = self._linears[:-1]
        self.monitored_layers = self.layer_list

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.view(x.size(0), -1))


# ─────────────────────────────────────────────────────────────
# ResNet-18 variants
# ─────────────────────────────────────────────────────────────

class _MonitoredBlock(nn.Module):
    """
    Thin wrapper around a torchvision BasicBlock so that a forward hook sees
    the block input h_in and the block output h_out.

    Note: torchvision's BasicBlock applies a ReLU after the skip addition,
    so h_out = ReLU(h_in + F(h_in)) (with F's input projected in downsample
    blocks).
    """

    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x):
        return self.block(x)


def _build_resnet_layers(model):
    """Wrap every residual block and collect the Conv2d layers inside them."""
    monitored_blocks = []
    conv_layers = []
    for stage_name in ["layer1", "layer2", "layer3", "layer4"]:
        stage = getattr(model, stage_name)
        for i in range(len(stage)):
            block = stage[i]
            wrapper = _MonitoredBlock(block)
            stage[i] = wrapper
            monitored_blocks.append(wrapper)
            for m in block.modules():
                if isinstance(m, nn.Conv2d):
                    conv_layers.append(m)
    return conv_layers, monitored_blocks


def _cifar_resnet18(num_classes: int) -> nn.Module:
    from torchvision.models import resnet18
    model = resnet18(weights=None, num_classes=num_classes)
    # CIFAR stem: 3x3 conv, stride 1, no max-pool
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def _finish_resnet(model: nn.Module) -> nn.Module:
    conv_layers, monitored_blocks = _build_resnet_layers(model)
    model.layer_list = conv_layers[::2]          # regularizer
    model.estimator_layers = monitored_blocks    # chi estimator
    model.monitored_layers = model.layer_list
    return model


def get_resnet18(num_classes: int = 10) -> nn.Module:
    """ResNet-18 with BatchNorm."""
    return _finish_resnet(_cifar_resnet18(num_classes))


def get_resnet18_nobn(num_classes: int = 10) -> nn.Module:
    """ResNet-18 with every BatchNorm2d replaced by nn.Identity()."""
    model = _cifar_resnet18(num_classes)

    def remove_bn(module: nn.Module) -> None:
        for name, child in module.named_children():
            if isinstance(child, nn.BatchNorm2d):
                setattr(module, name, nn.Identity())
            else:
                remove_bn(child)

    remove_bn(model)
    return _finish_resnet(model)


def get_resnet18_groupnorm(num_classes: int = 10,
                           num_groups: int = 32) -> nn.Module:
    """ResNet-18 with every BatchNorm2d replaced by GroupNorm(num_groups)."""
    model = _cifar_resnet18(num_classes)

    def replace_bn_with_gn(module: nn.Module) -> None:
        for name, child in module.named_children():
            if isinstance(child, nn.BatchNorm2d):
                nc = child.num_features
                ng = num_groups if (nc >= num_groups and nc % num_groups == 0) else 16
                setattr(module, name, nn.GroupNorm(ng, nc))
            else:
                replace_bn_with_gn(child)

    replace_bn_with_gn(model)
    return _finish_resnet(model)
