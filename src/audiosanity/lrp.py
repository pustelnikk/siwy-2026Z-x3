"""Layer-wise relevance propagation (Bach et al., 2015) for all three architectures.

LRP is written as "input x modified gradient": forward hooks return exactly the same values as the
original layers, but with a different backward pass, so ``x * grad`` at the input is the relevance. A layer
``y = f(x)`` replaced by ``z(x) * (y / z(x)).detach()`` keeps its value ``y`` and passes relevance on in
proportion to the contributions in ``z``.

Rules, chosen by module type:

    convolution + batch norm      z+ rule on the merged layer: only contributions ``x w > 0`` count (Montavon
                                  et al., 2017). This is the modified-backpropagation rule whose maps were
                                  found to ignore the later layers of image CNNs (Sixt et al., 2020)
    linear, pooling, sums,        LRP-0: contributions ``x w`` with their signs (plain gradient x input)
    convolution without batch norm
    ReLU, GELU, input norm        identity: elementwise layers pass relevance through
    layer norm, group norm        the standard deviation is treated as a constant (Ali et al., 2022)
    attention                     the attention weights are treated as constants (Ali et al., 2022)

So CNN14 gets the usual composite (z+ in the convolutions, LRP-0 in the dense layers), while the transformers
get the conservative-propagation variant of Ali et al. (arXiv:2202.07304), which has no z+ step. The two are
different members of the LRP family and must be reported as such. Biases absorb relevance.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn

from audiosanity.models.base import AudioClassifier
from audiosanity.models.panns import InputNorm

EPS = 1e-9


def _stabilise(z: torch.Tensor) -> torch.Tensor:
    """Push values away from zero, keeping their sign."""
    return z + torch.where(z >= 0, EPS, -EPS)


def _identity(module, args, out):
    x = args[0]
    return x * (out / _stabilise(x)).detach()


def _constant(module, args, out):
    return out.detach()


def _layer_norm(module: nn.LayerNorm, args, out):
    x = args[0]
    dims = tuple(range(-len(module.normalized_shape), 0))
    centred = x - x.mean(dims, keepdim=True)
    y = centred / torch.sqrt(x.var(dims, keepdim=True, unbiased=False) + module.eps).detach()
    return y if module.weight is None else y * module.weight + module.bias


def _group_norm(module: nn.GroupNorm, args, out):
    x = args[0]
    g = x.reshape(len(x), module.num_groups, -1)
    centred = g - g.mean(-1, keepdim=True)
    y = centred / torch.sqrt(g.var(-1, keepdim=True, unbiased=False) + module.eps).detach()
    shape = (1, -1, *[1] * (x.ndim - 2))
    return y.view_as(x) * module.weight.view(shape) + module.bias.view(shape)


def _z_plus(conv: nn.Conv2d, bn: nn.BatchNorm2d, inputs: dict):
    """Hook for ``bn`` that redistributes the output of ``bn(conv(x))`` by the z+ rule."""

    def hook(module, args, out):
        x = inputs.pop(conv)
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        weight = conv.weight * scale.view(-1, 1, 1, 1)
        options = dict(stride=conv.stride, padding=conv.padding, dilation=conv.dilation, groups=conv.groups)
        z = F.conv2d(x.clamp(min=0), weight.clamp(min=0), **options)
        if (x < 0).any():  # only the first convolution sees negative inputs
            z = z + F.conv2d(x.clamp(max=0), weight.clamp(max=0), **options)
        ratio = (out / (z + EPS)).detach()
        # ``z * ratio`` equals ``out`` up to rounding, except where z = 0 (out is then pure bias): the rest is
        # added as a constant so that the forward pass is unchanged everywhere.
        relevant = z * ratio
        return relevant + (out - relevant).detach()

    return hook


@contextmanager
def lrp_rules(model: nn.Module) -> Iterator[None]:
    """Inside the block, the gradient of ``model`` follows the rules above; its outputs do not change."""
    handles, inputs = [], {}

    def remember(conv, args, out):
        inputs[conv] = args[0]

    try:
        for parent in model.modules():
            children = list(parent.named_children())
            for (_, a), (_, b) in zip(children[:-1], children[1:], strict=True):
                if isinstance(a, nn.Conv2d) and isinstance(b, nn.BatchNorm2d):
                    handles += [
                        a.register_forward_hook(remember),
                        b.register_forward_hook(_z_plus(a, b, inputs)),
                    ]
            for name, child in children:
                if name in ("q_proj", "k_proj"):  # constant queries and keys = constant attention weights
                    hook = _constant
                elif isinstance(child, (nn.ReLU, nn.GELU, InputNorm)) or "GELU" in type(child).__name__:
                    hook = _identity
                elif isinstance(child, nn.LayerNorm):
                    hook = _layer_norm
                elif isinstance(child, nn.GroupNorm):
                    hook = _group_norm
                else:
                    continue
                handles.append(child.register_forward_hook(hook))
        yield
    finally:
        for handle in handles:
            handle.remove()


def lrp(model: AudioClassifier, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Relevance of every input cell for the target logit."""
    x = inputs.detach().clone().requires_grad_(True)
    with torch.enable_grad(), lrp_rules(model):
        score = model(x).gather(1, targets[:, None]).sum()
        (grad,) = torch.autograd.grad(score, x)
    return (x * grad).detach()
