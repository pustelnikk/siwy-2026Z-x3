"""Model randomization (Adebayo et al., 2018, "Sanity Checks for Saliency Maps").

Two variants, chosen with ``checks.randomization.modes``:

* ``cascading``: layer groups are randomized cumulatively from the output towards the input. Rows have
  ``check="randomization"``.
* ``independent``: one group at a time is randomized while all others keep their trained weights.
  Rows have ``check="randomization_independent"``, so the two curves get separate figures.

After each step the maps are recomputed (for the *original* target class) and compared with the maps of
the trained model. A map that stays similar does not depend on the learned weights.

Deviation from the paper: Adebayo et al. re-initialise weights from a truncated normal distribution
(mean 0, std 0.01 for their CNN; a uniform distribution gave identical results). Here every parameter
tensor is replaced by Gaussian noise with that tensor's own standard deviation (``randomize_``): weights and
biases get mean 0 as in the paper, normalisation scales (centred on 1) keep their mean. This needs no
knowledge of how each architecture was initialised and keeps activations near the trained scale; it should
be reported as such.

Networks with batch norm need one more step. Their running statistics describe the activations of the
*trained* weights; with random weights they no longer fit, the ReLUs of CNN14 switch off layer by layer and
the model stops reacting to its input, so every map is zero and nothing is tested. ``refresh_batch_norm``
therefore re-estimates the statistics of the randomized layers on the analysed clips. The result is an
ordinary random network.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import nn

from audiosanity.checks.base import CheckContext

NAME = "randomization"
BATCH_NORM_CLIPS = 16  # clips used to re-estimate batch-norm statistics
MODES = {"cascading": NAME, "independent": f"{NAME}_independent"}


@torch.no_grad()
def randomize_(modules, generator: torch.Generator) -> None:
    """Replace every parameter by Gaussian noise of its own std; only normalisation scales keep their mean.

    A shared non-zero mean would push whole layers of a ReLU network below zero: the trained batch-norm biases
    of CNN14 average about -1, and keeping that left up to half of the clips with an all-zero gradient.
    """
    for module in modules:
        for name, p in module.named_parameters():
            std = p.std() if p.numel() > 1 else p.abs()
            noise = torch.randn(p.shape, generator=generator).to(p.device, p.dtype)
            is_scale = p.ndim == 1 and not name.endswith("bias")
            p.copy_(noise * std + (p.mean() if is_scale else 0.0))


@torch.no_grad()
def refresh_batch_norm(model, modules, waves) -> None:
    """Re-estimate the running statistics of every batch norm inside ``modules`` (no-op if there is none)."""
    layers = [m for mod in modules for m in mod.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not layers:
        return
    momentum = [m.momentum for m in layers]
    for m in layers:
        m.reset_running_stats()
        m.momentum = None  # plain average instead of an exponential one
        m.train()
    model(model.features(waves[:BATCH_NORM_CLIPS]))
    for m, value in zip(layers, momentum, strict=True):
        m.momentum = value
        m.eval()


@contextmanager
def randomized(modules, generator: torch.Generator) -> Iterator[None]:
    """Randomize ``modules`` inside the block and restore their trained state afterwards."""
    tensors = [t for m in modules for t in (*m.parameters(), *m.buffers())]
    saved = [t.detach().clone() for t in tensors]
    randomize_(modules, generator)
    try:
        yield
    finally:
        with torch.no_grad():
            for p, value in zip(tensors, saved, strict=True):
                p.copy_(value)


def selected_groups(model, cfg) -> list:
    groups = model.layer_groups()
    max_groups = cfg.checks.randomization.max_groups
    return groups if max_groups is None else groups[:max_groups]


def modes(ctx: CheckContext) -> list[str]:
    selected = list(ctx.cfg.checks.randomization.modes)
    unknown = set(selected) - set(MODES)
    if unknown:
        raise ValueError(f"unknown randomization modes {sorted(unknown)}; available: {sorted(MODES)}")
    return selected


def n_rounds(ctx: CheckContext) -> int:
    return len(selected_groups(ctx.model, ctx.cfg)) * len(modes(ctx))


def _recompute(ctx: CheckContext, model, check: str, step: int, name: str) -> list[dict]:
    rows = []
    for method, orig in ctx.originals.items():
        rand = ctx.explain(ctx.windows, method, model=model, targets=orig.targets)
        rows += ctx.compare(
            orig.maps, rand.maps, check=check, method=method, condition=f"{step:02d}_{name}", step=step
        )
    ctx.progress(f"{check} {step:02d}_{name}")
    return rows


def run(ctx: CheckContext) -> list[dict]:
    rows = []
    for mode in modes(ctx):
        check = MODES[mode]
        model = copy.deepcopy(ctx.model)
        groups = selected_groups(model, ctx.cfg)
        seed = ctx.cfg.checks.randomization.seed
        generator = torch.Generator().manual_seed(ctx.cfg.seed if seed is None else seed)
        for method, orig in ctx.originals.items():
            rows += ctx.control(orig.maps, check=check, method=method, step=0)
        done = []  # modules randomized so far (cascading)
        for step, (name, modules) in enumerate(groups, start=1):
            if mode == "cascading":
                randomize_(modules, generator)
                done += modules
                refresh_batch_norm(model, done, ctx.windows)
                rows += _recompute(ctx, model, check, step, name)
            else:
                with randomized(modules, generator):
                    refresh_batch_norm(model, modules, ctx.windows)
                    rows += _recompute(ctx, model, check, step, name)
        del model
    return rows
