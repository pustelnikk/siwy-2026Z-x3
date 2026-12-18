"""Attribution methods and the ``explain`` entry point that maps waveforms to attribution grids.

To add a method, write a function ``(model, inputs, targets, cfg, baselines) -> attributions`` (same
shape as ``inputs``) and register it in ``METHODS``. ``baselines`` is only computed for methods listed in
``BASELINE_METHODS`` (``None`` otherwise). A method that cannot be applied to an architecture
must be listed in ``UNAVAILABLE`` - it is then reported as unavailable, never as failing.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from captum.attr import GuidedBackprop, InputXGradient, IntegratedGradients, NoiseTunnel, Saliency

from audiosanity.lrp import lrp
from audiosanity.models.base import AudioClassifier

AttributionFn = Callable[
    [AudioClassifier, torch.Tensor, torch.Tensor, object, torch.Tensor | None], torch.Tensor
]

# Reference input of Integrated Gradients and Occlusion. The verdict of input invariance depends on it
# (Kindermans et al., 2017), so it is a config choice (``ig_baseline``, ``occlusion_baseline``):
#   zero     - zeros in model-input space; for AST and PANNs that is the dataset-mean log-mel, *not* silence
#   silence  - the model input of an all-zero waveform, i.e. true silence through the model's own front
#              end; it moves with a constant input shift, like the "black image" baseline of Kindermans et al.
#   mean     - per-clip mean of the model input
BASELINES = ("zero", "silence", "mean")


def make_baseline(model: AudioClassifier, waves: np.ndarray, inputs: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "zero":
        return torch.zeros_like(inputs)
    if kind == "silence":
        return model.features(np.zeros_like(waves))
    if kind == "mean":
        return inputs.mean(dim=tuple(range(1, inputs.ndim)), keepdim=True).expand_as(inputs).contiguous()
    raise ValueError(f"unknown baseline {kind!r}; available: {list(BASELINES)}")


def _saliency(model, inputs, targets, cfg, baselines=None):
    return Saliency(model).attribute(inputs, target=targets, abs=False)


def _input_x_gradient(model, inputs, targets, cfg, baselines=None):
    return InputXGradient(model).attribute(inputs, target=targets)


def _integrated_gradients(model, inputs, targets, cfg, baselines=None):
    return IntegratedGradients(model).attribute(
        inputs,
        baselines=baselines,
        target=targets,
        n_steps=cfg.ig_steps,
        internal_batch_size=cfg.internal_batch_size,
    )


def _smoothgrad(model, inputs, targets, cfg, baselines=None):
    stdev = float(cfg.smoothgrad_noise * (inputs.max() - inputs.min()))
    return NoiseTunnel(Saliency(model)).attribute(
        inputs,
        nt_type="smoothgrad",
        nt_samples=cfg.smoothgrad_samples,
        # captum runs (clips in batch) x nt_samples_batch_size inputs at once
        nt_samples_batch_size=max(1, cfg.internal_batch_size // len(inputs)),
        stdevs=stdev,
        target=targets,
        abs=False,
    )


def _guided_backprop(model, inputs, targets, cfg, baselines=None):
    """Only defined for ReLU networks: Captum overrides the gradient of ``nn.ReLU`` modules and leaves every
    other activation alone, so on a GELU transformer it would silently return plain gradients."""
    if not any(isinstance(m, torch.nn.ReLU) for m in model.modules()):
        raise ValueError(f"guided_backprop needs nn.ReLU modules, {type(model).__name__} has none")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Setting backward hooks on ReLU")
        return GuidedBackprop(model).attribute(inputs, target=targets)


def _lrp(model, inputs, targets, cfg, baselines=None):
    return lrp(model, inputs, targets)


def _starts(size: int, window: int, stride: int) -> list[int]:
    """Start positions of windows that cover ``size`` cells; the last window may stick out."""
    return list(range(0, max(size - window, 0) + stride, stride))


@torch.no_grad()
def _occlusion(model, inputs, targets, cfg, baselines=None):
    """Drop of the target logit when a window is replaced by the baseline (Zeiler & Fergus, 2014).

    Windows are given in seconds and, for spectrogram models, in equal frequency bands, so every
    architecture is probed at the same resolution. A cell covered by several windows gets their mean.
    Same result as ``captum.attr.Occlusion``, but windows that change nothing (the padding of AST, digital
    silence) are skipped and the forward passes run in half precision on the GPU, ~10x faster for AST.
    """
    samples_per_step = model.hop_length if inputs.ndim == 3 else 1  # spectrogram frames or samples
    steps = model.sample_rate / samples_per_step
    window, stride = (max(1, round(s * steps)) for s in (cfg.occlusion_seconds, cfg.occlusion_stride))
    masks = [(slice(None), slice(t, t + window)) for t in _starts(inputs.shape[1], window, stride)]
    if inputs.ndim == 3:
        edges = np.linspace(0, inputs.shape[2], cfg.occlusion_bands + 1).round().astype(int)
        masks = [(*m, slice(lo, hi)) for m in masks for lo, hi in zip(edges[:-1], edges[1:], strict=True)]
    changes = inputs != baselines

    def score(x: torch.Tensor, repeats: int) -> torch.Tensor:
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.device.type == "cuda"):
            logits = model(x)
        return logits.float().gather(1, targets.repeat(repeats)[:, None]).view(repeats, len(inputs))

    total, count = torch.zeros_like(inputs), torch.zeros_like(inputs)
    original = score(inputs, 1)
    active = [m for m in masks if changes[m].any()]
    per_pass = max(1, cfg.occlusion_batch_size // len(inputs))
    for i in range(0, len(active), per_pass):
        chunk = active[i : i + per_pass]
        x = inputs.repeat(len(chunk), *[1] * (inputs.ndim - 1))
        for k, mask in enumerate(chunk):
            x[k * len(inputs) : (k + 1) * len(inputs)][mask] = baselines[mask]
        for mask, drop in zip(chunk, original - score(x, len(chunk)), strict=True):
            total[mask] += drop.view(-1, *[1] * (inputs.ndim - 1))
    for mask in masks:
        count[mask] += 1
    return total / count.clamp(min=1)


METHODS: dict[str, AttributionFn] = {
    "saliency": _saliency,
    "input_x_gradient": _input_x_gradient,
    "integrated_gradients": _integrated_gradients,
    "smoothgrad": _smoothgrad,
    "guided_backprop": _guided_backprop,
    "lrp": _lrp,
    "occlusion": _occlusion,
}

# Methods that take a reference input -> config field with its kind; ``explain`` builds it.
BASELINE_METHODS = {"integrated_gradients": "ig_baseline", "occlusion": "occlusion_baseline"}

# (method, architecture class name) pairs that cannot be computed, e.g. Grad-CAM on a waveform model.
UNAVAILABLE: set[tuple[str, str]] = {
    ("guided_backprop", "ASTClassifier"),  # GELU, no ReLU whose gradient could be guided
    ("guided_backprop", "Wav2Vec2Classifier"),
}


def is_available(method: str, model: AudioClassifier) -> bool:
    return (method, type(model).__name__) not in UNAVAILABLE


@dataclass
class Explanation:
    maps: np.ndarray  # (B, T, F) signed attributions on the model grid
    targets: np.ndarray  # (B,) explained class indices
    scores: np.ndarray  # (B,) model score of the explained class
    probs: np.ndarray | None = None  # (B, n_classes) all model scores (softmax / sigmoid)


def explain(
    model: AudioClassifier,
    waves: np.ndarray,
    method: str,
    cfg,
    targets: np.ndarray | None = None,
    seed: int = 0,
) -> Explanation:
    """Compute attribution grids for a batch of equal-length waveforms ``(B, N)``.

    If ``targets`` is None the top predicted class of each clip is explained.
    """
    if method not in METHODS:
        raise ValueError(f"unknown attribution method {method!r}; available: {sorted(METHODS)}")
    fn = METHODS[method]
    maps, out_targets, scores, all_probs = [], [], [], []
    for start in range(0, len(waves), cfg.batch_size):
        batch = np.asarray(waves[start : start + cfg.batch_size], dtype=np.float32)
        inputs = model.features(batch)
        probs = model.predict_proba(batch)
        if targets is None:
            batch_targets = probs.argmax(axis=1)
        else:
            batch_targets = np.asarray(targets[start : start + cfg.batch_size])
        baselines = None
        if method in BASELINE_METHODS:
            baselines = make_baseline(model, batch, inputs, getattr(cfg, BASELINE_METHODS[method]))
        torch.manual_seed(seed + start)  # reproducible noise for stochastic methods
        attr = fn(model, inputs, torch.as_tensor(batch_targets, device=model.device), cfg, baselines)
        maps.append(model.to_grid(attr, batch.shape[-1]))
        out_targets.append(batch_targets)
        scores.append(probs[np.arange(len(batch)), batch_targets])
        all_probs.append(probs)
    return Explanation(
        np.concatenate(maps), np.concatenate(out_targets), np.concatenate(scores), np.concatenate(all_probs)
    )
