import copy

import numpy as np
import pytest
import torch

from audiosanity.attribution import METHODS, explain, is_available
from audiosanity.checks.randomization import randomize_, randomized, refresh_batch_norm
from audiosanity.config import AttributionConfig
from audiosanity.data import center_window

SR = 16_000
CFG = AttributionConfig(batch_size=2, ig_steps=4, smoothgrad_samples=4)


def test_grid_shape_and_reference(tiny_model, clips):
    waves = np.stack([center_window(c.wave, SR) for c in clips])
    exp = explain(tiny_model, waves, "saliency", CFG)
    ref = tiny_model.reference(waves)
    assert exp.maps.ndim == 3 and exp.maps.shape[0] == len(clips)
    assert exp.maps.shape == ref.shape
    # one frame per hop: about 100 frames per second
    assert abs(exp.maps.shape[1] - SR // tiny_model.hop_length) <= 3


def test_all_methods_run_and_fixed_targets_are_used(tiny_model, clips):
    waves = np.stack([center_window(c.wave, SR) for c in clips])
    targets = np.array([1, 2, 3])
    for method in METHODS:
        if not is_available(method, tiny_model):
            continue
        exp = explain(tiny_model, waves, method, CFG, targets=targets)
        np.testing.assert_array_equal(exp.targets, targets)
        assert np.isfinite(exp.maps).all()
        assert np.abs(exp.maps).sum() > 0


def test_layer_groups_cover_every_parameter(tiny_model):
    grouped = {id(p) for _, mods in tiny_model.layer_groups() for m in mods for p in m.parameters()}
    # masked_spec_embed (wav2vec2) is only used for masking during pre-training
    used = {id(p) for n, p in tiny_model.named_parameters() if "masked_spec_embed" not in n}
    assert grouped == used


def test_randomize_changes_only_selected_group(tiny_model):
    model = copy.deepcopy(tiny_model)
    groups = model.layer_groups()
    head, rest = groups[0][1], [m for _, mods in groups[1:] for m in mods]
    rest_before = [p.clone() for m in rest for p in m.parameters()]
    head_before = [p.clone() for m in head for p in m.parameters()]

    randomize_(head, torch.Generator().manual_seed(0))

    head_after = [p for m in head for p in m.parameters()]
    assert any(not torch.equal(a, b) for a, b in zip(head_before, head_after, strict=True))
    rest_after = [p for m in rest for p in m.parameters()]
    assert all(torch.equal(a, b) for a, b in zip(rest_before, rest_after, strict=True))


def test_randomized_restores_trained_weights(tiny_model):
    model = copy.deepcopy(tiny_model)
    name, modules = model.layer_groups()[1]
    if name == "fc1":  # CNN14: take a group with batch norm, whose buffers must be restored too
        name, modules = model.layer_groups()[2]
    before = [p.clone() for p in model.state_dict().values()]
    waves = np.random.default_rng(0).normal(0, 0.1, (3, SR)).astype(np.float32)
    with randomized(modules, torch.Generator().manual_seed(0)):
        refresh_batch_norm(model, modules, waves)
        inside = [p.clone() for p in model.state_dict().values()]
    after = list(model.state_dict().values())
    assert any(not torch.equal(a, b) for a, b in zip(before, inside, strict=True)), name
    assert all(torch.equal(a, b) for a, b in zip(before, after, strict=True))


@pytest.mark.parametrize("seed", range(4))
def test_fully_randomized_model_still_reacts_to_every_clip(tiny_model, clips, seed):
    """Otherwise maps are zero and the randomization check tests nothing (CNN14 with stale batch norm or
    negative biases)."""
    model = copy.deepcopy(tiny_model)
    waves = np.stack([center_window(c.wave, SR) for c in clips])
    generator, done = torch.Generator().manual_seed(seed), []
    for _, modules in model.layer_groups():
        randomize_(modules, generator)
        done += modules
        refresh_batch_norm(model, done, waves)
    assert not any(m.training for m in model.modules())
    maps = explain(model, waves, "saliency", CFG, targets=np.array([1, 2, 3])).maps
    assert np.isfinite(maps).all() and (np.abs(maps).max(axis=(1, 2)) > 0).all()


def test_randomize_centres_weights_and_biases_but_not_scales():
    norm = torch.nn.BatchNorm2d(4096)
    with torch.no_grad():
        norm.weight.normal_(1.0, 0.2)
        norm.bias.normal_(-1.0, 0.3)
        randomize_([norm], torch.Generator().manual_seed(0))
    assert abs(norm.weight.mean() - 1.0) < 0.05 and abs(norm.weight.std() - 0.2) < 0.05
    assert abs(norm.bias.mean()) < 0.05 and abs(norm.bias.std() - 0.3) < 0.05
