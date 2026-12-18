import numpy as np
import torch
from torch import nn

from audiosanity.data import center_window
from audiosanity.models import PANNsClassifier

SR = 16_000


def _waves(clips):
    return np.stack([center_window(c.wave, SR) for c in clips])


def test_relus_are_separate_modules():
    """Guided Backprop hooks ``nn.ReLU`` modules: a functional or shared ReLU would be missed."""
    model = PANNsClassifier.tiny()
    calls = []
    relus = [m for m in model.modules() if isinstance(m, nn.ReLU)]
    for relu in relus:
        relu.register_forward_hook(lambda m, i, o: calls.append(id(m)))
    model(torch.zeros(1, 64, 64))
    assert len(relus) == 2 * 6 + 1
    assert sorted(calls) == sorted(id(m) for m in relus)  # each used exactly once


def test_frames_follow_the_grid_contract(clips):
    """Shifting the audio by k hops shifts the model input by exactly k frames (no padding)."""
    model = PANNsClassifier.tiny()
    k = 7
    a = model.features(np.stack([c.wave[:SR] for c in clips]))
    b = model.features(np.stack([c.wave[k * 160 : k * 160 + SR] for c in clips]))
    assert a.shape[1] == model.n_frames(SR)
    torch.testing.assert_close(a[:, k:], b[:, :-k], atol=1e-3, rtol=1e-3)


def test_mel_band_follows_frequency():
    model = PANNsClassifier.tiny()
    t = np.arange(SR) / SR
    tones = np.stack([np.sin(2 * np.pi * f * t) for f in (200.0, 1000.0, 5000.0)])
    peaks = model.reference(tones).mean(axis=1).argmax(axis=1)
    assert peaks[0] < peaks[1] < peaks[2]


def test_head_swap_and_save_roundtrip(clips, tmp_path):
    model = PANNsClassifier.tiny().requires_grad_(False)
    labels = ["dog", "rain", "siren"]
    head = model.new_head(labels)
    model.set_head(head, labels)
    inputs = model.features(_waves(clips))
    torch.testing.assert_close(model(inputs), head(model.embed(inputs)))

    model.save_pretrained(tmp_path / "ckpt")
    reloaded = PANNsClassifier.from_pretrained(str(tmp_path / "ckpt"))
    assert reloaded.labels == labels and not reloaded.multi_label
    np.testing.assert_allclose(reloaded.predict_proba(_waves(clips)), model.predict_proba(_waves(clips)))
