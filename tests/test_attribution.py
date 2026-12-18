import numpy as np
import pytest
import torch
from captum.attr import Occlusion

from audiosanity.attribution import _occlusion, explain, is_available, make_baseline
from audiosanity.config import AttributionConfig
from audiosanity.data import center_window
from audiosanity.models import ASTClassifier, PANNsClassifier, Wav2Vec2Classifier

SR = 16_000


@pytest.fixture
def waves(clips):
    return np.stack([center_window(c.wave, SR) for c in clips])


class BurstDetector(PANNsClassifier):
    """Logit 0 = mean level inside one known time-frequency box, so the right explanation is known."""

    box = (slice(None), slice(40, 60), slice(16, 24))

    def forward(self, inputs):
        score = inputs[self.box].mean(dim=(1, 2))
        return torch.stack([score, torch.zeros_like(score)], dim=1)


def test_guided_backprop_differs_from_saliency_on_relu_network(waves):
    model = PANNsClassifier.tiny().requires_grad_(False)
    cfg = AttributionConfig()
    targets = np.array([0, 1, 2])
    plain = explain(model, waves, "saliency", cfg, targets=targets).maps
    guided = explain(model, waves, "guided_backprop", cfg, targets=targets).maps
    assert not np.allclose(plain, guided, atol=1e-3 * np.abs(plain).max())
    # The hooks are gone afterwards: saliency is unchanged.
    np.testing.assert_allclose(explain(model, waves, "saliency", cfg, targets=targets).maps, plain)


@pytest.mark.parametrize("cls", [ASTClassifier, Wav2Vec2Classifier])
def test_guided_backprop_is_unavailable_without_relu(cls, waves):
    model = cls.tiny().requires_grad_(False)
    assert not is_available("guided_backprop", model)
    with pytest.raises(ValueError, match="ReLU"):
        explain(model, waves, "guided_backprop", AttributionConfig())


def test_occlusion_finds_the_evidence(waves):
    tiny = PANNsClassifier.tiny()
    model = BurstDetector(tiny.model, tiny.labels, multi_label=False).requires_grad_(False)
    maps = explain(model, waves, "occlusion", AttributionConfig(), targets=np.zeros(3, dtype=int)).maps
    inside = maps[model.box]
    assert (inside > 0).all()  # removing the evidence lowers the score
    outside = maps.copy()
    outside[:, 30:70, 16:24] = 0  # windows of 20 frames reach at most 10 frames beyond the box here
    assert np.abs(outside).max() < 1e-3 * inside.min()


def test_occlusion_matches_captum(tiny_model, waves):
    cfg = AttributionConfig(occlusion_stride=0.2, occlusion_baseline="zero")
    inputs = tiny_model.features(waves)
    baselines = make_baseline(tiny_model, waves, inputs, "zero")
    targets = torch.tensor([0, 1, 2])
    ours = _occlusion(tiny_model, inputs, targets, cfg, baselines)
    frames = 20 if inputs.ndim == 3 else 3200
    window = (frames, inputs.shape[2] // 8) if inputs.ndim == 3 else (frames,)
    theirs = Occlusion(tiny_model).attribute(inputs, window, strides=window, baselines=0, target=targets)
    torch.testing.assert_close(ours, theirs.float(), atol=1e-5, rtol=1e-3)
