import numpy as np
import pytest
import torch
from torch import nn

from audiosanity.data import center_window
from audiosanity.lrp import lrp, lrp_rules
from audiosanity.models import PANNsClassifier

SR = 16_000
TARGETS = torch.tensor([0, 1, 2])


@pytest.fixture
def inputs(tiny_model, clips):
    return tiny_model.features(np.stack([center_window(c.wave, SR) for c in clips]))


def test_rules_keep_outputs_and_are_removed(tiny_model, inputs):
    def n_hooks():
        return sum(len(m._forward_hooks) for m in tiny_model.modules())

    plain = tiny_model(inputs)
    before = n_hooks()  # transformers registers some of its own
    with lrp_rules(tiny_model):
        torch.testing.assert_close(tiny_model(inputs), plain, atol=1e-5, rtol=1e-4)
        assert n_hooks() > before
    assert n_hooks() == before
    assert torch.equal(tiny_model(inputs), plain)


def test_relevance_is_conserved_without_biases(tiny_model, inputs):
    """With every constant that could absorb relevance set to zero, the map sums to the explained logit."""
    with torch.no_grad():
        for name, p in tiny_model.named_parameters():
            if name.endswith("bias") or "token" in name or "position_embeddings" in name:
                p.zero_()
    tiny_model.double()
    relevance = lrp(tiny_model, inputs.double(), TARGETS)
    logits = tiny_model(inputs.double()).gather(1, TARGETS[:, None])[:, 0]
    torch.testing.assert_close(relevance.flatten(1).sum(1), logits, atol=1e-5, rtol=1e-3)


def test_z_plus_matches_the_formula():
    """R_i = sum_k x_i w+_ik / (sum_j x_j w+_jk) R_k, written out for one convolution + batch norm."""

    class Net(nn.Sequential):
        def forward(self, x):
            return super().forward(x).sum(dim=(2, 3))

    net = Net(nn.Conv2d(2, 3, 1, bias=False), nn.BatchNorm2d(3), nn.ReLU()).eval().requires_grad_(False)
    net[1].running_var.copy_(torch.tensor([0.5, 1.0, 2.0]))
    x = torch.rand(1, 2, 4, 4)
    got = lrp(net, x, torch.tensor([1]))

    w = (net[0].weight[1, :, 0, 0] / torch.sqrt(torch.tensor(1.0) + net[1].eps)).clamp(min=0)
    contributions = x[0] * w[:, None, None]
    out = net[2](net[1](net[0](x)))[0, 1]
    expected = contributions / (contributions.sum(0) + 1e-9) * out
    torch.testing.assert_close(got[0], expected)


def test_lrp_differs_from_gradient_times_input_on_cnn(clips):
    model = PANNsClassifier.tiny().requires_grad_(False)
    x = model.features(np.stack([center_window(c.wave, SR) for c in clips])).requires_grad_(True)
    (grad,) = torch.autograd.grad(model(x).gather(1, TARGETS[:, None]).sum(), x)
    gxi = (x * grad).detach()
    assert not torch.allclose(lrp(model, x, TARGETS), gxi, atol=1e-2 * gxi.abs().max().item())
