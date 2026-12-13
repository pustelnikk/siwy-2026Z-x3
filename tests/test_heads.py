import json

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch

from audiosanity import heads
from audiosanity.config import TrainHeadConfig, load_config
from audiosanity.data import center_window, esc50_labels, load_esc50_clips, load_esc50_folds
from audiosanity.heads import crop_offsets
from audiosanity.models import ASTClassifier

SR = 16_000
CLASSES = ["dog", "rain", "siren"]
TONES = [300.0, 1200.0, 4000.0]  # Hz, one per class, so the classes are easy to separate


@pytest.fixture
def fake_esc50(tmp_path):
    """Tiny ESC-50 lookalike: 5 folds x 3 classes x 2 clips of 1.5 s, same metadata layout."""
    root = tmp_path / "ESC-50-master"
    (root / "audio").mkdir(parents=True)
    (root / "meta").mkdir()
    rng = np.random.default_rng(0)
    t = np.arange(int(1.5 * SR)) / SR
    rows = []
    for fold in range(1, 6):
        for target, (name, tone) in enumerate(zip(CLASSES, TONES, strict=True)):
            for take in "AB":
                filename = f"{fold}-{target}{take}-{target}.wav"
                wave = 0.3 * np.sin(2 * np.pi * tone * t) + 0.02 * rng.standard_normal(len(t))
                sf.write(root / "audio" / filename, wave.astype(np.float32), SR)
                rows.append(dict(filename=filename, fold=fold, target=target, category=name))
    pd.DataFrame(rows).to_csv(root / "meta" / "esc50.csv", index=False)
    return root


def test_fold_selection(fake_esc50):
    assert esc50_labels(fake_esc50) == CLASSES
    clips = load_esc50_folds(fake_esc50, [5], SR)
    assert len(clips) == 6 and {c.fold for c in clips} == {5}
    assert all(c.label == CLASSES[c.target] for c in clips)
    picked = load_esc50_clips(fake_esc50, 100, SR, SR, folds=[2, 3])
    assert len(picked) == 12 and {c.fold for c in picked} == {2, 3}


def test_crop_offsets_lie_on_frame_grid_and_fit():
    offsets = crop_offsets(80_000, 64_000, 5, 160)
    assert offsets[0] == -8_000 and offsets[-1] == 8_000 and len(offsets) == 5
    assert all(o % 160 == 0 for o in offsets)
    assert crop_offsets(80_000, 64_000, 1, 160) == [0]
    wave = np.zeros(80_000)
    for o in offsets:
        assert len(center_window(wave, 64_000, o)) == 64_000


def test_set_head_routes_forward_through_new_head():
    model = ASTClassifier.tiny().requires_grad_(False)
    head = model.new_head(CLASSES)
    model.set_head(head, CLASSES)
    waves = np.random.default_rng(0).standard_normal((2, SR)).astype(np.float32) * 0.1
    inputs = model.features(waves)
    torch.testing.assert_close(model(inputs), head(model.embed(inputs)))
    assert model.labels == CLASSES and not model.multi_label


def test_train_head_end_to_end(fake_esc50, tmp_path, monkeypatch):
    monkeypatch.setattr(heads, "load_model", lambda *a, **k: ASTClassifier.tiny().requires_grad_(False))
    out_dir = tmp_path / "ckpt"
    cfg = load_config(
        None,
        [
            f"data.root={fake_esc50.as_posix()}",
            f"output_dir={out_dir.as_posix()}",
            "device=cpu",
            "data.clip_seconds=1.0",
            "data.train_crops=3",
            "optim.epochs=60",
            "optim.batch_size=16",
            "optim.lr=0.01",
        ],
        schema=TrainHeadConfig,
    )
    heads.train_head(cfg)

    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["n_classes"] == 3
    assert metrics["n_windows"] == {"train": 18 * 3, "val": 6, "test": 6}
    assert metrics["accuracy"]["train"] > 0.8  # tones are trivially separable
    assert len(pd.read_csv(out_dir / "predictions_test.csv")) == 6

    # The saved directory is a regular checkpoint: it reloads with the new 3-class head.
    reloaded = ASTClassifier.from_pretrained(str(out_dir)).requires_grad_(False)
    assert reloaded.labels == CLASSES and not reloaded.multi_label
    waves = np.stack([center_window(c.wave, SR) for c in load_esc50_folds(fake_esc50, [5], SR)])
    predicted = reloaded.predict_proba(waves).argmax(1)
    saved = pd.read_csv(out_dir / "predictions_test.csv")
    assert [CLASSES[i] for i in predicted] == saved["predicted"].tolist()
