import numpy as np
import pandas as pd
import pytest

from audiosanity import pipeline
from audiosanity.checks.shift import overlap
from audiosanity.config import load_config
from audiosanity.models import ASTClassifier, Wav2Vec2Classifier
from tests.conftest import make_clips


def test_overlap_alignment():
    maps = np.arange(10)[None, :, None].astype(float)
    ref, moved = overlap(maps, maps + 3, 3)  # shifted window starts 3 frames later
    np.testing.assert_array_equal(ref, moved)
    ref, moved = overlap(maps, maps - 2, -2)
    np.testing.assert_array_equal(ref, moved)


@pytest.mark.parametrize("arch", ["ast", "wav2vec2"])
def test_end_to_end(tmp_path, monkeypatch, arch):
    tiny = {"ast": ASTClassifier.tiny, "wav2vec2": Wav2Vec2Classifier.tiny}[arch]
    monkeypatch.setattr(pipeline, "load_model", lambda *a, **k: tiny().requires_grad_(False))
    monkeypatch.setattr(pipeline, "load_clips", lambda *a, **k: make_clips(3))
    cfg = load_config(
        "configs/smoke.yaml",
        [
            f"output_dir={tmp_path.as_posix()}",
            f"model.arch={arch}",
            "device=cpu",
            "data.clip_seconds=1.0",
            "n_bootstrap=50",
            "checks.randomization.modes=[cascading,independent]",
            "attribution.ig_baseline=silence",
        ],
    )
    run_dir = pipeline.run_experiment(cfg)

    summary = pd.read_csv(run_dir / "summary.csv")
    checks = set(cfg.checks.run) | {"randomization_independent"}
    assert set(summary["check"].dropna()) == checks
    shift_rows = summary["condition"].astype(str).str.startswith("input_shift")
    assert shift_rows.any() == (arch == "ast")  # exact input shift only where the model supports it
    for check in checks:
        assert (run_dir / "figures" / f"{check}.png").exists()
        assert (run_dir / "figures" / f"{check}_all.png").exists()
        conditions = summary.loc[summary["check"] == check, "condition"]
        assert conditions.str.startswith("control").any(), f"{check} has no random control"
    results = pd.read_csv(run_dir / "results.csv")
    assert "pred_change" in results.columns
    shifted = results[(results["check"] == "shift") & (results["condition"] != "control")]
    assert shifted["model_similarity"].between(-1, 1).all()
    verdicts = pd.read_csv(run_dir / "verdicts.csv")
    assert set(verdicts["check"]) == checks
    assert set(verdicts["verdict"]) <= {"pass", "fail", "effect", "no_effect", "inconclusive", "skip"}
    assert (run_dir / "verdicts.md").exists()
    assert (run_dir / "maps.npz").exists()
    assert (run_dir / "config.yaml").exists()
