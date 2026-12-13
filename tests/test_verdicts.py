import numpy as np
import pandas as pd
import pytest

from audiosanity.verdicts import decide, to_markdown, verdict_table, verdicts


@pytest.mark.parametrize(
    ("direction", "lo", "hi", "expected"),
    [
        ("not_above", -0.3, 0.02, "pass"),
        ("not_above", 0.1, 0.3, "fail"),
        ("not_above", -0.1, 0.2, "inconclusive"),
        ("not_below", -0.02, 0.1, "pass"),
        ("not_below", -0.4, -0.1, "fail"),
        ("equivalent", -0.03, 0.04, "pass"),
        ("equivalent", 0.2, 0.4, "fail"),
        ("equivalent", -0.01, 0.2, "inconclusive"),
        ("above", 0.1, 0.3, "pass"),
        ("above", -0.1, 0.03, "fail"),
        ("above", 0.0, 0.2, "inconclusive"),
        ("above", np.nan, np.nan, "skip"),
    ],
)
def test_decide(direction, lo, hi, expected):
    assert decide(lo, hi, direction, margin=0.05) == expected


def _rows(check, method, condition, values, **extra):
    """Clip-level rows; array-valued extras are per clip, scalars are repeated."""
    return [
        dict(
            model="m",
            check=check,
            method=method,
            condition=condition,
            clip=i,
            normalization="abs",
            measure="spearman",
            value=v,
            **{k: (x[i] if np.ndim(x) else x) for k, x in extra.items()},
        )
        for i, v in enumerate(values)
    ]


def test_verdicts_on_synthetic_results():
    rng = np.random.default_rng(0)
    n = 40
    noise = lambda: 0.02 * rng.standard_normal(n)  # noqa: E731
    rows = []
    # Saliency forgets the model (falls to control level); IG keeps its map after randomisation.
    for method, final in (("saliency", 0.1), ("ig", 0.8)):
        rows += _rows("randomization", method, "control", 0.1 + noise(), step=0)
        rows += _rows("randomization", method, "01_head", 0.9 + noise(), step=1)
        rows += _rows("randomization", method, "02_all", final + noise(), step=2)
    # Shift: saliency's map moves like the decision, IG's map changes much more.
    for method, value in (("saliency", 0.9), ("ig", 0.4)):
        rows += _rows("shift", method, "shift_+3", value + noise(), shift=3, model_similarity=0.92 + noise())
        rows += _rows("shift", method, "control", 0.1 + noise(), shift=3)
    rows += _rows("loudness", "saliency", "log_magnitude", 0.3 + noise())
    rows += _rows("loudness", "saliency", "control_log_magnitude", 0.0 + noise())
    rows += _rows("agreement", "saliency|ig", "same_clip", 0.5 + noise())
    rows += _rows("agreement", "saliency|ig", "control", 0.1 + noise())
    table = verdicts(pd.DataFrame(rows), n_boot=200)

    def verdict(check, method, condition):
        sel = (table["check"] == check) & (table["method"] == method) & (table["condition"] == condition)
        return table.loc[sel, "verdict"].item()

    assert verdict("randomization", "saliency", "01_head") == "fail"
    assert verdict("randomization", "saliency", "02_all") == "pass"
    assert verdict("randomization", "ig", "02_all") == "fail"
    assert verdict("shift", "saliency", "shift_+3") == "pass"
    assert verdict("shift", "ig", "shift_+3") == "fail"
    assert verdict("agreement", "saliency|ig", "same_clip") == "pass"
    assert verdict("loudness", "saliency", "log_magnitude") == "effect"  # diagnostic, not a fail

    matrix = verdict_table(table)
    # Randomization is judged on the fully randomised model (last step), not on every step.
    assert matrix.loc[("m", "randomization"), "saliency"] == "pass"
    assert matrix.loc[("m", "randomization"), "ig"] == "fail"
    assert matrix.loc[("m", "loudness"), "saliency"] == "effect"
    md = to_markdown(matrix, "t")
    assert "| randomization | pass | fail |" in md and r"| saliency\|ig | pass |" in md
