"""Pass / fail verdicts from clip-level results (paired bootstrap against a reference).

For every (check, method, condition, normalisation, measure) the clip-level difference

    d_i = value_i - reference_i

is bootstrapped over clips (95% interval of the mean). The reference depends on what the check expects:

    reference "control": the same comparison between two *different* clips (chance level)
    reference "model":   the similarity of the model's own class scores before and after the change
                         (Spearman over classes, column ``model_similarity``): an explanation should not
                         change more than the decision it explains (X3 card: "the violation is compared
                         with the model's own prediction change")

and the expected direction (``margin`` m > 0 sets what difference is too small to matter):

    rule        expectation                                   pass            fail
    not_above   value no higher than the reference            hi <= m         lo > m
    not_below   value no lower than the reference             lo >= -m        hi < -m
    equivalent  value equal to the reference                  -m<=lo, hi<=m   lo > m or hi < -m
    above       value higher than the reference               lo > m          hi <= m

where [lo, hi] is the interval of mean(d). Anything else is "inconclusive"; a missing reference gives
"skip". A pass therefore needs evidence too, not only the absence of a significant difference.

    check            reference  rule        meaning of fail
    randomization*   control    not_above   map still resembles the trained model's map
    shift            model      not_below   map moves more than the model's decision
    invariance       model      not_below   map changes more than the model's decision
                                            (model reference only for spearman/pearson, else "skip")
    loudness         control    equivalent  diagnostic: "effect" = map tracks (or anti-tracks) energy
    agreement        control    above       two methods agree no more than chance
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from audiosanity.measures import bootstrap_ci

KEYS = ["model", "check", "method", "normalization", "measure"]
CONTROL = "control"


@dataclass(frozen=True)
class Rule:
    reference: str  # control | model
    direction: str  # not_above | not_below | equivalent | above
    # How conditions are summarised in the verdict table: "last" (randomization: fully randomized
    # model) or "all" (any failing condition fails the check).
    summary: str = "all"
    # Diagnostic checks describe the explanation instead of judging it: "fail" is reported as "effect"
    # and "pass" as "no_effect" (loudness: tracking the input energy is not necessarily wrong).
    diagnostic: bool = False


DIAGNOSTIC_LABELS = {"pass": "no_effect", "fail": "effect"}

RULES: dict[str, Rule] = {
    "randomization": Rule("control", "not_above", summary="last"),
    "randomization_independent": Rule("control", "not_above"),
    "shift": Rule("model", "not_below"),
    "invariance": Rule("model", "not_below"),
    "loudness": Rule("control", "equivalent", diagnostic=True),
    "agreement": Rule("control", "above"),
}


def decide(lo: float, hi: float, direction: str, margin: float) -> str:
    if np.isnan(lo) or np.isnan(hi):
        return "skip"
    m = margin
    if direction == "not_above":
        return "pass" if hi <= m else "fail" if lo > m else "inconclusive"
    if direction == "not_below":
        return "pass" if lo >= -m else "fail" if hi < -m else "inconclusive"
    if direction == "equivalent":
        if lo > m or hi < -m:
            return "fail"
        return "pass" if -m <= lo and hi <= m else "inconclusive"
    if direction == "above":
        return "pass" if lo > m else "fail" if hi <= m else "inconclusive"
    raise ValueError(f"unknown direction {direction!r}")


# The model reference is a correlation of class scores, comparable only with correlation measures.
MODEL_COMPARABLE = {"spearman", "pearson"}


def _label(verdict: str, rule: Rule) -> str:
    return DIAGNOSTIC_LABELS.get(verdict, verdict) if rule.diagnostic else verdict


def _reference(group: pd.DataFrame, cond_rows: pd.DataFrame, condition: str, rule: Rule) -> np.ndarray:
    """Clip-aligned reference values for the rows of one condition."""
    if rule.reference == "model":
        measure = cond_rows["measure"].iloc[0]
        if "model_similarity" not in cond_rows or measure not in MODEL_COMPARABLE:
            return np.full(len(cond_rows), np.nan)
        return cond_rows["model_similarity"].to_numpy(dtype=float)
    specific = f"{CONTROL}_{condition}"
    name = specific if (group["condition"] == specific).any() else CONTROL
    control = group[group["condition"] == name]
    if "shift" in cond_rows and cond_rows["shift"].notna().any():  # shift check: control per shift
        control = control[control["shift"] == cond_rows["shift"].iloc[0]]
    aligned = cond_rows[["clip"]].merge(control[["clip", "value"]], on="clip", how="left")
    return aligned["value"].to_numpy(dtype=float)


def verdicts(results: pd.DataFrame, margin: float = 0.05, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """One row per (model, check, method, condition, normalisation, measure) with the verdict."""
    rows = []
    for key, group in results.groupby(KEYS, sort=False):
        check = key[1]
        rule = RULES.get(check)
        if rule is None:
            continue
        is_control = group["condition"].str.startswith(CONTROL)
        for condition, cond_rows in group[~is_control].groupby("condition", sort=False):
            value = cond_rows["value"].to_numpy(dtype=float)
            reference = _reference(group, cond_rows, condition, rule)
            diff = value - reference
            mean, lo, hi = bootstrap_ci(diff, n_boot=n_boot, seed=seed)
            rows.append(
                dict(
                    zip(KEYS, key, strict=True),
                    condition=condition,
                    reference=rule.reference,
                    rule=rule.direction,
                    value=np.nanmean(value) if np.isfinite(value).any() else np.nan,
                    reference_value=np.nanmean(reference) if np.isfinite(reference).any() else np.nan,
                    diff=mean,
                    diff_ci_low=lo,
                    diff_ci_high=hi,
                    n=int(np.isfinite(diff).sum()),
                    verdict=_label(decide(lo, hi, rule.direction, margin), rule),
                )
            )
    return pd.DataFrame(rows)


def _summarise(group: pd.DataFrame, rule: Rule) -> str:
    if rule.summary == "last":
        group = group.iloc[[-1]]
    bad, good = ("effect", "no_effect") if rule.diagnostic else ("fail", "pass")
    counts = group["verdict"].value_counts()
    total = len(group)
    if counts.get("skip", 0) == total:
        return "skip"
    if counts.get(bad, 0):
        return f"{bad} ({counts[bad]}/{total})" if total > 1 else bad
    if counts.get(good, 0) == total:
        return f"{good} ({total}/{total})" if total > 1 else good
    return f"inconclusive ({counts.get(good, 0)}/{total} {good})" if total > 1 else "inconclusive"


def verdict_table(table: pd.DataFrame, normalization: str = "abs", measure: str = "spearman") -> pd.DataFrame:
    """Check x method matrix for one normalisation/measure (agreement pairs are kept as rows of their own)."""
    data = table[(table["normalization"] == normalization) & (table["measure"] == measure)]
    out = {}
    for (model, check, method), group in data.groupby(["model", "check", "method"], sort=False):
        out.setdefault((model, check), {})[method] = _summarise(group, RULES[check])
    frame = pd.DataFrame.from_dict(out, orient="index")
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=["model", "check"])
    return frame


def to_markdown(frame: pd.DataFrame, title: str) -> str:
    """Plain pipe tables (no extra dependency): one per model, agreement pairs in a separate table."""
    lines = [f"# {title}", ""]
    for model, block in frame.groupby(level="model", sort=False):
        block = block.droplevel("model")
        single = block.drop(index="agreement", errors="ignore").dropna(axis=1, how="all")
        pairs = block.loc[["agreement"]].dropna(axis=1, how="all") if "agreement" in block.index else None
        lines += [f"## {model}", ""]
        if not single.empty:
            lines += _pipe(single, "check")
        if pairs is not None and not pairs.empty:
            lines += ["", "Agreement (method pairs):", ""]
            lines += _pipe(pairs.T.rename(columns={"agreement": "verdict"}), "pair")
        lines.append("")
    return "\n".join(lines)


def _pipe(frame: pd.DataFrame, index_name: str) -> list[str]:
    header = [index_name, *map(str, frame.columns)]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for idx, row in frame.iterrows():
        cells = ["" if pd.isna(v) else str(v) for v in row]
        lines.append("| " + " | ".join([str(idx).replace("|", "\\|"), *cells]) + " |")
    return lines


def write_verdicts(results: pd.DataFrame, run_dir, cfg) -> pd.DataFrame:
    """Write ``verdicts.csv`` (every combination) and ``verdicts.md`` (primary normalisation/measure)."""
    from pathlib import Path

    run_dir = Path(run_dir)
    table = verdicts(results, cfg.verdict.margin, cfg.n_bootstrap, cfg.seed)
    table.to_csv(run_dir / "verdicts.csv", index=False)
    norm, measure = cfg.verdict.normalization, cfg.verdict.measure
    title = f"Verdicts ({norm} / {measure}, margin {cfg.verdict.margin:g})"
    (run_dir / "verdicts.md").write_text(
        to_markdown(verdict_table(table, norm, measure), title), encoding="utf-8"
    )
    return table
