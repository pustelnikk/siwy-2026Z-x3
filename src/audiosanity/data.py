"""Datasets: download, clip selection and windowing.

Raw data is treated as immutable: it is only ever read from ``data/raw``.
"""

from __future__ import annotations

import logging
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

log = logging.getLogger(__name__)

ESC50_URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"


@dataclass
class Clip:
    """A full-length mono recording at the model sample rate."""

    name: str
    label: str
    wave: np.ndarray  # float32, shape (n_samples,)
    target: int = -1  # class index in the dataset (ESC-50: column `target`; SONICS: 0 real, 1 fake)
    fold: int = 0  # ESC-50 cross-validation fold (1-5)
    source: str = ""  # SONICS: generator of a fake song (e.g. chirp-v3.5) or "youtube" for real songs


def resample(wave: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return wave.astype(np.float32)
    g = gcd(sr_in, sr_out)
    return resample_poly(wave, sr_out // g, sr_in // g).astype(np.float32)


def _decode_av(path: Path) -> tuple[np.ndarray, int]:
    """Decode formats libsndfile cannot read (e.g. m4a from YouTube) with PyAV; returns mono + rate.

    Channels are averaged here like for every other file: PyAV's own stereo->mono downmix adds gain.
    """
    import av

    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="fltp")  # planar float, original layout and rate
        frames = [out.to_ndarray() for frame in container.decode(stream) for out in resampler.resample(frame)]
        frames += [out.to_ndarray() for out in resampler.resample(None)]
        return np.concatenate(frames, axis=1).mean(axis=0).astype(np.float32), stream.rate


def load_audio(path: str | Path, sample_rate: int, max_seconds: float | None = None) -> np.ndarray:
    """Mono waveform at ``sample_rate``; recordings longer than ``max_seconds`` keep only their centre.

    The whole file is decoded before cutting: seeking inside mp3 files produces decoder glitches.
    """
    path = Path(path)
    try:
        stereo, sr = sf.read(path, dtype="float32", always_2d=True)
        wave = stereo.mean(axis=1)
    except sf.LibsndfileError:
        wave, sr = _decode_av(path)
    if max_seconds is not None and len(wave) > int(max_seconds * sr):
        wave = center_window(wave, int(max_seconds * sr))
    return resample(wave, sr, sample_rate)


def download_esc50(raw_dir: str | Path = "data/raw") -> Path:
    """Download and unpack ESC-50 into ``raw_dir/ESC-50-master`` (skipped if already present)."""
    raw_dir = Path(raw_dir)
    target = raw_dir / "ESC-50-master"
    if (target / "meta" / "esc50.csv").exists():
        log.info("ESC-50 already present in %s", target)
        return target
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / "esc50.zip"
    log.info("Downloading %s (~600 MB)", ESC50_URL)
    with urllib.request.urlopen(ESC50_URL) as response, open(archive, "wb") as f:
        shutil.copyfileobj(response, f)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(raw_dir)
    archive.unlink()
    return target


def center_window(wave: np.ndarray, n_samples: int, offset: int = 0) -> np.ndarray:
    """Cut ``n_samples`` from the centre of ``wave``, moved right by ``offset`` samples."""
    start = (len(wave) - n_samples) // 2 + offset
    if start < 0 or start + n_samples > len(wave):
        raise ValueError(f"window (offset {offset}) does not fit in a clip of {len(wave)} samples")
    return wave[start : start + n_samples]


def load_esc50_meta(root: str | Path) -> pd.DataFrame:
    meta_path = Path(root) / "meta" / "esc50.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} not found - run `just data` (audiosanity download) first")
    return pd.read_csv(meta_path)


def esc50_labels(root: str | Path) -> list[str]:
    """Class names ordered by the ESC-50 ``target`` index."""
    meta = load_esc50_meta(root)
    return meta.drop_duplicates("target").sort_values("target")["category"].tolist()


def _esc50_clip(root: Path, row, sample_rate: int) -> Clip:
    wave = load_audio(root / "audio" / row.filename, sample_rate)
    return Clip(name=row.filename, label=row.category, wave=wave, target=int(row.target), fold=int(row.fold))


def load_esc50_folds(root: str | Path, folds: list[int], sample_rate: int) -> list[Clip]:
    """Every clip of the given folds, in the order of the metadata file."""
    root = Path(root)
    meta = load_esc50_meta(root)
    meta = meta[meta["fold"].isin(list(folds))]
    return [_esc50_clip(root, row, sample_rate) for row in meta.itertuples()]


def load_esc50_clips(
    root: str | Path,
    n_clips: int,
    sample_rate: int,
    window_samples: int,
    min_rms: float = 1e-3,
    seed: int = 0,
    folds: list[int] | None = None,
) -> list[Clip]:
    """Pick ``n_clips`` random ESC-50 clips (optionally only from ``folds``) with a non-silent centre."""
    root = Path(root)
    meta = load_esc50_meta(root)
    if folds:
        meta = meta[meta["fold"].isin(list(folds))]
    meta = meta.sample(frac=1.0, random_state=seed)
    clips: list[Clip] = []
    for row in meta.itertuples():
        clip = _esc50_clip(root, row, sample_rate)
        window = center_window(clip.wave, window_samples)
        if np.sqrt(np.mean(window**2)) < min_rms:
            continue
        clips.append(clip)
        if len(clips) == n_clips:
            break
    log.info("Selected %d ESC-50 clips (folds: %s)", len(clips), list(folds) if folds else "all")
    return clips


def load_clips(cfg, sample_rate: int, window_samples: int, seed: int) -> list[Clip]:
    if cfg.dataset == "esc50":
        folds = list(cfg.folds) if cfg.folds else None
        return load_esc50_clips(
            cfg.root, cfg.n_clips, sample_rate, window_samples, cfg.min_rms, seed, folds=folds
        )
    if cfg.dataset == "sonics":
        from audiosanity.sonics import load_sonics_clips

        return load_sonics_clips(
            cfg.root, cfg.split, cfg.n_clips, sample_rate, window_samples, cfg.max_seconds, cfg.min_rms, seed
        )
    raise ValueError(f"unknown dataset {cfg.dataset!r}")
