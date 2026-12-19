"""SONICS (Rahman et al., ICLR 2025): real vs AI-generated (Suno, Udio) songs.

The Hugging Face dataset ``awsaf49/sonics`` (CC BY-NC 4.0) holds split CSVs and the fake songs in ten
zip archives (32 GB). Real songs are not distributed: the CSVs only give their YouTube ids, and the
authors ask users to download them. The full dataset is far larger than an explanation study needs,
so ``download_sonics`` fetches a balanced random sample of one split:

    fake songs  single mp3 files read straight out of the remote zip archives (no 32 GB download)
    real songs  audio track of the YouTube video via yt-dlp (unavailable videos are skipped)

Layout under ``root`` (default ``data/raw/sonics``)::

    train.csv valid.csv test.csv   official splits (test also contains generators unseen in training)
    fake_songs/<filename>.mp3
    real_songs/<filename>.<ext>    m4a/webm as served by YouTube, decoded with PyAV
    zip_index.json                 which zip archive holds which fake song (built once)
    unavailable.txt                YouTube ids of removed/private videos, not retried

Loading uses whatever songs of the split are present locally, so the sample can grow with further
``download`` calls.
"""

from __future__ import annotations

import json
import logging
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from audiosanity.data import Clip, center_window, load_audio

log = logging.getLogger(__name__)

REPO_ID = "awsaf49/sonics"
SPLITS = ("train", "valid", "test")
CLASSES = ["real", "fake"]  # index = SONICS column `target`
N_ZIP_PARTS = 10
_COLUMNS = ["filename", "filepath", "target", "algorithm", "youtube_id", "duration"]


def read_split(root: str | Path, split: str) -> pd.DataFrame:
    """Metadata of one split (lyrics columns dropped), with a ``label`` of real/fake."""
    if split not in SPLITS:
        raise ValueError(f"unknown SONICS split {split!r}; available: {SPLITS}")
    path = Path(root) / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `audiosanity download sonics` first")
    meta = pd.read_csv(path, usecols=lambda c: c in _COLUMNS)
    meta["label"] = [CLASSES[t] for t in meta["target"]]
    return meta


def local_path(root: Path, row) -> Path | None:
    """Downloaded audio of a song, or None."""
    if row.target == 1:
        path = root / "fake_songs" / f"{row.filename}.mp3"
        return path if path.exists() else None
    return next((root / "real_songs").glob(f"{row.filename}.*"), None)


def _fetch_metadata(root: Path) -> None:
    from huggingface_hub import hf_hub_download

    for name in (f"{s}.csv" for s in SPLITS):
        if not (root / name).exists():
            log.info("Downloading %s", name)
            hf_hub_download(REPO_ID, name, repo_type="dataset", local_dir=root)


def _zip_index(root: Path) -> dict[str, int]:
    """Map fake song filename -> zip part number (reads only the archives' central directories)."""
    path = root / "zip_index.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    index = {}
    for part in range(1, N_ZIP_PARTS + 1):
        with fs.open(_zip_url(part), "rb", block_size=1 << 20) as f:
            for name in zipfile.ZipFile(f).namelist():
                if name.endswith(".mp3"):
                    index[Path(name).stem] = part
        log.info("Indexed zip part %d/%d", part, N_ZIP_PARTS)
    path.write_text(json.dumps(index), encoding="utf-8")
    return index


def _zip_url(part: int) -> str:
    return f"datasets/{REPO_ID}/fake_songs/part_{part:02d}.zip"


def _fetch_fakes(root: Path, rows: pd.DataFrame, index: dict[str, int], n: int) -> int:
    """Extract up to ``n`` of ``rows`` (in order) from the remote archives; returns how many are present."""
    from huggingface_hub import HfFileSystem

    out_dir = root / "fake_songs"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = rows[rows["filename"].isin(index)].head(n)
    fs = HfFileSystem()
    for part, group in rows.groupby(rows["filename"].map(index)):
        missing = [f for f in group["filename"] if not (out_dir / f"{f}.mp3").exists()]
        if not missing:
            continue
        with fs.open(_zip_url(int(part)), "rb", block_size=1 << 20) as f:
            archive = zipfile.ZipFile(f)
            for name in missing:
                (out_dir / f"{name}.mp3").write_bytes(archive.read(f"fake_songs/{name}.mp3"))
        log.info("fake songs: %d extracted from part %d", len(missing), part)
    return len(rows)


def _fetch_reals(root: Path, rows: pd.DataFrame, n: int) -> int:
    """Download real songs from YouTube until ``n`` of ``rows`` are present; returns how many are."""
    import yt_dlp

    out_dir = root / "real_songs"
    out_dir.mkdir(parents=True, exist_ok=True)
    failed_path = root / "unavailable.txt"
    failed = set(failed_path.read_text(encoding="utf-8").split()) if failed_path.exists() else set()
    options = {
        "format": "bestaudio[ext=m4a]/bestaudio",
        "outtmpl": str(out_dir / "%(title)s"),  # replaced per song below
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "logger": _QuietLogger(),
    }
    present = 0
    for row in rows.itertuples():
        if present == n:
            break
        if next(out_dir.glob(f"{row.filename}.*"), None) is not None:
            present += 1
            continue
        if not isinstance(row.youtube_id, str) or row.youtube_id in failed:
            continue
        options["outtmpl"] = str(out_dir / f"{row.filename}.%(ext)s")
        error = _download_youtube(yt_dlp, options, row.youtube_id)
        if error is None:
            present += 1
            if present % 10 == 0:
                log.info("real songs: %d/%d", present, n)
        elif _is_permanent(error):
            failed.add(row.youtube_id)
            with open(failed_path, "a", encoding="utf-8") as f:
                f.write(row.youtube_id + "\n")
        else:
            log.debug("%s skipped for now: %s", row.youtube_id, error)
    return present


# Messages of videos that are gone for good; anything else (notably HTTP 403) is transient.
_PERMANENT = (
    "video unavailable",
    "private video",
    "removed",
    "terminated",
    "copyright",
    "sign in to confirm",
)


def _is_permanent(error: str) -> bool:
    return any(marker in error.lower() for marker in _PERMANENT)


def _download_youtube(yt_dlp, options: dict, youtube_id: str, attempts: int = 3) -> str | None:
    """Download one audio track; returns None on success, else the last error message.

    YouTube intermittently answers HTTP 403 to clients without a JavaScript runtime; a retry usually
    succeeds, so only errors that look permanent stop the attempts early.
    """
    error = ""
    for _ in range(attempts):
        try:
            with yt_dlp.YoutubeDL(options) as ydl:
                ydl.download([f"https://www.youtube.com/watch?v={youtube_id}"])
            return None
        except yt_dlp.utils.DownloadError as exc:
            error = str(exc)
            if _is_permanent(error):
                break
    return error


class _QuietLogger:
    """yt-dlp logger that keeps its frequent warnings (missing JS runtime, DASH m4a) out of the log."""

    def debug(self, msg: str) -> None:
        pass

    def warning(self, msg: str) -> None:
        log.debug(msg)

    def error(self, msg: str) -> None:
        log.debug(msg)


def download_sonics(
    raw_dir: str | Path = "data/raw", split: str = "test", n_per_class: int = 150, seed: int = 0
) -> Path:
    """Fetch the split CSVs and a random sample of ``n_per_class`` real and fake songs of ``split``."""
    root = Path(raw_dir) / "sonics"
    root.mkdir(parents=True, exist_ok=True)
    _fetch_metadata(root)
    meta = read_split(root, split).sample(frac=1.0, random_state=seed)
    n_fake = _fetch_fakes(root, meta[meta["target"] == 1], _zip_index(root), n_per_class)
    n_real = _fetch_reals(root, meta[meta["target"] == 0], n_per_class)
    log.info("SONICS %s: %d real and %d fake songs available in %s", split, n_real, n_fake, root)
    if n_real < n_per_class:
        log.warning("only %d real songs could be downloaded (videos removed or blocked)", n_real)
    return root


def load_sonics_songs(
    root: str | Path, split: str, sample_rate: int, max_seconds: float | None = 10.0
) -> list[Clip]:
    """Every downloaded song of ``split`` (centre ``max_seconds``), in metadata order."""
    root = Path(root)
    clips = []
    for row in read_split(root, split).itertuples():
        path = local_path(root, row)
        if path is None:
            continue
        wave = load_audio(path, sample_rate, max_seconds)
        source = row.algorithm if row.target == 1 else "youtube"
        clips.append(
            Clip(name=row.filename, label=row.label, wave=wave, target=int(row.target), source=source)
        )
    return clips


def load_sonics_clips(
    root: str | Path,
    split: str,
    n_clips: int,
    sample_rate: int,
    window_samples: int,
    max_seconds: float = 10.0,
    min_rms: float = 1e-3,
    seed: int = 0,
) -> list[Clip]:
    """``n_clips`` downloaded songs of ``split``, half real and half fake, with a non-silent centre."""
    root = Path(root)
    meta = read_split(root, split)
    meta = meta[[local_path(root, row) is not None for row in meta.itertuples()]]
    if meta.empty:
        raise FileNotFoundError(
            f"no {split} songs in {root} - run `audiosanity download sonics --split {split}`"
        )
    rng = np.random.default_rng(seed)
    per_class = {t: rng.permutation(meta.index[meta["target"] == t]).tolist() for t in (0, 1)}
    # Alternate real / fake so that any prefix of the selection stays balanced.
    order = [i for pair in zip(per_class[0], per_class[1], strict=False) for i in pair]
    order += per_class[0][len(per_class[1]) :] + per_class[1][len(per_class[0]) :]
    clips: list[Clip] = []
    for idx in order:
        row = meta.loc[idx]
        wave = load_audio(local_path(root, row), sample_rate, max_seconds)
        if len(wave) < window_samples or np.sqrt(np.mean(center_window(wave, window_samples) ** 2)) < min_rms:
            continue
        source = row.algorithm if row.target == 1 else "youtube"
        clips.append(
            Clip(name=row.filename, label=row.label, wave=wave, target=int(row.target), source=source)
        )
        if len(clips) == n_clips:
            break
    counts = {c: sum(clip.label == c for clip in clips) for c in CLASSES}
    log.info("Selected %d SONICS %s songs (%s)", len(clips), split, counts)
    return clips
