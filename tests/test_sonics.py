import json

import av
import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from audiosanity import heads
from audiosanity.config import TrainHeadConfig, load_config
from audiosanity.data import load_audio
from audiosanity.models import ASTClassifier
from audiosanity.sonics import load_sonics_clips, load_sonics_songs, read_split

SR = 16_000


def write_m4a(path, stereo: np.ndarray, sr: int) -> None:
    """AAC in an m4a container, like the audio tracks yt-dlp fetches from YouTube."""
    with av.open(str(path), "w") as container:
        stream = container.add_stream("aac", rate=sr, layout="stereo")
        frame = av.AudioFrame.from_ndarray(stereo.astype(np.float32), format="fltp", layout="stereo")
        frame.sample_rate = sr
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)


def tone(seconds: float, hz: float, sr: int = SR, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return amp * np.sin(2 * np.pi * hz * t)


@pytest.fixture
def fake_sonics(tmp_path):
    """SONICS lookalike: real songs (m4a, 300 Hz) and fakes (mp3, 3 kHz), 4 per class per split.

    Only 3 of the 4 songs of each class are "downloaded", like a partial sample of the real dataset.
    """
    root = tmp_path / "sonics"
    (root / "fake_songs").mkdir(parents=True)
    (root / "real_songs").mkdir()
    for split in ("train", "valid", "test"):
        rows = []
        for i in range(4):
            real, fake = f"real_{split}_{i}", f"fake_{split}_{i}_suno_0"
            rows.append(
                dict(
                    filename=real,
                    filepath=f"real_songs/{real}.mp3",
                    target=0,
                    algorithm=None,
                    youtube_id=f"yt{split}{i}",
                    duration=12.0,
                )
            )
            rows.append(
                dict(
                    filename=fake,
                    filepath=f"fake_songs/{fake}.mp3",
                    target=1,
                    algorithm="chirp-v3",
                    youtube_id=None,
                    duration=12.0,
                )
            )
            if i < 3:
                write_m4a(root / "real_songs" / f"{real}.m4a", np.stack([tone(3, 300, 44_100)] * 2), 44_100)
                sf.write(root / "fake_songs" / f"{fake}.mp3", tone(3, 3000, 44_100), 44_100)
        pd.DataFrame(rows).to_csv(root / f"{split}.csv", index=False)
    return root


def test_decode_averages_channels_without_gain(tmp_path):
    path = tmp_path / "x.m4a"
    write_m4a(path, np.stack([tone(2, 440, 44_100, 0.5)] * 2), 44_100)
    wave = load_audio(path, SR)
    assert abs(len(wave) - 2 * SR) < 0.05 * SR
    assert 0.4 < np.abs(wave).max() < 0.6  # mean of the channels: no +3 dB downmix gain


def test_load_audio_keeps_centre(tmp_path):
    path = tmp_path / "ramp.wav"
    sf.write(path, np.linspace(-1, 1, 10 * SR).astype(np.float32), SR)
    wave = load_audio(path, SR, max_seconds=2.0)
    assert len(wave) == 2 * SR
    assert abs(wave.mean()) < 0.01  # centre of a symmetric ramp


def test_split_and_selection(fake_sonics):
    meta = read_split(fake_sonics, "test")
    assert len(meta) == 8 and set(meta["label"]) == {"real", "fake"}
    songs = load_sonics_songs(fake_sonics, "test", SR, max_seconds=2.0)
    assert len(songs) == 6  # only the downloaded ones
    clips = load_sonics_clips(fake_sonics, "test", 4, SR, SR, max_seconds=2.0)
    assert [c.label for c in clips] == ["real", "fake", "real", "fake"]  # balanced from the start
    assert {c.source for c in clips} == {"youtube", "chirp-v3"}
    assert all(len(c.wave) == 2 * SR for c in clips)
    with pytest.raises(ValueError):
        read_split(fake_sonics, "dev")


def test_train_head_on_sonics(fake_sonics, tmp_path, monkeypatch):
    monkeypatch.setattr(heads, "load_model", lambda *a, **k: ASTClassifier.tiny().requires_grad_(False))
    out_dir = tmp_path / "ckpt"
    cfg = load_config(
        None,
        [
            "data.dataset=sonics",
            f"data.root={fake_sonics.as_posix()}",
            f"output_dir={out_dir.as_posix()}",
            "device=cpu",
            "data.clip_seconds=1.0",
            "data.max_seconds=2.0",
            "data.train_crops=3",
            "optim.epochs=40",
            "optim.batch_size=8",
            "optim.lr=0.01",
        ],
        schema=TrainHeadConfig,
    )
    heads.train_head(cfg)
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["n_classes"] == 2 and metrics["n_clips"] == {"train": 6, "val": 6, "test": 6}
    assert metrics["n_windows"]["train"] == 6 * 3
    assert metrics["accuracy"]["train"] > 0.8  # 300 Hz vs 3 kHz is trivially separable
    reloaded = ASTClassifier.from_pretrained(str(out_dir))
    assert reloaded.labels == ["real", "fake"] and not reloaded.multi_label
