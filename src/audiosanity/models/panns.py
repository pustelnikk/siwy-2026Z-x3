"""PANNs CNN14 (Kong et al., 2020, arXiv:1912.10211), 16 kHz variant: the convolutional architecture.

Re-implemented from https://github.com/qiuqiangkong/audioset_tagging_cnn (class ``Cnn14_16k``, MIT) so that
the published weights load unchanged. Differences from the original, none of which changes the function
learned by the network:

* every ReLU is a separate ``nn.ReLU`` module (the original calls ``F.relu_``): Captum's Guided Backprop
  hooks modules, so with functional ReLUs it would silently return plain gradients;
* the input batch norm ``bn0`` is split. Its running statistics standardise the log-mel in ``features()`` and
  its affine part stays in the network. The model input is then on the same footing as for AST: zero means
  "dataset-mean log-mel" in both (with raw decibels, zero would be a *loud* sound), which matters for
  Integrated Gradients and Input x Gradient;
* the STFT uses ``center=False`` instead of reflection padding, so frame ``k`` starts at sample ``160 k`` as
  the common grid requires and no padding enters the model;
* dropout and SpecAugment, active only in training, are left out.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import logging
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers.audio_utils import mel_filter_bank

from audiosanity.models.base import AudioClassifier

log = logging.getLogger(__name__)

AMIN = 1e-10  # power floor of the log-mel, as in the original front end
CHANNELS = (64, 128, 256, 512, 1024, 2048)

CHECKPOINT_NAME = "Cnn14_16k_mAP=0.438.pth"
CHECKPOINT_URL = f"https://zenodo.org/api/records/3987831/files/{CHECKPOINT_NAME}/content"
CHECKPOINT_MD5 = "362fc5ff18f1d6ad2f6d464b45893f2c"
LABELS_NAME = "class_labels_indices.csv"
LABELS_URL = (
    f"https://raw.githubusercontent.com/qiuqiangkong/audioset_tagging_cnn/master/metadata/{LABELS_NAME}"
)


def _fetch(url: str, target: Path, md5: str | None = None) -> None:
    """Download to a temporary name first, so an interrupted download never looks complete."""
    part = target.with_name(target.name + ".part")
    with urllib.request.urlopen(url) as response, open(part, "wb") as f:
        shutil.copyfileobj(response, f)
    if md5 is not None:
        with open(part, "rb") as f:
            digest = hashlib.file_digest(f, "md5").hexdigest()
        if digest != md5:
            part.unlink()
            raise RuntimeError(f"checksum mismatch for {url}: {digest} != {md5}")
    part.replace(target)


def download_panns(out_dir: str | Path = "checkpoints/panns") -> Path:
    """Download the AudioSet CNN14 weights (~360 MB) and class names; skips files already present."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / CHECKPOINT_NAME
    if not checkpoint.exists():
        log.info("Downloading %s (~360 MB)", CHECKPOINT_URL)
        _fetch(CHECKPOINT_URL, checkpoint, CHECKPOINT_MD5)
    if not (out_dir / LABELS_NAME).exists():
        _fetch(LABELS_URL, out_dir / LABELS_NAME)
    return checkpoint


def _load_published(path: Path) -> dict[str, torch.Tensor]:
    """State dict of a published ``.pth`` file.

    The file also pickles the training sampler (numpy arrays). Only the numpy types it needs are allowed,
    so loading still cannot execute arbitrary code.
    """
    from numpy._core.multiarray import _reconstruct, scalar

    allowed = [
        (_reconstruct, "numpy.core.multiarray._reconstruct"),
        (scalar, "numpy.core.multiarray.scalar"),
        np.ndarray,
        np.dtype,
        *(type(np.dtype(t)) for t in ("float32", "float64", "int64")),
    ]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True)["model"]


class InputNorm(nn.Module):
    """The original ``bn0`` (per mel band, inference mode) split into standardisation and affine part."""

    eps = 1e-5

    def __init__(self, n_mels: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n_mels))
        self.bias = nn.Parameter(torch.zeros(n_mels))
        self.register_buffer("running_mean", torch.zeros(n_mels))
        self.register_buffer("running_var", torch.ones(n_mels))

    def standardise(self, logmel: torch.Tensor) -> torch.Tensor:
        return (logmel - self.running_mean) / torch.sqrt(self.running_var + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight + self.bias


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, pool: bool):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.relu2 = nn.ReLU()
        self.pool = nn.AvgPool2d(2) if pool else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu1(self.bn1(self.conv1(x)))
        return self.pool(self.relu2(self.bn2(self.conv2(x))))


class Cnn14(nn.Module):
    """Standardised log-mel ``(B, T, F)`` -> logits. Parameter names match the published checkpoint."""

    def __init__(self, n_classes: int, channels: tuple[int, ...] = CHANNELS, n_mels: int = 64):
        super().__init__()
        self.bn0 = InputNorm(n_mels)
        for i, (c_in, c_out) in enumerate(zip((1, *channels[:-1]), channels, strict=True), start=1):
            setattr(self, f"conv_block{i}", ConvBlock(c_in, c_out, pool=i < len(channels)))
        self.n_blocks = len(channels)
        self.fc1 = nn.Linear(channels[-1], channels[-1])
        self.relu_fc = nn.ReLU()
        self.fc_audioset = nn.Linear(channels[-1], n_classes)

    @property
    def blocks(self) -> list[nn.Module]:
        return [getattr(self, f"conv_block{i}") for i in range(1, self.n_blocks + 1)]

    def embed(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.bn0(inputs).unsqueeze(1)  # (B, 1, T, F)
        for block in self.blocks:
            x = block(x)
        x = x.mean(dim=3)  # frequency
        x = x.amax(dim=2) + x.mean(dim=2)  # time
        return self.relu_fc(self.fc1(x))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.fc_audioset(self.embed(inputs))


class PANNsClassifier(AudioClassifier):
    """CNN14; attributions live on its 64-band log-mel spectrogram (32 ms windows, 10 ms hop).

    Five 2x2 poolings give a total time stride of 32 frames, so exact shift equivariance can only be
    expected for shifts by multiples of 32 frames (AST: 10).
    """

    window_length = 512
    supports_input_shift = True

    def __init__(self, model: Cnn14, labels: list[str], multi_label: bool):
        super().__init__()
        self.model = model.eval()
        self.labels = list(labels)
        self.multi_label = multi_label
        self.input_offset = 0.0  # constant added to the model input (see input_shifted)
        n_mels = len(model.bn0.weight)
        mel = mel_filter_bank(
            num_frequency_bins=self.window_length // 2 + 1,
            num_mel_filters=n_mels,
            min_frequency=50,
            max_frequency=8000,
            sampling_rate=self.sample_rate,
            norm="slaney",
            mel_scale="slaney",
        )
        self.register_buffer("mel", torch.as_tensor(mel, dtype=torch.float32))
        self.register_buffer("window", torch.hann_window(self.window_length))

    # --- Loading and saving ---

    @classmethod
    def from_pretrained(cls, checkpoint: str | Path) -> PANNsClassifier:
        """``checkpoint`` is the published ``.pth`` file or a directory written by ``save_pretrained``."""
        path = Path(checkpoint)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found - run `audiosanity download panns` first")
        if path.is_dir():
            meta = json.loads((path / "config.json").read_text(encoding="utf-8"))
            model = Cnn14(len(meta["labels"]), tuple(meta["channels"]), meta["n_mels"])
            model.load_state_dict(torch.load(path / "model.pt", map_location="cpu", weights_only=True))
            return cls(model, meta["labels"], meta["multi_label"])

        state = _load_published(path)
        # The front end (STFT, mel filters) is recomputed in features().
        state = {k: v for k, v in state.items() if not k.startswith(("spectrogram_", "logmel_"))}
        del state["bn0.num_batches_tracked"]
        with open(path.with_name(LABELS_NAME), newline="", encoding="utf-8") as f:
            labels = [row["display_name"] for row in csv.DictReader(f)]
        model = Cnn14(len(labels))
        model.load_state_dict(state)
        return cls(model, labels, multi_label=True)

    def save_pretrained(self, path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        meta = {
            "architecture": "Cnn14_16k",
            "labels": self.labels,
            "multi_label": self.multi_label,
            "channels": [b.conv2.out_channels for b in self.model.blocks],
            "n_mels": len(self.model.bn0.weight),
        }
        (path / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        torch.save(self.model.state_dict(), path / "model.pt")

    @classmethod
    def tiny(cls, num_labels: int = 5) -> PANNsClassifier:
        """Small randomly initialised model for tests (no download)."""
        model = Cnn14(num_labels, channels=(4, 4, 8, 8, 16, 16))
        # Typical log-mel level of the published model, so inputs are roughly standardised.
        model.bn0.running_mean.fill_(-30.0)
        model.bn0.running_var.fill_(400.0)
        return cls(model, [f"class{i}" for i in range(num_labels)], multi_label=False)

    # --- Audio -> input -> logits ---

    def n_frames(self, n_samples: int) -> int:
        return 1 + (n_samples - self.window_length) // self.hop_length

    def logmel(self, waves: np.ndarray) -> torch.Tensor:
        """Log-mel power in decibels, ``(B, T, F)``."""
        x = torch.as_tensor(np.asarray(waves, dtype=np.float32), device=self.device)
        spec = torch.stft(
            x,
            n_fft=self.window_length,
            hop_length=self.hop_length,
            window=self.window,
            center=False,
            return_complex=True,
        )
        power = spec.abs().square().transpose(1, 2)  # (B, T, n_fft // 2 + 1)
        return 10 * torch.log10(torch.clamp(power @ self.mel, min=AMIN))

    def features(self, waves: np.ndarray) -> torch.Tensor:
        return self.model.bn0.standardise(self.logmel(waves)) + self.input_offset

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.model(inputs)

    def input_shifted(self, offset: float) -> PANNsClassifier:
        """``w (x + c) + b = w x + (b + c w)``, so subtracting ``c w`` from the bias is exact."""
        shifted = copy.deepcopy(self)
        bn0 = shifted.model.bn0
        with torch.no_grad():
            bn0.bias -= offset * bn0.weight
        shifted.input_offset = self.input_offset + offset
        return shifted

    # --- Maps ---

    def to_grid(self, attributions: torch.Tensor, n_samples: int) -> np.ndarray:
        return attributions.detach().float().cpu().numpy()

    def reference(self, waves: np.ndarray) -> np.ndarray:
        # Plain decibels: the per-band standardisation of the model input would remove the spectral tilt.
        return self.logmel(waves).cpu().numpy()

    def layer_groups(self) -> list[tuple[str, list[nn.Module]]]:
        """Batch-norm statistics are buffers: the check re-estimates them (``refresh_batch_norm``)."""
        groups: list[tuple[str, list[nn.Module]]] = [
            ("head", [self.model.fc_audioset]),
            ("fc1", [self.model.fc1]),
        ]
        for i in reversed(range(self.model.n_blocks)):
            groups.append((f"conv_block{i + 1}", [self.model.blocks[i]]))
        groups.append(("input_norm", [self.model.bn0]))
        return groups

    # --- Classification head ---

    def embed(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.model.embed(inputs)

    def new_head(self, labels: list[str]) -> nn.Module:
        return nn.Linear(self.model.fc_audioset.in_features, len(labels)).to(self.device)

    def set_head(self, head: nn.Module, labels: list[str]) -> None:
        self.model.fc_audioset = head
        self.labels = list(labels)
        self.multi_label = False
