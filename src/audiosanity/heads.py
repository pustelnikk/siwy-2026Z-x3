"""Train a task-specific classification head on a frozen backbone (linear probing).

The public AST checkpoint is an AudioSet tagger (527 classes). To explain a model that actually solves
ESC-50, its head is replaced by a 50-class head trained on ESC-50 while every backbone weight stays
frozen. Because the backbone is frozen, its embeddings are computed once and the head is trained on
them, which takes seconds instead of hours.

Splits:
    train -> fit the head (several windows per clip as augmentation)
    val   -> choose the epoch (best validation accuracy)
    test  -> report accuracy; the battery later explains clips from this split only

ESC-50 uses its predefined folds (``train_folds`` / ``val_folds`` / ``test_folds``). SONICS uses its
official train / valid / test splits, restricted to the songs downloaded with
``audiosanity download sonics --split <split>``; its head separates real (0) from fake (1) songs.

Every window has the same length as in the battery (``clip_seconds``), so the head is trained on
exactly the kind of input that is explained later.

The output directory holds a Hugging Face checkpoint that ``load_model(arch, output_dir)`` loads like
any other, plus ``metrics.json``, ``predictions_test.csv``, ``config.yaml`` and TensorBoard logs.
"""

from __future__ import annotations

import copy
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from audiosanity.data import Clip, center_window, esc50_labels, load_esc50_folds
from audiosanity.models import AudioClassifier, load_model
from audiosanity.pipeline import resolve_device, seed_everything

log = logging.getLogger(__name__)


def crop_offsets(clip_samples: int, window_samples: int, n_crops: int, hop: int) -> list[int]:
    """Offsets (relative to the centre window) of ``n_crops`` windows spread evenly over the clip.

    Offsets are multiples of ``hop`` so every crop lies on the model's frame grid.
    """
    margin = (clip_samples - window_samples) // 2
    if n_crops <= 1 or margin <= 0:
        return [0]
    raw = np.linspace(-margin, margin, n_crops)
    return sorted({int(np.clip(round(o / hop) * hop, -margin, margin)) for o in raw})


def windows_of(
    clips: list[Clip], window_samples: int, n_crops: int, hop: int
) -> tuple[np.ndarray, np.ndarray]:
    """``n_crops`` windows per clip (offsets computed per clip, since recordings may differ in length)."""
    waves, targets = [], []
    for clip in clips:
        if len(clip.wave) < window_samples:
            continue
        for offset in crop_offsets(len(clip.wave), window_samples, n_crops, hop):
            waves.append(center_window(clip.wave, window_samples, offset))
            targets.append(clip.target)
    return np.stack(waves), np.asarray(targets, dtype=np.int64)


def dataset_splits(data_cfg, sample_rate: int) -> tuple[list[str], dict[str, tuple[list[Clip], str]]]:
    """Class names and, per split (train / val / test), its clips and a description for logs/metrics."""
    if data_cfg.dataset == "esc50":
        labels = esc50_labels(data_cfg.root)
        splits = {
            name: (load_esc50_folds(data_cfg.root, list(folds), sample_rate), f"folds {list(folds)}")
            for name, folds in (
                ("train", data_cfg.train_folds),
                ("val", data_cfg.val_folds),
                ("test", data_cfg.test_folds),
            )
        }
        return labels, splits
    if data_cfg.dataset == "sonics":
        from audiosanity.sonics import CLASSES, load_sonics_songs

        splits = {}
        for name, split in (("train", "train"), ("val", "valid"), ("test", "test")):
            clips = load_sonics_songs(data_cfg.root, split, sample_rate, data_cfg.max_seconds)
            if not clips:
                raise FileNotFoundError(
                    f"no SONICS {split} songs downloaded - run `audiosanity download sonics --split {split}`"
                )
            splits[name] = (clips, f"split {split}")
        return list(CLASSES), splits
    raise ValueError(f"head training does not support dataset {data_cfg.dataset!r}")


@torch.no_grad()
def embed_waves(model: AudioClassifier, waves: np.ndarray, batch_size: int) -> torch.Tensor:
    out = [
        model.embed(model.features(waves[i : i + batch_size])).float().cpu()
        for i in range(0, len(waves), batch_size)
    ]
    return torch.cat(out)


@torch.no_grad()
def evaluate(head: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float, torch.Tensor]:
    """Loss, accuracy and logits of ``head`` on embeddings ``x`` with labels ``y``."""
    head.eval()
    logits = head(x)
    loss = nn.functional.cross_entropy(logits, y).item()
    return loss, (logits.argmax(1) == y).float().mean().item(), logits


def fit_head(
    head: nn.Module,
    train: tuple[torch.Tensor, torch.Tensor],
    val: tuple[torch.Tensor, torch.Tensor],
    cfg,
    writer: SummaryWriter | None = None,
) -> dict:
    """Train ``head`` in place with AdamW; it ends with the weights of the best validation epoch."""
    x_train, y_train = train
    generator = torch.Generator().manual_seed(0)
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best = {"val_acc": -1.0, "val_loss": float("inf"), "epoch": 0}
    best_state = copy.deepcopy(head.state_dict())
    for epoch in range(1, cfg.epochs + 1):
        head.train()
        order = torch.randperm(len(x_train), generator=generator)
        total = 0.0
        for start in range(0, len(order), cfg.batch_size):
            idx = order[start : start + cfg.batch_size]
            loss = nn.functional.cross_entropy(head(x_train[idx]), y_train[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        train_loss = total / len(order)
        val_loss, val_acc, _ = evaluate(head, *val)
        if writer is not None:
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/val", val_loss, epoch)
            writer.add_scalar("accuracy/val", val_acc, epoch)
        # Ties in accuracy (common with 400 clips) are broken by the lower validation loss.
        if val_acc > best["val_acc"] or (val_acc == best["val_acc"] and val_loss < best["val_loss"]):
            best = {"val_acc": val_acc, "val_loss": val_loss, "epoch": epoch, "train_loss": train_loss}
            best_state = copy.deepcopy(head.state_dict())
    head.load_state_dict(best_state)
    return best


def train_head(cfg) -> Path:
    """Run the whole procedure described in the module docstring; returns the output directory."""
    seed_everything(cfg.seed)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out_dir / "train_config.yaml")

    device = resolve_device(cfg.device)
    model = load_model(cfg.arch, cfg.base_checkpoint, device)
    window = int(cfg.data.clip_seconds * model.sample_rate)
    labels, sources = dataset_splits(cfg.data, model.sample_rate)

    splits = {}
    for split, (clips, description) in sources.items():
        clips = [c for c in clips if len(c.wave) >= window]
        n_crops = cfg.data.train_crops if split == "train" else 1
        waves, targets = windows_of(clips, window, n_crops, model.hop_length)
        log.info("%-5s %s: %d clips -> %d windows, embedding...", split, description, len(clips), len(waves))
        x = embed_waves(model, waves, cfg.embed_batch_size).to(device)
        splits[split] = {
            "clips": clips,
            "description": description,
            "x": x,
            "y": torch.as_tensor(targets, device=device),
        }

    head = model.new_head(labels).to(device)
    head.requires_grad_(True)
    with SummaryWriter(out_dir / "tb") as writer:
        best = fit_head(
            head,
            (splits["train"]["x"], splits["train"]["y"]),
            (splits["val"]["x"], splits["val"]["y"]),
            cfg.optim,
            writer,
        )
        _, train_acc, _ = evaluate(head, splits["train"]["x"], splits["train"]["y"])
        test_loss, test_acc, test_logits = evaluate(head, splits["test"]["x"], splits["test"]["y"])
        writer.add_scalar("accuracy/test", test_acc, best["epoch"])
    log.info("best epoch %d: val acc %.3f, test acc %.3f", best["epoch"], best["val_acc"], test_acc)

    head.requires_grad_(False)
    model.set_head(head.eval(), labels)
    model.save_pretrained(out_dir)

    probs = torch.softmax(test_logits, dim=1).cpu().numpy()
    test_clips = splits["test"]["clips"]
    pd.DataFrame(
        {
            "file": [c.name for c in test_clips],
            "label": [c.label for c in test_clips],
            "source": [c.source for c in test_clips],
            "predicted": [labels[i] for i in probs.argmax(1)],
            "score": probs.max(1),
            "correct": probs.argmax(1) == np.array([c.target for c in test_clips]),
        }
    ).to_csv(out_dir / "predictions_test.csv", index=False)

    metrics = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "arch": cfg.arch,
        "base_checkpoint": cfg.base_checkpoint,
        "n_classes": len(labels),
        "clip_seconds": cfg.data.clip_seconds,
        "dataset": cfg.data.dataset,
        "splits": {s: v["description"] for s, v in splits.items()},
        "n_clips": {s: len(v["clips"]) for s, v in splits.items()},
        "n_windows": {s: len(v["y"]) for s, v in splits.items()},
        "best_epoch": best["epoch"],
        "accuracy": {"train": train_acc, "val": best["val_acc"], "test": test_acc},
        "loss": {"val": best["val_loss"], "test": test_loss},
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return out_dir
