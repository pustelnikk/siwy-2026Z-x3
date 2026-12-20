"""Experiment configuration.

The schema lives here; concrete values live in YAML files under ``configs/``.
Any value can be overridden from the command line with dotted keys, e.g.
``data.n_clips=10 attribution.methods=[saliency]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from omegaconf import DictConfig, OmegaConf


@dataclass
class DataConfig:
    dataset: str = "esc50"
    root: str = "data/raw/ESC-50-master"
    n_clips: int = 50
    # Length of the analysed window, cut from the centre of each clip (padding confounds shifts).
    clip_seconds: float = 4.0
    # Windows whose RMS is below this value are skipped (ESC-50 contains near-silent clips).
    min_rms: float = 1e-3
    # ESC-50 folds to draw clips from; null = all. Use the held-out test fold of a trained head.
    folds: list[int] | None = None


@dataclass
class ModelConfig:
    arch: str = "ast"  # key in audiosanity.models.REGISTRY
    checkpoint: str = "MIT/ast-finetuned-audioset-10-10-0.4593"


@dataclass
class AttributionConfig:
    methods: list[str] = field(
        default_factory=lambda: ["saliency", "input_x_gradient", "integrated_gradients", "smoothgrad"]
    )
    # Clips explained together.
    batch_size: int = 4
    # Max model inputs in one forward+backward pass inside IG / SmoothGrad (they expand every clip into
    # many inputs). AST needs ~0.45 GB of VRAM per input, so 8 -> ~4 GB. If the GPU memory fills up,
    # Windows silently spills into system RAM and everything becomes several times slower.
    internal_batch_size: int = 8
    ig_steps: int = 16
    # Reference input of Integrated Gradients: zero | silence | mean (see attribution.BASELINES).
    ig_baseline: str = "zero"
    smoothgrad_samples: int = 16
    # Noise std as a fraction of the input range (Smilkov et al. use 0.1-0.2).
    smoothgrad_noise: float = 0.15
    # Occlusion window in seconds x equal frequency bands (bands only for spectrogram models). A stride of
    # 0.1 s keeps the windows on the patch grid of AST (10 frames).
    occlusion_seconds: float = 0.2
    occlusion_stride: float = 0.1
    occlusion_bands: int = 8
    occlusion_batch_size: int = 32
    occlusion_baseline: str = "silence"  # zero | silence | mean; silence = the sound is removed


@dataclass
class RandomizationConfig:
    # How many layer groups (counted from the output) to randomize; null = all of them.
    max_groups: int | None = None
    # cascading:   groups randomized cumulatively from the output (Adebayo et al., 2018, Fig. 2)
    # independent: one group at a time, all others trained (Adebayo et al., 2018, independent variant)
    modes: list[str] = field(default_factory=lambda: ["cascading"])
    # Seed of the random weights; null = the experiment seed. Vary it to repeat the check with other random
    # networks on the same clips.
    seed: int | None = None


@dataclass
class ShiftConfig:
    # Shifts in grid frames (one frame = model hop, 10 ms for 16 kHz models).
    shifts: list[int] = field(default_factory=lambda: [-25, -10, -3, 3, 10, 25])


@dataclass
class InvarianceConfig:
    gains_db: list[float] = field(default_factory=lambda: [-12.0, -6.0, 6.0])
    resample_rates: list[int] = field(default_factory=lambda: [8000, 22050])
    codecs: list[str] = field(default_factory=lambda: ["mp3", "ogg"])
    # Exact input invariance (Kindermans et al., 2017): the model input is shifted by a constant and the
    # first layer's bias compensates it, so the model output is identical. In model-input units (AST:
    # normalised log-mel, where a constant shift is a change of gain). Only for models that implement
    # `input_shifted`; skipped for others.
    input_shifts: list[float] = field(default_factory=lambda: [0.5])


@dataclass
class ChecksConfig:
    run: list[str] = field(
        default_factory=lambda: ["randomization", "shift", "invariance", "loudness", "agreement"]
    )
    normalizations: list[str] = field(default_factory=lambda: ["raw", "abs", "abs_max"])
    measures: list[str] = field(default_factory=lambda: ["spearman", "pearson", "ssim", "topk"])
    randomization: RandomizationConfig = field(default_factory=RandomizationConfig)
    shift: ShiftConfig = field(default_factory=ShiftConfig)
    invariance: InvarianceConfig = field(default_factory=InvarianceConfig)


@dataclass
class PlotConfig:
    # Combination shown in the main <check>.png figures; <check>_all.png shows every combination.
    normalization: str = "abs"
    measure: str = "spearman"


@dataclass
class VerdictConfig:
    # Differences from the reference smaller than this (on the measure's scale) count as no difference.
    margin: float = 0.05
    # Combination summarised in verdicts.md; verdicts.csv holds every combination.
    normalization: str = "abs"
    measure: str = "spearman"


@dataclass
class ExperimentConfig:
    name: str = "experiment"
    seed: int = 0
    device: str = "auto"  # auto | cpu | cuda
    output_dir: str = "results"
    n_bootstrap: int = 1000
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    attribution: AttributionConfig = field(default_factory=AttributionConfig)
    checks: ChecksConfig = field(default_factory=ChecksConfig)
    plot: PlotConfig = field(default_factory=PlotConfig)
    verdict: VerdictConfig = field(default_factory=VerdictConfig)


# --- Training a task-specific classification head on a frozen backbone (`audiosanity train-head`) ---


@dataclass
class HeadDataConfig:
    dataset: str = "esc50"
    root: str = "data/raw/ESC-50-master"
    # Same window as the battery: the head is trained and evaluated on what the checks will explain.
    clip_seconds: float = 4.0
    # ESC-50 folds. The battery must then draw clips from test_folds only (data.folds in its config).
    train_folds: list[int] = field(default_factory=lambda: [1, 2, 3])
    val_folds: list[int] = field(default_factory=lambda: [4])
    test_folds: list[int] = field(default_factory=lambda: [5])
    # Windows per training clip, evenly spaced over the clip (augmentation); val/test use the centre only.
    train_crops: int = 5


@dataclass
class HeadOptimConfig:
    epochs: int = 200
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4


@dataclass
class TrainHeadConfig:
    name: str = "head"
    seed: int = 0
    device: str = "auto"
    arch: str = "ast"
    # Backbone checkpoint whose head is replaced.
    base_checkpoint: str = "MIT/ast-finetuned-audioset-10-10-0.4593"
    # Where the trained model (loadable as model.checkpoint in a battery config) is written.
    output_dir: str = "checkpoints/head"
    # Clips per forward pass when computing the frozen backbone's embeddings.
    embed_batch_size: int = 16
    data: HeadDataConfig = field(default_factory=HeadDataConfig)
    optim: HeadOptimConfig = field(default_factory=HeadOptimConfig)


def load_config(
    path: str | Path | None = None, overrides: list[str] | None = None, schema: type = ExperimentConfig
) -> DictConfig:
    """Merge defaults <- YAML file <- command-line overrides and validate against the schema."""
    cfg = OmegaConf.structured(schema)
    if path is not None:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(path))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return cfg
