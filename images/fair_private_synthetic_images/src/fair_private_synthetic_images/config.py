"""Configuration objects. Each mechanism has its own config, so a disabled mechanism never needs (or silently accepts) parameters.

    mode               privacy   fairness   configs that apply
    "none"             off       off        DatasetConfig, LatentConfig (backend="latent_diffusion") | nothing extra (backend="pretrained_decoder")
    "privacy"          ON        off        DatasetConfig, PrivacyConfig
    "fairness"         off       ON         DatasetConfig, LatentConfig, FairnessConfig
    "privacy_fairness" ON        ON         DatasetConfig, PrivacyConfig, LatentConfig, FairnessConfig, IntegrationConfig

Defaults are the values of the reference notebooks. They are starting points, NOT values tuned or validated for your data.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence

from .utils import ConfigError

MODES = ("none", "privacy", "fairness", "privacy_fairness")
BACKENDS = ("latent_diffusion", "pretrained_decoder")
COMPOSITIONS = ("natural", "sensitive_balanced", "group_balanced", "custom")


class _Serialisable:
    """to_dict / from_dict with tuples restored and unknown keys rejected."""
    _tuple_fields: tuple = ()

    def __post_init__(self):  # lists given for sequence fields are stored as tuples (equality and hashing then match from_dict)
        for k in self._tuple_fields:
            v = getattr(self, k)
            if isinstance(v, list):
                setattr(self, k, tuple(v))

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        for k, v in d.items():
            if isinstance(v, tuple):
                d[k] = list(v)
        return d

    @classmethod
    def from_dict(cls, d: dict):
        known = {f.name for f in dataclasses.fields(cls)}
        extra = set(d) - known
        if extra:
            raise ConfigError(f"unknown {cls.__name__} keys: {sorted(extra)}")
        d = dict(d)
        for k in cls._tuple_fields:
            if d.get(k) is not None:
                d[k] = tuple(d[k])
        return cls(**d)


def _positive(obj, names):
    for k in names:
        if getattr(obj, k) <= 0:
            raise ConfigError(f"{type(obj).__name__}.{k} must be > 0, got {getattr(obj, k)!r}")


# ================================================================================================ dataset
@dataclass
class DatasetConfig(_Serialisable):
    """Where the images and labels are, and how the data is split. Nothing dataset-specific is built in.

    Provide EITHER ``metadata_path`` (CSV path or pandas DataFrame, one row per image) with ``image_root`` for relative paths, OR only
    ``image_root`` with ``layout="class_folders"`` (``image_root/<target value>/*.png``; then no sensitive/identity columns exist).
    All label columns must be binary; the positive value of a non-0/1, non-±1 column must be given in ``positive_values``.
    """
    image_root: Optional[str] = None
    metadata_path: Any = None                      # CSV path or DataFrame
    layout: str = "metadata"                       # "metadata" | "class_folders"
    path_column: str = "path"
    target_column: str = "target"
    sensitive_columns: Sequence[str] = ()          # fairness modes need exactly one; privacy may preserve several
    identity_column: Optional[str] = None          # subject / patient / person id: required for privacy, used for identity-disjoint splits
    attribute_columns: Sequence[str] = ()          # extra binary attributes the privacy mechanism should preserve (e.g. body site one-hots)
    positive_values: Dict[str, Any] = field(default_factory=dict)   # column -> value that means 1
    center_crop: Optional[int] = None              # optional centre crop (px) before the centre square crop + resize
    check_files: bool = True
    # identity-disjoint split done by FairSyntheticGenerator.fit when you do not pass your own splits
    validation_fraction: float = 0.15
    test_fraction: float = 0.15                    # held out, never used by fit; FairSyntheticGenerator.evaluate uses it
    split_seed: int = 0
    _tuple_fields = ("sensitive_columns", "attribute_columns")

    def validate(self) -> "DatasetConfig":
        if self.layout not in ("metadata", "class_folders"):
            raise ConfigError("DatasetConfig.layout must be 'metadata' or 'class_folders'")
        if self.layout == "metadata" and self.metadata_path is None:
            raise ConfigError("DatasetConfig needs metadata_path (CSV or DataFrame) for layout='metadata'")
        if self.layout == "class_folders" and (self.image_root is None or self.sensitive_columns or self.identity_column or self.attribute_columns):
            raise ConfigError("layout='class_folders' needs image_root and supports no sensitive / identity / attribute columns "
                              "(a folder layout cannot encode them; use a metadata table)")
        if isinstance(self.sensitive_columns, str) or isinstance(self.attribute_columns, str):
            raise ConfigError("sensitive_columns / attribute_columns must be lists of column names, not a string")
        cols = [self.target_column, *self.sensitive_columns, *self.attribute_columns]
        if len(set(cols)) != len(cols):
            raise ConfigError(f"a column is listed twice among target / sensitive / attribute columns: {cols}")
        if not (0 <= self.validation_fraction < 1 and 0 <= self.test_fraction < 1 and self.validation_fraction + self.test_fraction < 1):
            raise ConfigError("validation_fraction and test_fraction must be in [0, 1) with a sum < 1")
        if self.center_crop is not None and self.center_crop <= 0:
            raise ConfigError("center_crop must be positive or None")
        return self

    def to_dict(self) -> dict:
        d = super().to_dict()
        if not isinstance(self.metadata_path, (str, type(None))):
            d["metadata_path"] = f"<{type(self.metadata_path).__name__} supplied in memory>"
        d["positive_values"] = {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in self.positive_values.items()}
        return d

    def load(self, resolution: int = 128):
        """Build the validated :class:`~fair_synthetic_images.data.ImageDataset`."""
        from .data import ImageDataset
        self.validate()
        if self.layout == "class_folders":
            return ImageDataset.from_class_folders(self.image_root, positive_target=self.positive_values.get("target"),
                                                   resolution=resolution, center_crop=self.center_crop)
        return ImageDataset.from_metadata(self.metadata_path, image_root=self.image_root, path_column=self.path_column,
                                          target_column=self.target_column, sensitive_columns=list(self.sensitive_columns),
                                          identity_column=self.identity_column, attribute_columns=list(self.attribute_columns),
                                          positive_values=dict(self.positive_values), resolution=resolution,
                                          center_crop=self.center_crop, check_files=self.check_files)


# ================================================================================================ latent-diffusion stack (fairness notebook)
@dataclass
class LatentConfig(_Serialisable):
    """The fairness notebook's generator stack: frozen two-stream features -> encoder -> conditional latent diffusion (trained from scratch).

    Used by ``mode="fairness"``, ``mode="privacy_fairness"`` and ``mode="none", backend="latent_diffusion"``. It contains no fairness
    weights: in ``mode="none"`` the encoder is the notebook's unregularised reference encoder (lambda = 0, "variant A").
    """
    resolution: int = 128                 # generation resolution (square). Divisible by latent_downsample * 2**(levels-1)
    feature_resolution: int = 224         # resolution at which the frozen extractor sees images (notebook: 224)
    feature_batch: int = 32
    seed: int = 42
    device: str = "auto"
    amp: bool = True                      # fp16 autocast, CUDA only
    # encoder
    emb_dim: int = 128
    enc_epochs: int = 30
    enc_batch: int = 256
    enc_lr: float = 1e-3
    enc_weight_decay: float = 1e-4
    enc_hidden: int = 1024
    dec_hidden: int = 512
    recon_semantic_weight: float = 1.0
    recon_latent_weight: float = 1.0
    utility_weight: float = 1.0
    fair_per_group: int = 64              # estimation batch per (target, sensitive) cell; built for every encoder (also lambda = 0) as in the notebook
    notebook_rng_compat: bool = False     # burn the random numbers of the notebook's inert adversary init (bitwise-comparable runs)
    # diffusion
    gen_channels: Sequence[int] = (128, 256, 256)
    gen_layers_per_block: int = 2
    gen_norm_groups: int = 32
    gen_steps: int = 12000
    gen_batch: int = 128
    gen_lr: float = 2e-4
    gen_warmup: int = 500
    gen_grad_clip: float = 1.0
    ema_decay: float = 0.999
    cfg_drop: float = 0.1
    num_train_timesteps: int = 1000
    use_sensitive_conditioning: bool = True
    hflip_augment: bool = True            # turn OFF for orientation-sensitive images
    log_every: int = 100
    cache_dir: Optional[str] = None       # optional cache of decoded uint8 images
    # Resumable training: with a directory (e.g. on Google Drive), fit saves the prepared encoder stage once and the diffusion training
    # state every `resume_every` steps there, and a later fit with the same data and config continues from the last save.
    resume_dir: Optional[str] = None
    resume_every: int = 1000
    _tuple_fields = ("gen_channels",)

    def validate(self, latent_downsample: int = 8) -> "LatentConfig":
        _positive(self, ["resolution", "feature_resolution", "feature_batch", "emb_dim", "enc_epochs", "enc_batch", "gen_steps", "gen_batch",
                         "fair_per_group", "gen_layers_per_block", "num_train_timesteps", "enc_hidden", "dec_hidden", "log_every", "resume_every"])
        for k in ("utility_weight", "recon_semantic_weight", "recon_latent_weight", "enc_lr", "gen_lr"):
            if getattr(self, k) < 0:
                raise ConfigError(f"LatentConfig.{k} must be >= 0")
        if not 0 <= self.cfg_drop < 1 or not 0 < self.ema_decay < 1:
            raise ConfigError("cfg_drop must be in [0, 1) and ema_decay in (0, 1)")
        if len(self.gen_channels) < 1 or any(c % self.gen_norm_groups for c in self.gen_channels):
            raise ConfigError(f"gen_channels {tuple(self.gen_channels)} must be non-empty and divisible by gen_norm_groups={self.gen_norm_groups}")
        need = latent_downsample * 2 ** (len(self.gen_channels) - 1)
        if self.resolution % need:
            raise ConfigError(f"resolution={self.resolution} must be divisible by latent_downsample*2**(levels-1) = {need} "
                              f"(extractor downsample {latent_downsample}, {len(self.gen_channels)} UNet levels)")
        if self.feature_resolution % latent_downsample:
            raise ConfigError(f"feature_resolution={self.feature_resolution} must be divisible by the extractor's latent downsample {latent_downsample}")
        return self


# ================================================================================================ fairness (Variant D)
@dataclass
class FairnessConfig(_Serialisable):
    """Variant D of the fairness notebook: lam_fair * conditional MMD + lam_eo * soft Equalized-Odds on the encoder.
    Needs exactly ONE binary sensitive attribute and a binary target. Untuned notebook defaults: tune lam_* on validation data."""
    lam_fair: float = 10.0
    lam_eo: float = 3.0
    mmd_factors: Sequence[float] = (0.25, 1.0, 4.0)   # bandwidth multipliers of the median heuristic (fixed from the lambda=0 encoder)
    _tuple_fields = ("mmd_factors",)

    def validate(self) -> "FairnessConfig":
        if self.lam_fair < 0 or self.lam_eo < 0:
            raise ConfigError("lam_fair and lam_eo must be >= 0")
        if self.lam_fair == 0 and self.lam_eo == 0:
            raise ConfigError("lam_fair = lam_eo = 0 is the unregularised baseline, not the fairness method. "
                              "Use mode='none', backend='latent_diffusion' for the baseline.")
        if not self.mmd_factors or any(f <= 0 for f in self.mmd_factors):
            raise ConfigError("mmd_factors must be a non-empty sequence of positive numbers")
        return self


# ================================================================================================ privacy (CelebA v2 / ISIC v3 notebooks)
@dataclass
class PrivacyConfig(_Serialisable):
    """Latent identity anonymisation of the two privacy notebooks (ONE implementation; the notebooks differ only in these settings).

    Defaults = the ISIC notebook ("v3": encoder input [semantic | decoder embedding], same-identity swap loss, rare-class loss weights,
    target-AUROC checkpoint score). ``PrivacyConfig.celeba_v2()`` returns the CelebA notebook's settings.
    This is an EMPIRICAL anonymisation (identity replacement + noise + similarity guards), NOT differential privacy.
    """
    # which attributes survive / must be shared by the new identity (None = derived from the DatasetConfig, see FairSyntheticGenerator)
    preserve_columns: Optional[Sequence[str]] = None   # default: target + sensitive_columns + attribute_columns
    match_columns: Optional[Sequence[str]] = None      # default: target + sensitive_columns (must be a subset of preserve_columns)
    identity_any_columns: Sequence[str] = ()           # identity-level value = "any image positive" (ISIC: melanoma) instead of majority vote
    match_source: str = "labels"                       # "labels": use the source's labels when known (ISIC) | "predicted": always predict from Z_utility (CelebA)
    # data requirements
    min_images_per_identity: int = 5
    small_identities: str = "raise"                    # "raise" | "drop" identities with fewer images than min_images_per_identity
    val_fraction: float = 0.2                          # per identity: held-out photos of TRAINING people (checkpoint selection, source guard)
    image_resolution: int = 256                        # images are centre-square-cropped and resized to this before the encoders' own preprocessing
    # split model
    split_input: str = "semantic+condition"            # "semantic" (CelebA v2) | "semantic+condition" (ISIC v3)
    z_sens_dim: int = 128
    z_util_dim: int = 128
    attr_dim: int = 16
    epochs: int = 60
    batch: int = 256
    lr: float = 1e-3
    train_noise_max: float = 1.0
    train_style_noise_max: float = 1.0
    w_rec: float = 1.0
    w_id: float = 1.0
    w_attr: float = 2.0
    w_swap: float = 0.5
    w_adv: float = 1.0
    same_identity_swap: bool = True                    # ISIC v3 loss term (CelebA v2: False)
    w_same: float = 2.0
    max_pos_weight: float = 25.0                       # rare-class BCE weight cap; <= 1 disables weighting (CelebA v2)
    selection: str = "v3"                              # checkpoint score: "v2" (CelebA) | "v3" (ISIC)
    init_splitter_from: Optional[str] = None           # skip training and load a notebook split_model*.pt (verified, see privacy.import_notebook_splitter)
    # privacy transformation (release)
    privacy_noise_std: float = 0.5
    style_noise_std: float = 0.5
    min_group_size: int = 10
    surrogate_spread: float = 1.0
    sens_noise_std: float = 0.05
    surrogate_candidates: int = 64
    source_sim_quantile: float = 0.3
    memorisation_quantile: float = 0.5
    renorm_condition: bool = True
    feature_batch: int = 32
    seed: int = 42
    device: str = "auto"
    _tuple_fields = ("preserve_columns", "match_columns", "identity_any_columns")

    @classmethod
    def celeba_v2(cls, **overrides) -> "PrivacyConfig":
        """Settings of ``outputs_shown_privacy_preserving_celeba_dino_diffusion_v2``."""
        base = dict(split_input="semantic", z_util_dim=64, train_noise_max=1.25, train_style_noise_max=1.75, same_identity_swap=False,
                    w_same=0.0, max_pos_weight=1.0, selection="v2", privacy_noise_std=0.75, style_noise_std=1.0, match_source="predicted",
                    min_images_per_identity=8)
        base.update(overrides)
        return cls(**base)

    @classmethod
    def isic_v3(cls, **overrides) -> "PrivacyConfig":
        """Settings of ``sdg_isic_solution`` (= the defaults; pass ``identity_any_columns=[target]`` as that notebook did)."""
        return cls(**overrides)

    def validate(self) -> "PrivacyConfig":
        _positive(self, ["z_sens_dim", "z_util_dim", "attr_dim", "epochs", "batch", "surrogate_candidates", "min_group_size", "feature_batch",
                         "image_resolution"])
        if not 0 < self.attr_dim < self.z_util_dim:
            raise ConfigError("attr_dim must satisfy 0 < attr_dim < z_util_dim (the rest of Z_utility is the style channel)")
        if self.min_images_per_identity < 2:
            raise ConfigError("min_images_per_identity must be >= 2: identity learning, the held-out-photo split and the identity "
                              "prototypes need at least two images of every person")
        if self.small_identities not in ("raise", "drop"):
            raise ConfigError("small_identities must be 'raise' or 'drop'")
        if self.split_input not in ("semantic", "semantic+condition") or self.selection not in ("v2", "v3"):
            raise ConfigError("split_input in {'semantic','semantic+condition'}, selection in {'v2','v3'}")
        if self.match_source not in ("labels", "predicted"):
            raise ConfigError("match_source must be 'labels' or 'predicted'")
        for k in ("privacy_noise_std", "style_noise_std", "train_noise_max", "train_style_noise_max", "sens_noise_std", "surrogate_spread",
                  "w_rec", "w_id", "w_attr", "w_swap", "w_adv", "w_same", "lr"):
            if getattr(self, k) < 0:
                raise ConfigError(f"PrivacyConfig.{k} must be >= 0")
        if not 0 < self.val_fraction < 1 or not 0 <= self.source_sim_quantile <= 1 or not 0 <= self.memorisation_quantile <= 1:
            raise ConfigError("val_fraction in (0, 1); source_sim_quantile and memorisation_quantile in [0, 1]")
        if self.preserve_columns is not None and self.match_columns is not None and not set(self.match_columns) <= set(self.preserve_columns):
            raise ConfigError("match_columns must be a subset of preserve_columns")
        return self


# ================================================================================================ privacy + fairness hand-off
@dataclass
class IntegrationConfig(_Serialisable):
    """How the privacy stage hands data to the fairness stage in ``mode="privacy_fairness"`` (see docs/ARCHITECTURE.md)."""
    samples_per_image: int = 1             # anonymised versions of every real train / validation image
    min_label_agreement: float = 0.8       # per (target, sensitive) cell: share of anonymised images whose MEASURED labels equal the source labels
    on_label_mismatch: str = "raise"       # "raise" | "warn"  (warn = continue and record it in the fit report)
    _tuple_fields = ()

    def validate(self) -> "IntegrationConfig":
        if self.samples_per_image < 1 or not 0 <= self.min_label_agreement <= 1 or self.on_label_mismatch not in ("raise", "warn"):
            raise ConfigError("samples_per_image >= 1, min_label_agreement in [0, 1], on_label_mismatch in {'raise','warn'}")
        return self


# ================================================================================================ generation
@dataclass
class GenerationConfig(_Serialisable):
    """What to generate. ``None`` fields take the MODE's default, so nothing is switched on behind your back:

    * composition: "group_balanced" in the fairness modes, "natural" otherwise (composition control is part of the fairness mechanism;
      requesting another composition in mode "none" / "privacy" raises).
    * quality_filter: True in the fairness modes (notebook gates), False in mode "none"; not available for the pretrained-decoder backend.
    """
    num_images: int = 1000
    seed: int = 42
    composition: Optional[str] = None
    custom_proportions: Optional[dict] = None
    # latent-diffusion sampling (fairness notebook values)
    ddim_steps: int = 50
    cfg_scale: float = 2.0
    sample_batch: int = 128
    # quality gates (latent-diffusion backend only)
    quality_filter: Optional[bool] = None
    verify_labels: bool = True
    memorization_gate: bool = True
    memorization_percentile: float = 99.0
    duplicate_gate: bool = True
    duplicate_threshold: float = 0.95
    margin: float = 1.35
    max_topup_rounds: int = 2
    topup_margin: float = 1.25
    shortfall_policy: str = "report"       # report | shrink | raise  (proportions are never silently changed)
    # generate ONLY images of this target class (e.g. the rare class), from sources of that class, with the natural composition
    # within it. Class-conditional sampling, available in every mode; it is not the fairness composition control.
    target_class: Optional[int] = None
    # COUNTERFACTUAL generation (mode "none", latent-diffusion backend only): take the conditioning codes z from sources of
    # ``source_class`` but ask for the label ``target_class`` (e.g. source_class=0, target_class=1: "this good item, with a defect").
    # This REASSIGNS labels: the model is asked for (z, y) combinations it never saw, so keep the label verifier on and measure the result.
    source_class: Optional[int] = None

    def resolved(self, mode: str, backend: str) -> "GenerationConfig":
        """A copy with mode defaults filled in, validated against the mode."""
        fair = mode in ("fairness", "privacy_fairness")
        c = dataclasses.replace(self)
        if c.composition is None:
            c.composition = "natural" if (c.target_class is not None or not fair) else "group_balanced"
        if c.target_class is not None and c.composition != "natural":
            raise ConfigError("target_class selects the sources of one class with their natural composition; it cannot be combined with "
                              f"composition={c.composition!r}. Use custom_proportions for a fairness-mode composition inside one class.")
        if not fair and c.composition != "natural":
            raise ConfigError(f"composition={c.composition!r} is fairness composition control; mode={mode!r} has the fairness mechanism "
                              "disabled and only generates the natural (training) composition. Use mode='fairness' or 'privacy_fairness'.")
        if c.source_class is not None:
            if mode != "none" or backend != "latent_diffusion":
                raise ConfigError("source_class (counterfactual relabelling) is only available in mode='none' with backend='latent_diffusion': "
                                  "the fairness modes never reassign labels, and the pretrained decoder has no label to condition on")
            if c.target_class is None:
                raise ConfigError("source_class needs target_class (the label to ask for)")
        if c.quality_filter is None:
            c.quality_filter = fair
        if c.quality_filter and backend == "pretrained_decoder":
            raise ConfigError("quality_filter=True: the notebook quality gates exist only for the latent-diffusion backend")
        return c.validate()

    def validate(self) -> "GenerationConfig":
        if self.num_images <= 0:
            raise ConfigError("num_images must be > 0")
        if self.composition is not None and self.composition not in COMPOSITIONS:
            raise ConfigError(f"composition must be one of {COMPOSITIONS}, got {self.composition!r}")
        if self.composition == "custom" and not self.custom_proportions:
            raise ConfigError("composition='custom' requires custom_proportions")
        if self.composition not in (None, "custom") and self.custom_proportions:
            raise ConfigError("custom_proportions was given but composition != 'custom'; refusing to ignore it silently")
        if self.source_class not in (None, 0, 1):
            raise ConfigError("source_class must be None, 0 or 1")
        if self.target_class not in (None, 0, 1):
            raise ConfigError("target_class must be None, 0 or 1 (binary target)")
        if self.shortfall_policy not in ("report", "shrink", "raise"):
            raise ConfigError("shortfall_policy must be 'report', 'shrink' or 'raise'")
        for k in ("ddim_steps", "sample_batch"):
            if getattr(self, k) <= 0:
                raise ConfigError(f"{k} must be > 0")
        if self.cfg_scale < 0 or self.margin < 1 or self.topup_margin < 1 or self.max_topup_rounds < 0:
            raise ConfigError("cfg_scale >= 0, margin >= 1, topup_margin >= 1, max_topup_rounds >= 0 required")
        if not 0 < self.memorization_percentile <= 100 or not 0 < self.duplicate_threshold <= 1:
            raise ConfigError("memorization_percentile in (0, 100], duplicate_threshold in (0, 1]")
        return self

    def to_json(self) -> str:
        d = dataclasses.asdict(self)
        if d.get("custom_proportions"):
            d["custom_proportions"] = {str(k): v for k, v in d["custom_proportions"].items()}
        return json.dumps(d, indent=2)
