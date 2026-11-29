"""Configuration objects for :class:`~fairprivsynth.TabularSynthesizer`.

Every setting lives in a small dataclass, grouped by concern, and :class:`SynthConfig` bundles the sections:

=================  ===========================================================================================
section            purpose
=================  ===========================================================================================
``preprocessing``  missing values, column dropping, integer-as-categorical inference (:class:`PreprocessingConfig`)
``model``          generator backend and network size (:class:`ModelConfig`)
``training``       optimiser, loss weights, early stopping, size tiers (:class:`TrainingConfig`)
``fairness``       in-training fairness losses (:class:`FairnessConfig`)
``privacy``        adaptive latent noise (:class:`PrivacyConfig`)
``generation``     samplers, label / sensitive-attribute strategies, post-processing (:class:`GenerationConfig`)
``evaluation``     metrics, downstream models, thresholds, protocols (:class:`EvaluationConfig`)
=================  ===========================================================================================

Fairness and privacy are configured independently; the four operating modes (``none``, ``fairness``, ``privacy``,
``both``) are the four combinations of ``fairness.enabled`` x ``privacy.enabled``. Nothing is global or mutated in
place: :meth:`SynthConfig.with_overrides` and :func:`apply_size_tier` return copies.

The defaults reproduce the method of the original research implementation; deliberate deviations and opt-in fixes are
documented on the individual fields. The complete reference (accepted values, defaults, effects and restrictions)
is ``docs/configuration.md``.
"""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import asdict, dataclass, fields, is_dataclass
from typing import Any

from .exceptions import ConfigError

MODES = ("none", "fairness", "privacy", "both")
SAMPLERS = ("auto", "interpolation", "jitter", "gaussian", "anchor")
LABEL_STRATEGIES = ("auto", "hybrid", "classifier", "anchor")
ANCHOR_STRATEGIES = ("balanced", "proportional")
SENSITIVE_STRATEGIES = ("anchor", "marginal", "uniform", "label_conditional")
GROUP_CALIBRATION = ("none", "manual", "nn_ratio", "val_auc")
NOISE_SHAPES = ("adaptive", "fixed")
BACKENDS = ("vae", "copula")
COPULA_TARGETS = ("gradient_boosting", "copula")
LABEL_REPAIRS = ("none", "proxy")


@dataclass
class PreprocessingConfig:
    """How raw columns are prepared before encoding (fit on the training rows only).

    Attributes:
        mice_max_iter: Iterations of the MICE (``IterativeImputer``) model used for numeric columns with missing values.
        high_missing_threshold: A feature column with a larger missing fraction is dropped (and reported). In [0, 1].
        keep_high_missing_columns: Keep such columns anyway (with a missing indicator); useful for sensitivity runs.
        restrict_to_complete_cases: Fit the preprocessor on rows without missing values in the kept columns only.
        integer_categorical_max_unique: ``None`` (default, original behaviour) treats every numeric column as
            continuous. An int ``N`` (>= 2) treats integer-valued numeric columns with at most ``N`` distinct values
            as categorical. Explicit :class:`~fairprivsynth.DatasetSpec` overrides always win.
    """

    mice_max_iter: int = 15
    high_missing_threshold: float = 0.60
    keep_high_missing_columns: bool = False
    restrict_to_complete_cases: bool = False
    integer_categorical_max_unique: int | None = None


@dataclass
class ModelConfig:
    """Generator backend and network size.

    Attributes:
        backend: ``"vae"`` (default, the FairVAE) or ``"copula"`` (a factor Gaussian copula with a linear
            encoder/decoder). Both share preprocessing, fairness losses, the latent bank with adaptive noise, the
            samplers and the evaluation.
        copula_factors: Copula only. Number of latent factors (``None`` = full-rank copula); capped at the copula
            dimension.
        copula_smooth_marginals: Copula only. Draw continuous values from a kernel-smoothed marginal instead of the
            empirical quantile function, so decoded values are not restricted to values seen in training.
        copula_target: Copula only. ``"gradient_boosting"`` (default): the copula generates the features and the
            target is drawn from a gradient-boosting model of target | features fit on the training rows.
            ``"copula"``: the target comes from the copula itself.
        hidden_dim: VAE hidden width. Overridden by the size tier when ``training.auto_size`` is True.
        latent_dim: VAE latent dimension. Overridden by the size tier when ``training.auto_size`` is True.
        dropout: VAE dropout rate in [0, 1). Overridden by the "Tiny" size tier.
        use_causal_scm: VAE only. Insert a linear structural-causal layer over the latent space (ablation switch;
            unvalidated).
        decoder_conditions_on_s: Condition the decoder on the one-hot sensitive attribute (VFAE-style). Recommended
            whenever ``generation.sensitive_strategy`` is not ``"anchor"``, so proxy features agree with the sampled
            sensitive value.
    """

    backend: str = "vae"
    copula_factors: int | None = 24
    copula_smooth_marginals: bool = False
    copula_target: str = "gradient_boosting"
    hidden_dim: int = 128
    latent_dim: int = 32
    dropout: float = 0.10
    use_causal_scm: bool = False
    decoder_conditions_on_s: bool = False


@dataclass
class TrainingConfig:
    """Optimisation, loss weights and early stopping (shared by both backends unless noted).

    Attributes:
        epochs: Maximum number of training epochs (overridden by the size tier when ``auto_size`` is True).
        batch_size: Mini-batch size (overridden by the size tier when ``auto_size`` is True).
        lr: AdamW learning rate.
        weight_decay: AdamW weight decay.
        w_recon: Weight of the reconstruction loss.
        w_clf: Weight of the target-prediction loss.
        w_consistency: Weight of the latent consistency term (VAE).
        w_kl: Weight of the KL term (VAE) or of the L2 penalty on the latent code (copula).
        w_scm: Weight of the DAG penalty when ``model.use_causal_scm`` is True.
        max_alpha: Final strength of the gradient-reversal layer (ramped linearly over the first half of training).
        patience: Early-stopping patience in epochs.
        mixed_precision: Use automatic mixed precision; only has an effect on CUDA devices.
        val_fraction: Share of the training rows held out internally for early stopping when no ``val_df`` is
            passed to ``fit``. In [0, 0.5); 0 disables early stopping.
        auto_size: Apply the size tiers of the original method (Tiny < 100 rows, Small < 500, Medium < 3000,
            Large), which override ``model.latent_dim``, ``model.hidden_dim``, ``epochs``, ``batch_size`` and
            ``patience`` (see :func:`apply_size_tier`).
        early_stopping_start_epoch: ``None`` (default, original behaviour): the best-validation checkpoint may come
            from any epoch, including epochs before the fairness terms ramp in. An int ``E`` only considers
            checkpoints from epoch ``E`` on. ``"auto"`` uses the epoch at which the fairness weights reach full
            strength (needs ``fairness.ramp_epochs``).
    """

    epochs: int = 150
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-5
    w_recon: float = 1.0
    w_clf: float = 3.0
    w_consistency: float = 0.25
    w_kl: float = 0.002
    w_scm: float = 0.1
    max_alpha: float = 2.0
    patience: int = 30
    mixed_precision: bool = True
    val_fraction: float = 0.15
    auto_size: bool = True
    early_stopping_start_epoch: Any = None


@dataclass
class FairnessConfig:
    """In-training fairness losses on the latent code: gradient-reversal adversary, conditional MMD and HSIC.

    These losses *encourage* the latent code to be (conditionally) independent of the sensitive attribute; measure
    the effect on the generated data and downstream models with the evaluation. When ``enabled`` is False the three
    terms are not computed and the adversary head is never updated.

    Attributes:
        enabled: Switch the fairness losses on (modes ``fairness`` and ``both``). Requires a sensitive attribute.
        w_adv: Maximum weight of the adversarial (gradient-reversal) loss.
        w_mmd: Maximum weight of the target-conditional MMD between sensitive groups.
        w_hsic: Maximum weight of the HSIC independence penalty.
        strength: Multiplier applied to all three weights (0 switches them off while keeping ``enabled``).
        warmup: Epochs before the weights start to ramp in; ``None`` = ``min(10, epochs // 4)``.
        legacy_mmd_bandwidth: ``True`` restores the original's MMD, which used a separate kernel bandwidth
            for each of its three terms. Default ``False`` uses one pooled bandwidth (a deliberate bug fix).
        ramp_epochs: ``None`` (default, original behaviour): the weights ramp quadratically from the end of warm-up
            to the last epoch, so with early stopping they are often still near 0 in the selected model. An int
            ``R`` makes them reach full strength at epoch ``warmup + R`` and stay there.
    """

    enabled: bool = False
    w_adv: float = 1.0
    w_mmd: float = 2.0
    w_hsic: float = 1.0
    strength: float = 1.0
    warmup: int | None = None
    legacy_mmd_bandwidth: bool = False
    ramp_epochs: int | None = None


@dataclass
class PrivacyConfig:
    """Adaptive latent noise.

    Gaussian noise on every training latent, with a scale derived from the data (local density). Its effect is measured
    by the privacy attacks in the evaluation.

    Attributes:
        enabled: Switch privacy on (modes ``privacy`` and ``both``).
        target_sigma: Adaptive noise: base noise multiplier. ``None`` uses the preset for ``DatasetSpec.name`` if it
            matches one of the original benchmark datasets, otherwise 0.05.
        k: Adaptive noise: neighbourhood size for the local-density estimate (>= 2). ``None`` = preset, else 10.
        group_calibration: Adaptive noise only. Multiply each training latent's noise scale by a per-group factor
            (group = the record's sensitive value). ``"none"`` (default), ``"manual"`` (factors from
            ``group_sigma_multipliers``), ``"nn_ratio"`` or ``"val_auc"`` (factors searched automatically on
            training-side data so that no group is more exposed than the least exposed one).
        noise_shape: ``"adaptive"`` (default, per-record scale) or ``"fixed"`` (every record gets the mean of the
            adaptive scales; an ablation control). ``"fixed"`` cannot be combined
            with ``group_calibration``.
        group_sigma_multipliers: ``{group: multiplier >= 0}`` for ``group_calibration="manual"``; missing groups use 1.
        calibration_grid: Increasing candidate multipliers (all >= 1) searched by automatic group calibration.
    """

    enabled: bool = False
    target_sigma: float | None = None
    k: int | None = None
    group_calibration: str = "none"
    noise_shape: str = "adaptive"
    group_sigma_multipliers: dict | None = None
    calibration_grid: tuple = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0)


@dataclass
class GenerationConfig:
    """How synthetic rows are produced from a fitted model.

    Attributes:
        sampler: Latent sampler. ``"auto"`` (default) picks ``"anchor"`` in privacy-only mode, else
            ``"interpolation"`` (bank < 3000 rows) or ``"jitter"``. ``"interpolation"``: anchor latent
            mixed with a nearby bank latent plus noise. ``"jitter"`` (alias ``"gaussian"``): anchor latent plus
            Gaussian noise. ``"anchor"``: the (noised) anchor latent itself.
        noise_scale: Scale of the latent noise added by the ``interpolation`` and ``jitter`` samplers.
        label_strategy: ``"auto"`` (``classifier`` in privacy-only mode, else ``hybrid``), ``"hybrid"`` (model
            prediction when confident, else the anchor's label), ``"classifier"`` or ``"anchor"``.
        k_neighbors: Neighbours considered by the ``interpolation`` sampler.
        anchor_strategy: ``"balanced"`` (default, original behaviour): equal number of anchors per (target bucket x
            sensitive group) cell, which rebalances labels and groups. ``"proportional"``: anchors proportional to
            each cell's training frequency, which preserves the joint label/group distribution.
        sensitive_strategy: How each synthetic row's sensitive value is chosen. ``"anchor"`` (default): copied from
            the real anchor record. ``"marginal"``: drawn from the training group frequencies. ``"uniform"``: drawn
            uniformly over groups. ``"label_conditional"``: drawn from the training P(s | label). Use the
            non-anchor strategies with ``model.decoder_conditions_on_s=True``.
        enforce_domain: Clip decoded numeric values to the fit-time range and round integer-valued columns.
        restore_missingness: ``False`` (default since 0.5.0): synthetic tables contain no missing values. ``True``
            re-inserts NaN where the decoded missing indicator fires.
        marginal_calibration: Opt-in. Map each decoded numeric feature column onto the training distribution by rank
            (keeps the generator's ordering; equal values are ranked randomly). Integer columns are rounded and other
            columns are rounded to the decimals the training values use. Applied before the label repair.
        label_repair: ``"none"`` (default) or ``"proxy"``: proxy-aware quantile repair of binary labels after
            generation, using a group classifier fit on the training rows. Binary classification only.
        label_repair_strength: Repair strength ``lambda`` >= 0: 0 = no change, 1 = full alignment of the group-wise
            score distributions, > 1 over-corrects.
    """

    sampler: str = "auto"
    noise_scale: float = 0.08
    label_strategy: str = "auto"
    k_neighbors: int = 10
    anchor_strategy: str = "balanced"
    sensitive_strategy: str = "anchor"
    enforce_domain: bool = True
    restore_missingness: bool = False
    marginal_calibration: bool = False
    label_repair: str = "none"
    label_repair_strength: float = 1.0


@dataclass
class EvaluationConfig:
    """Evaluation settings (also used as ``SynthConfig.evaluation``).

    Protocol-independent settings are used by every evaluation; ``test_size`` is only used by
    ``TabularSynthesizer.evaluate_holdout`` and ``n_splits`` / ``stratify`` only by ``evaluate_cv``.

    Attributes:
        classifiers: Downstream models trained for utility and fairness metrics. Any non-empty subset of
            ``("random_forest", "logistic_regression", "gradient_boosting")``.
        primary_classifier: The model whose results become the headline metrics; must be in ``classifiers``.
        positive_label: Favourable class for classification fairness metrics. ``None`` falls back to
            ``DatasetSpec.positive_label``, then to the largest class value.
        privileged_group: Reference group for signed fairness metrics. ``None`` = the group with the highest real
            positive rate.
        min_group_size: Groups with fewer held-out rows are excluded from fairness gaps. ``None`` =
            ``DatasetSpec.min_group_count``.
        n_synthetic: Rows generated for an evaluation when no synthetic table is passed. ``None`` = number of real
            training rows.
        mia_max_samples: Maximum members / non-members used by the membership-inference attack.
        n_bootstrap: Bootstrap resamples for confidence intervals (0 disables them).
        n_estimators: Trees in the random-forest downstream models and attackers.
        utility_includes_sensitive: ``False`` (default): downstream models do not receive the sensitive attribute
            as an input (proxy features still do). ``True`` appends it as a one-hot input for every model.
        ci_level: Confidence level of intervals, in (0, 1).
        include_reference: Report real-data reference values for utility and fairness metrics (the model trained
            on real training rows, or the real held-out table) next to the synthetic values.
        include_legacy_metrics: Also compute the original implementation's metric definitions (regression checks only).
        thresholds: Acceptance thresholds, e.g. ``{"max_mean_ks": 0.25, "min_tstr_score": 0.7}``. Names are listed in
            ``fairprivsynth.evaluation.THRESHOLD_METRICS``; unknown names raise :class:`ConfigError`.
        random_state: Evaluation seed; ``None`` = the synthesizer's seed.
        test_size: Held-out share used by ``evaluate_holdout``, in (0, 1).
        n_splits: Folds used by ``evaluate_cv`` (>= 2).
        stratify: Fold stratification: ``"auto"``, ``"joint"``, ``"target"``, ``"sensitive"`` or ``"none"``
            (``True`` = ``"auto"``, ``False`` = ``"none"``).
        min_valid_fold_fraction: In cross-validation a threshold is only judged when the metric is defined in at
            least this share of folds, in (0, 1].
        explain: Also explain the results (``EvaluationReport.explanations``): SHAP importance of the downstream
            models, proxies of the sensitive attribute and a per-column split of the group gap, the columns that
            drive training records' closeness to the synthetic data, and the fitted copula's structure. Needs the
            optional ``shap`` package (``pip install "fairprivsynth[explain]"``). Not run inside cross-validation
            folds.
        explain_max_rows: Maximum rows explained per model (SHAP cost grows with it), >= 10.
    """

    classifiers: tuple = ("random_forest",)
    primary_classifier: str = "random_forest"
    positive_label: Any = None
    privileged_group: Any = None
    min_group_size: int | None = None
    n_synthetic: int | None = None
    mia_max_samples: int = 2000
    n_bootstrap: int = 200
    n_estimators: int = 100
    utility_includes_sensitive: bool = False
    ci_level: float = 0.95
    include_reference: bool = True
    include_legacy_metrics: bool = False
    thresholds: dict | None = None
    random_state: int | None = None
    test_size: float = 0.2
    n_splits: int = 5
    stratify: Any = "auto"
    min_valid_fold_fraction: float = 1.0
    explain: bool = False
    explain_max_rows: int = 500

    def validate(self) -> EvaluationConfig:
        """Check every option and return ``self``.

        Raises:
            ConfigError: If an option is out of range or unknown (e.g. an unknown classifier or threshold name).
        """
        from .evaluation.utility import CLASSIFIER_NAMES

        bad = [c for c in self.classifiers if c not in CLASSIFIER_NAMES]
        if bad or not self.classifiers:
            raise ConfigError(
                f"evaluation.classifiers must be a non-empty subset of {CLASSIFIER_NAMES}, got {self.classifiers}"
            )
        if self.primary_classifier not in self.classifiers:
            raise ConfigError("evaluation.primary_classifier must be one of evaluation.classifiers")
        if not 0 < self.ci_level < 1:
            raise ConfigError("evaluation.ci_level must be in (0, 1)")
        if not 0 < self.test_size < 1:
            raise ConfigError("evaluation.test_size must be in (0, 1)")
        if self.n_splits < 2:
            raise ConfigError("evaluation.n_splits must be >= 2")
        from .splitting import normalise_stratify

        normalise_stratify(self.stratify)
        if not 0 < self.min_valid_fold_fraction <= 1:
            raise ConfigError("evaluation.min_valid_fold_fraction must be in (0, 1]")
        for nm in ("mia_max_samples", "n_estimators"):
            if getattr(self, nm) < 1:
                raise ConfigError(f"evaluation.{nm} must be >= 1")
        if self.n_bootstrap < 0:
            raise ConfigError("evaluation.n_bootstrap must be >= 0")
        if self.min_group_size is not None and self.min_group_size < 1:
            raise ConfigError("evaluation.min_group_size must be >= 1")
        if self.n_synthetic is not None and self.n_synthetic < 1:
            raise ConfigError("evaluation.n_synthetic must be >= 1")
        if not isinstance(self.explain, bool):
            raise ConfigError("evaluation.explain must be True or False")
        if self.explain_max_rows < 10:
            raise ConfigError("evaluation.explain_max_rows must be >= 10")
        if self.thresholds:
            from .evaluation.thresholds import validate_thresholds

            validate_thresholds(self.thresholds)
        return self


EvalConfig = EvaluationConfig  # backwards-compatible name


_SECTIONS = {
    "preprocessing": PreprocessingConfig,
    "model": ModelConfig,
    "training": TrainingConfig,
    "fairness": FairnessConfig,
    "privacy": PrivacyConfig,
    "generation": GenerationConfig,
    "evaluation": EvaluationConfig,
}


# Options that existed in older releases but never had an effect; accepted (and ignored) when loading old config files.
_DEPRECATED_KEYS = {
    "model": {"acyclicity_penalty"},
    "preprocessing": {"low_missing_threshold"},
}


@dataclass(init=False)
class SynthConfig:
    """Complete, JSON-serialisable configuration of a synthesizer.

    ``SynthConfig(mode="both", random_state=42)`` is the short form. Sections can be passed as objects
    (``training=TrainingConfig(epochs=50)``) or changed afterwards with :meth:`with_overrides`, which returns a copy.

    Args:
        mode: One of ``"none"``, ``"fairness"``, ``"privacy"``, ``"both"``. Sets ``fairness.enabled`` and
            ``privacy.enabled``; it is not stored separately (:attr:`mode` is derived from the two flags).
        random_state: Alias of ``seed``.
        preprocessing: Preprocessing section (default :class:`PreprocessingConfig`).
        model: Model section (default :class:`ModelConfig`).
        training: Training section (default :class:`TrainingConfig`).
        fairness: Fairness section (default :class:`FairnessConfig`).
        privacy: Privacy section (default :class:`PrivacyConfig`).
        generation: Generation section (default :class:`GenerationConfig`).
        evaluation: Evaluation section (default :class:`EvaluationConfig`).
        seed: Seed for Python, NumPy and PyTorch and for every sampler (default 42).
        device: ``"auto"`` (CUDA if available, else CPU), ``"cpu"`` or a torch device string. The copula backend
            always runs on the CPU.

    Section objects passed in are copied, so the caller's objects are never modified.

    Raises:
        ConfigError: If ``mode`` is unknown or ``seed`` and ``random_state`` disagree.

    Example:
        >>> cfg = SynthConfig(mode="fairness", random_state=0).with_overrides(training={"epochs": 50})
        >>> cfg.mode, cfg.training.epochs
        ('fairness', 50)
    """

    preprocessing: PreprocessingConfig
    model: ModelConfig
    training: TrainingConfig
    fairness: FairnessConfig
    privacy: PrivacyConfig
    generation: GenerationConfig
    evaluation: EvaluationConfig
    seed: int
    device: str

    def __init__(
        self,
        mode: str | None = None,
        random_state: int | None = None,
        *,
        preprocessing: PreprocessingConfig | None = None,
        model: ModelConfig | None = None,
        training: TrainingConfig | None = None,
        fairness: FairnessConfig | None = None,
        privacy: PrivacyConfig | None = None,
        generation: GenerationConfig | None = None,
        evaluation: EvaluationConfig | None = None,
        seed: int | None = None,
        device: str = "auto",
    ):
        if random_state is not None and seed is not None and random_state != seed:
            raise ConfigError("pass either seed= or random_state= (they are aliases), not two different values")
        # copies: setting ``mode`` below must never modify a section object owned by the caller
        self.preprocessing = copy.deepcopy(preprocessing) if preprocessing is not None else PreprocessingConfig()
        self.model = copy.deepcopy(model) if model is not None else ModelConfig()
        self.training = copy.deepcopy(training) if training is not None else TrainingConfig()
        self.fairness = copy.deepcopy(fairness) if fairness is not None else FairnessConfig()
        self.privacy = copy.deepcopy(privacy) if privacy is not None else PrivacyConfig()
        self.generation = copy.deepcopy(generation) if generation is not None else GenerationConfig()
        self.evaluation = copy.deepcopy(evaluation) if evaluation is not None else EvaluationConfig()
        self.seed = int(random_state if random_state is not None else (42 if seed is None else seed))
        self.device = device
        if mode is not None:
            if mode not in MODES:
                raise ConfigError(f"mode must be one of {MODES}, got {mode!r}")
            self.fairness.enabled = mode in ("fairness", "both")
            self.privacy.enabled = mode in ("privacy", "both")

    # ------------------------------------------------------------------ modes
    @property
    def random_state(self) -> int:
        """Alias of :attr:`seed`."""
        return self.seed

    @random_state.setter
    def random_state(self, v: int) -> None:
        """Set :attr:`seed`."""
        self.seed = int(v)

    @property
    def mode(self) -> str:
        """Operating mode derived from ``fairness.enabled`` and ``privacy.enabled``."""
        f, p = self.fairness.enabled, self.privacy.enabled
        return "both" if (f and p) else "fairness" if f else "privacy" if p else "none"

    @classmethod
    def from_mode(cls, mode: str, **overrides) -> SynthConfig:
        """Build a config for one of ``none|fairness|privacy|both`` with optional overrides.

        Args:
            mode: Operating mode.
            **overrides: Section overrides as nested dicts, e.g. ``training={"epochs": 20}``, or top-level values
                such as ``seed=1``.

        Returns:
            A new :class:`SynthConfig`.

        Raises:
            ConfigError: If the mode or an override name is unknown.
        """
        if mode not in MODES:
            raise ConfigError(f"mode must be one of {MODES}, got {mode!r}")
        return cls(mode=mode).with_overrides(**overrides)

    @classmethod
    def legacy_compat(cls, mode: str = "both", seed: int = 42) -> SynthConfig:
        """Settings that reproduce the original research implementation's numerics as closely as possible.

        Uses the original's loss weights and size tiers (the defaults), its per-term MMD bandwidth, no clipping or
        rounding of decoded numeric columns, no NaN re-insertion, and adds the original's own metric definitions to
        reports. The original validation-on-the-test-fold defect is deliberately *not* reproducible (it would leak
        held-out data). Intended for regression checks against results published with the original, not for new work.

        Args:
            mode: Operating mode.
            seed: Seed.

        Returns:
            A new :class:`SynthConfig`.
        """
        return cls.from_mode(
            mode,
            seed=seed,
            fairness={"legacy_mmd_bandwidth": True},
            generation={"enforce_domain": False, "restore_missingness": False},
            evaluation={"include_legacy_metrics": True},
        )

    def with_overrides(self, **overrides) -> SynthConfig:
        """Return a copy with some settings changed (``self`` is not modified).

        Args:
            **overrides: ``section={"option": value, ...}`` dicts (only the listed options change), whole section
                objects (``training=TrainingConfig(...)``), or top-level values: ``mode``, ``seed`` /
                ``random_state`` and ``device``.

        Returns:
            A new :class:`SynthConfig`. It is not validated; call :meth:`validate` (the synthesizer does).

        Raises:
            ConfigError: If a section or option name is unknown, or ``mode`` is invalid.

        Example:
            >>> SynthConfig().with_overrides(mode="privacy", privacy={"target_sigma": 0.2}).privacy.target_sigma
            0.2
        """
        cfg = copy.deepcopy(self)
        known = {f.name for f in fields(cfg)}
        for key, val in overrides.items():
            if key == "mode":
                if val not in MODES:
                    raise ConfigError(f"mode must be one of {MODES}, got {val!r}")
                cfg.fairness.enabled, cfg.privacy.enabled = val in ("fairness", "both"), val in ("privacy", "both")
                continue
            if key == "random_state":
                key = "seed"
            if key not in known:
                valid = sorted(known | {"mode", "random_state"})
                raise ConfigError(f"unknown config section {key!r}; valid names: {valid}")
            cur = getattr(cfg, key)
            if is_dataclass(cur) and isinstance(val, dict):
                options = {f.name for f in fields(cur)}
                for k2, v2 in val.items():
                    if k2 not in options:
                        raise ConfigError(f"unknown option {key}.{k2}; valid options: {sorted(options)}")
                    setattr(cur, k2, v2)
            else:
                setattr(cfg, key, val)
        return cfg

    def validate(self) -> SynthConfig:
        """Check every option and every combination of options, and return ``self``.

        Raises:
            ConfigError: With a message naming the offending option, e.g. an out-of-range value, an unknown choice,
                or an unsupported combination such as the SCM layer with the copula backend.
        """
        p, f, g, m, t, pp = self.privacy, self.fairness, self.generation, self.model, self.training, self.preprocessing
        if m.backend not in BACKENDS:
            raise ConfigError(f"model.backend must be one of {BACKENDS}, got {m.backend!r}")
        if m.copula_factors is not None and (
            isinstance(m.copula_factors, bool) or not isinstance(m.copula_factors, int) or m.copula_factors < 1
        ):
            raise ConfigError("model.copula_factors must be a positive int or None (full-rank copula)")
        if m.copula_target not in COPULA_TARGETS:
            raise ConfigError(f"model.copula_target must be one of {COPULA_TARGETS}, got {m.copula_target!r}")
        if m.backend == "copula" and m.use_causal_scm:
            raise ConfigError("model.use_causal_scm is a VAE option and cannot be used with the copula backend")
        if g.label_repair not in LABEL_REPAIRS:
            raise ConfigError(f"generation.label_repair must be one of {LABEL_REPAIRS}, got {g.label_repair!r}")
        if g.label_repair_strength is None or g.label_repair_strength < 0:
            raise ConfigError("generation.label_repair_strength must be >= 0")
        if g.sampler not in SAMPLERS:
            raise ConfigError(f"generation.sampler must be one of {SAMPLERS}")
        if g.label_strategy not in LABEL_STRATEGIES:
            raise ConfigError(f"generation.label_strategy must be one of {LABEL_STRATEGIES}")

        # ---- ranges
        def pos(name, v, strict=True):
            if v is None or not (v > 0 if strict else v >= 0):
                raise ConfigError(f"{name} must be {'> 0' if strict else '>= 0'}, got {v!r}")

        pos("model.latent_dim", m.latent_dim)
        pos("model.hidden_dim", m.hidden_dim)
        if not 0 <= m.dropout < 1:
            raise ConfigError(f"model.dropout must be in [0, 1), got {m.dropout}")
        pos("training.epochs", t.epochs)
        pos("training.batch_size", t.batch_size)
        pos("training.lr", t.lr)
        pos("training.patience", t.patience)
        pos("training.weight_decay", t.weight_decay, strict=False)
        for nm in ("w_recon", "w_clf", "w_consistency", "w_kl", "w_scm", "max_alpha"):
            pos(f"training.{nm}", getattr(t, nm), strict=False)
        es = t.early_stopping_start_epoch
        if es == "auto":
            if f.ramp_epochs is None:
                raise ConfigError("training.early_stopping_start_epoch='auto' needs fairness.ramp_epochs")
        elif es is not None and (isinstance(es, bool) or not isinstance(es, int)):
            raise ConfigError("training.early_stopping_start_epoch must be None, an int or 'auto'")
        if isinstance(es, int) and not isinstance(es, bool) and es < 0:
            raise ConfigError(
                "training.early_stopping_start_epoch must be >= 0 (checked against the effective, "
                "size-tiered epoch count at fit time)"
            )
        if not 0 <= t.val_fraction < 0.5:
            raise ConfigError(f"training.val_fraction must be in [0, 0.5), got {t.val_fraction}")
        for nm in ("w_adv", "w_mmd", "w_hsic", "strength"):
            pos(f"fairness.{nm}", getattr(f, nm), strict=False)
        if f.ramp_epochs is not None and f.ramp_epochs < 1:
            raise ConfigError("fairness.ramp_epochs must be >= 1 (or None)")
        if g.sensitive_strategy not in SENSITIVE_STRATEGIES:
            raise ConfigError(f"generation.sensitive_strategy must be one of {SENSITIVE_STRATEGIES}")
        if p.noise_shape not in NOISE_SHAPES:
            raise ConfigError(f"privacy.noise_shape must be one of {NOISE_SHAPES}, got {p.noise_shape!r}")
        if p.noise_shape == "fixed" and p.group_calibration != "none":
            raise ConfigError("privacy.noise_shape='fixed' cannot be combined with group_calibration")
        if p.group_calibration not in GROUP_CALIBRATION:
            raise ConfigError(f"privacy.group_calibration must be one of {GROUP_CALIBRATION}")
        if p.group_calibration != "none":
            if not p.enabled:
                raise ConfigError(
                    "privacy.group_calibration needs privacy.enabled=True (it scales the latent noise per group)"
                )
            if p.group_calibration == "manual" and not p.group_sigma_multipliers:
                raise ConfigError("privacy.group_calibration='manual' needs privacy.group_sigma_multipliers")
            grid = list(p.calibration_grid)
            if not grid or any(v < 1 for v in grid) or grid != sorted(grid):
                raise ConfigError("privacy.calibration_grid must be a non-empty increasing sequence of values >= 1")
        if p.group_sigma_multipliers and any(float(v) < 0 for v in p.group_sigma_multipliers.values()):
            raise ConfigError("privacy.group_sigma_multipliers must be >= 0")
        if g.anchor_strategy not in ANCHOR_STRATEGIES:
            raise ConfigError(f"generation.anchor_strategy must be one of {ANCHOR_STRATEGIES}")
        if f.warmup is not None and f.warmup < 0:
            raise ConfigError("fairness.warmup must be >= 0")
        if p.target_sigma is not None:
            pos("privacy.target_sigma", p.target_sigma, strict=False)
        if p.k is not None and p.k < 2:
            raise ConfigError("privacy.k must be >= 2")
        pos("generation.noise_scale", g.noise_scale, strict=False)
        if g.k_neighbors < 1:
            raise ConfigError("generation.k_neighbors must be >= 1")
        if not 0 <= pp.high_missing_threshold <= 1:
            raise ConfigError("preprocessing.high_missing_threshold must be in [0, 1]")
        if pp.mice_max_iter < 1:
            raise ConfigError("preprocessing.mice_max_iter must be >= 1")
        if pp.integer_categorical_max_unique is not None and pp.integer_categorical_max_unique < 2:
            raise ConfigError("preprocessing.integer_categorical_max_unique must be >= 2 (or None)")
        self.evaluation.validate()
        return self

    # ---------------------------------------------------------- serialisation
    def to_dict(self) -> dict:
        """JSON-serialisable dict of every setting (plus the derived ``mode``, for information)."""
        d = asdict(self)
        d["evaluation"]["classifiers"] = list(d["evaluation"]["classifiers"])
        d["mode"] = self.mode  # informational; recomputed from the flags on load
        return d

    @classmethod
    def from_dict(cls, d: dict, strict: bool = True) -> SynthConfig:
        """Rebuild a config from :meth:`to_dict` output.

        The stored ``mode`` is ignored (it is derived from the flags). Options that older releases accepted but never
        used are dropped silently; any other unknown name raises.

        Args:
            d: A :meth:`to_dict` dict.
            strict: ``False`` drops unknown options inside known sections with a logged warning instead of raising.
                Used when loading saved models, whose configuration may name options that a later release renamed
                or removed.

        Raises:
            ConfigError: If a section name is unknown, or (with ``strict=True``) an option name is unknown.
        """
        d = copy.deepcopy(d)
        d.pop("mode", None)
        unknown_top = set(d) - {f_.name for f_ in fields(cls)}
        if unknown_top:
            raise ConfigError(f"unknown config section(s) {sorted(unknown_top)}")
        kwargs: dict = {}
        for f_ in fields(cls):
            if f_.name not in d:
                continue
            val = d[f_.name]
            sub = _SECTIONS.get(f_.name)
            if sub is not None:
                val = {k: v for k, v in val.items() if k not in _DEPRECATED_KEYS.get(f_.name, ())}
                if f_.name == "evaluation" and "classifiers" in val:
                    val = dict(val, classifiers=tuple(val["classifiers"]))
                if f_.name == "privacy" and "calibration_grid" in val:
                    val = dict(val, calibration_grid=tuple(val["calibration_grid"]))
                unknown = set(val) - {x.name for x in fields(sub)}
                if unknown and strict:
                    raise ConfigError(f"unknown option(s) {sorted(unknown)} in config section {f_.name!r}")
                if unknown:
                    logging.getLogger("fairprivsynth.config").warning(
                        "ignoring option(s) %s in config section %r: not known to this release (probably written by "
                        "another version); remove them from the configuration to silence this warning",
                        sorted(unknown),
                        f_.name,
                    )
                    val = {k: v for k, v in val.items() if k not in unknown}
                kwargs[f_.name] = sub(**val)
            else:
                kwargs[f_.name] = val
        return cls(**kwargs)

    def save_json(self, path: str) -> None:
        """Write :meth:`to_dict` to ``path`` as indented JSON."""
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load_json(cls, path: str, strict: bool = True) -> SynthConfig:
        """Read a config written by :meth:`save_json` (or a hand-written JSON file with the same structure).

        ``strict`` is passed to :meth:`from_dict`.
        """
        with open(path) as fh:
            return cls.from_dict(json.load(fh), strict=strict)


# --------------------------------------------------------------------------- size tiers
def apply_size_tier(cfg: SynthConfig, n_rows: int) -> tuple[SynthConfig, str]:
    """Apply the size tiers of the original method and return ``(config_copy, tier_name)``.

    When ``cfg.training.auto_size`` is True the tier overrides the network size and training length:

    ======== ========== =========== ========== ====== ======== ===================================
    tier     rows       latent_dim  hidden_dim epochs patience other
    ======== ========== =========== ========== ====== ======== ===================================
    Tiny     < 100      10          48         350    60       batch 4-16, dropout 0.3, wd 1e-3
    Small    < 500      12          48         350    60       batch 16
    Medium   < 3000     24          96         220    45       batch 64
    Large    >= 3000    32          128        150    35       batch 128
    ======== ========== =========== ========== ====== ======== ===================================

    With ``auto_size`` False the copy is returned unchanged with tier ``"custom"``. ``cfg`` is never modified.

    Args:
        cfg: Configuration to tier.
        n_rows: Number of training rows.

    Returns:
        ``(tiered_copy, tier_name)``.
    """
    cfg = copy.deepcopy(cfg)
    if not cfg.training.auto_size:
        return cfg, "custom"
    m, t = cfg.model, cfg.training
    if n_rows < 100:
        tier = "Tiny"
        m.latent_dim, m.hidden_dim, m.dropout = 10, 48, 0.30
        t.batch_size, t.epochs, t.patience, t.weight_decay = max(4, min(16, n_rows // 4)), 350, 60, 1e-3
    elif n_rows < 500:
        tier = "Small"
        m.latent_dim, m.hidden_dim = 12, 48
        t.batch_size, t.epochs, t.patience = 16, 350, 60
    elif n_rows < 3000:
        tier = "Medium"
        m.latent_dim, m.hidden_dim = 24, 96
        t.batch_size, t.epochs, t.patience = 64, 220, 45
    else:
        tier = "Large"
        m.latent_dim, m.hidden_dim = 32, 128
        t.batch_size, t.epochs, t.patience = 128, 150, 35
    return cfg, tier
