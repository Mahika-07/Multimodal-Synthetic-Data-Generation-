"""The main entry point: :class:`TabularSynthesizer` (backward-compatible alias :class:`FairPrivSynthesizer`).

>>> syn = TabularSynthesizer(DatasetSpec(label="target", sensitive="sex"), SynthConfig(mode="both", random_state=42))
>>> syn.fit(df, holdout_size=0.2)            # 20% of df is reserved and never touched by fitting
>>> synthetic = syn.sample(n=1000)
>>> report = syn.evaluate(original=df, synthetic=synthetic)   # uses the reserved rows as held-out data
>>> cv = syn.evaluate_cv(df, n_splits=5)                      # independent models, one per fold

What ``evaluate`` compares against (also written into every report under ``protocol``):

* ``evaluate(original=df)`` -- the rows of ``df`` that were used by ``fit`` (training + internal validation rows,
  matched as a multiset of exact rows) are removed; the REMAINING rows are the held-out reference.  If nothing
  remains (``fit`` used all of ``df``) a :class:`LeakageError` explains the alternatives.  This is an honest
  held-out evaluation only if ``df`` contains no rows that duplicate training rows by coincidence; use
  ``holdout=`` when you manage the split yourself.
* ``evaluate(holdout=test_df)`` -- ``test_df`` is taken as given (caller guarantees it is disjoint from the
  fitting data; overlap is measured and warned about).
* ``evaluate()`` -- uses the rows reserved by ``fit(df, holdout_size=...)``.
* Training rows (privacy *members*, TRTR data) are always the rows the model was actually trained on, kept in
  memory; after :meth:`load` they are gone unless passed via ``train=``.
"""

from __future__ import annotations

import copy
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from . import __version__
from .config import EvaluationConfig, SynthConfig, apply_size_tier
from .evaluation.cv import CVReport
from .evaluation.report import EvaluationReport
from .evaluation.runner import evaluate_synthetic
from .exceptions import ConfigError, LeakageError, NotFittedError, UnsupportedDataError
from .fairness.repair import ProxyLabelRepair
from .generation import LatentBank, build_latent_bank, resolve_generation, sample_from_bank
from .models.target_model import ChainedTargetModel
from .models.vae import FairVAE
from .preprocessing import AdaptivePreprocessor
from .profiling import DatasetProfile
from .schema import ExclusionReport, prepare_frame
from .spec import DatasetSpec
from .training import train_fair_copula, train_fair_vae
from .utils import (
    dumps,
    environment_info,
    get_logger,
    resolve_device,
    resolve_positive_label,
    row_keys,
    seed_everything,
)

log = get_logger("synthesizer")


def subtract_rows(original: pd.DataFrame, seen: pd.DataFrame, cols: list) -> tuple:
    """Multiset difference of exact rows: remove from ``original`` as many copies of each row as occur in ``seen``.

    Returns:
        ``(remaining_rows, n_removed)``.
    """
    remaining = pd.Series(row_keys(seen, cols)).value_counts().to_dict()
    keep = []
    for k in row_keys(original, cols):
        if remaining.get(k, 0) > 0:
            remaining[k] -= 1
            keep.append(False)
        else:
            keep.append(True)
    keep = np.asarray(keep, dtype=bool)
    return original.loc[keep].reset_index(drop=True), int((~keep).sum())


class TabularSynthesizer:
    """Fairness- and privacy-aware synthesizer for one tabular dataset.

    The generator is a FairVAE (``model.backend="vae"``, default) or a factor Gaussian copula
    (``model.backend="copula"``); preprocessing, fairness losses, privacy noise, sampling and evaluation are shared.

    Args:
        spec: Column roles and optional type overrides.
        config: Full configuration. Mutually exclusive with ``mode``.
        mode: Shortcut for ``SynthConfig.from_mode(mode)``: ``"none"`` (default), ``"fairness"``, ``"privacy"`` or
            ``"both"``.
        **overrides: Section overrides applied on top of ``config`` / ``mode``, e.g. ``training={"epochs": 50}``.

    Raises:
        ConfigError: If the configuration is invalid, both ``config`` and ``mode`` are given, ``spec`` is not a
            :class:`DatasetSpec`, or fairness is enabled without a sensitive attribute.

    Important methods: :meth:`fit`, :meth:`sample`, :meth:`evaluate`, :meth:`evaluate_holdout`,
    :meth:`evaluate_cv`, :meth:`save`, :meth:`load`, :meth:`with_privacy_noise`, :meth:`with_generation`.

    Attributes:
        spec: The dataset specification.
        config: The configuration as given by the user (validated).
        effective_config: The configuration actually used after size tiering (set by :meth:`fit`).
        history: Training history (losses per epoch, selected epoch, fairness activity, timings).
        fit_info: Row counts, split information and other facts about the last :meth:`fit`.
        exclusions: Rows and columns that were dropped, and why.

    Example:
        >>> from fairprivsynth import DatasetSpec, SynthConfig, TabularSynthesizer
        >>> from fairprivsynth.datasets import SAMPLE_SPEC, make_sample_dataset
        >>> df = make_sample_dataset(400, seed=0)
        >>> syn = TabularSynthesizer(SAMPLE_SPEC, SynthConfig(mode="both", random_state=0),
        ...                          training={"epochs": 5, "auto_size": False})
        >>> synthetic = syn.fit(df, holdout_size=0.2).sample(n=100)
        >>> list(synthetic.columns) == list(df.columns)
        True
    """

    def __init__(self, spec: DatasetSpec, config: SynthConfig | None = None, mode: str | None = None, **overrides):
        if not isinstance(spec, DatasetSpec):
            raise ConfigError("spec must be a DatasetSpec")
        if config is not None and mode is not None:
            raise ConfigError("pass either config= or mode=, not both")
        self.spec = spec
        self.config = (
            config.with_overrides(**overrides)
            if config is not None
            else SynthConfig.from_mode(mode or "none", **overrides)
        )
        self.config.validate()
        if self.config.fairness.enabled and not spec.has_sensitive:
            raise ConfigError(
                "fairness mode needs DatasetSpec.sensitive: the fairness losses act on the sensitive "
                "attribute. Use mode='none' or 'privacy' for data without one."
            )
        self._rspec = spec.resolved()
        self.model = self.prep = self.bank = self.profile = self.label_repair = None
        self.target_model = None  # copula backend: chained gradient-boosting target (see models/target_model)
        self.history: dict = {}
        self.artifacts: dict = {}
        self.effective_config: SynthConfig | None = None
        self.tier: str | None = None
        self.exclusions: ExclusionReport | None = None
        self.fit_info: dict = {}
        self._train_df = self._fit_rows = self._holdout_df = self._s_train = self._val_df = None
        self._device = None

    # ------------------------------------------------------------------ properties
    @property
    def mode(self) -> str:
        """Operating mode of the configuration (``none``, ``fairness``, ``privacy`` or ``both``)."""
        return self.config.mode

    @property
    def is_fitted(self) -> bool:
        """True after a successful :meth:`fit` (or :meth:`load`)."""
        return self.model is not None

    def _check(self):
        if not self.is_fitted:
            raise NotFittedError("call fit() first")

    def get_config(self, effective: bool = False) -> dict:
        """Return the configuration as a dict, together with the dataset spec.

        Args:
            effective: ``False`` returns the user configuration. ``True`` returns the configuration actually used
                after size tiering and the resolved sampler / label strategy (requires :meth:`fit`).

        Returns:
            Dict with keys ``spec``, ``config``, ``mode``, ``size_tier`` and ``generation``.
        """
        if effective:
            self._check()
        cfg = self.effective_config if effective else self.config
        return {
            "spec": self.spec.to_dict(),
            "config": cfg.to_dict(),
            "mode": self.mode,
            "size_tier": self.tier,
            "generation": resolve_generation(cfg, 0 if self.bank is None else len(self.bank.z)) if effective else None,
        }

    # ------------------------------------------------------------------ fit
    def fit(
        self, df: pd.DataFrame, val_df: pd.DataFrame | None = None, holdout_size: float = 0.0
    ) -> TabularSynthesizer:
        """Fit preprocessing and the generator (FairVAE or copula, see ``model.backend``) on ``df``.

        Everything that is learned (preprocessing statistics, model, latent bank, label models) uses the training
        rows only. ``df`` is not modified.

        Args:
            df: Training table. Rows with a missing label or sensitive value are dropped and reported in
                :attr:`exclusions`.
            val_df: Optional validation rows for early stopping. By default ``training.val_fraction`` of the training
                rows is split off internally.
            holdout_size: Fraction of ``df`` in [0, 1) reserved, stratified, as held-out evaluation data that is
                never used for fitting; :meth:`evaluate` without arguments then uses it.

        Returns:
            ``self``, fitted.

        Raises:
            UnsupportedDataError: If the table contains unsupported column types or too few rows/usable columns.
            SpecError: If the spec names columns that are not in ``df``.
            ConfigError: If ``holdout_size`` is out of range or the configuration does not fit the data (e.g. label
                repair on a non-binary label).
        """
        if not 0 <= holdout_size < 1:
            raise ConfigError(f"holdout_size must be in [0, 1), got {holdout_size!r}")
        cfg = self.config.validate()
        seed, rspec = cfg.seed, self._rspec
        seed_everything(seed)
        copula = cfg.model.backend == "copula"
        device = torch.device("cpu") if copula else resolve_device(cfg.device)  # the copula is linear: CPU
        t_start = time.time()
        log.info(
            "[%s] fit started: %d input rows x %d columns, mode=%s, backend=%s, privacy=%s, seed=%d, device=%s",
            rspec.name, len(df), df.shape[1], cfg.mode, cfg.model.backend,
            "adaptive latent noise" if cfg.privacy.enabled else "off", seed, device,
        )  # fmt: skip
        data, excl = prepare_frame(df, self.spec)
        holdout = None
        if holdout_size:
            from .splitting import holdout_split

            ttype = DatasetProfile(data, rspec, cfg.preprocessing, diagnostics=False).target_type
            tr, te, hinfo = holdout_split(data, rspec, ttype, holdout_size, seed, cfg.evaluation.stratify)
            data, holdout = data.iloc[tr].reset_index(drop=True), data.iloc[te].reset_index(drop=True)
            self.fit_info["holdout"] = hinfo
            log.info("[%s] reserved %d held-out rows (%s); they are never used for fitting", rspec.name,
                     len(holdout), hinfo.get("strategy"))  # fmt: skip
        fit_rows = data
        val = None
        if val_df is not None:
            val = prepare_frame(val_df, self.spec)[0]
            fit_rows = pd.concat([data, val], ignore_index=True)
        elif cfg.training.val_fraction > 0 and len(data) >= 50:
            lab = data[rspec.label]
            strat = lab if (lab.nunique() <= 20 and lab.value_counts().min() >= 2 and lab.nunique() > 1) else None
            data, val = train_test_split(data, test_size=cfg.training.val_fraction, random_state=seed, stratify=strat)
            data, val = data.reset_index(drop=True), val.reset_index(drop=True)
        self.fit_info.update(
            n_input=excl.n_rows_in,
            n_used=excl.n_rows_used,
            n_train=len(data),
            n_validation=0 if val is None else len(val),
            n_holdout=0 if holdout is None else len(holdout),
            validation_source="val_df"
            if val_df is not None
            else ("internal split of the training rows" if val is not None else "none (no early stopping)"),
        )

        self.profile = DatasetProfile(data, rspec, cfg.preprocessing)
        for c in self.profile.dropped_columns:
            excl.columns_dropped[c] = (
                f"{100 * self.profile.missing_frac[c]:.0f}% missing > "
                f"preprocessing.high_missing_threshold={cfg.preprocessing.high_missing_threshold}"
            )
        self.exclusions = excl
        for c, why in excl.columns_dropped.items():
            log.warning("[%s] column %r dropped: %s. It is not modelled and will not appear in the synthetic data; "
                        "raise preprocessing.high_missing_threshold to keep it", rspec.name, c, why)  # fmt: skip
        if excl.constant_columns:
            log.info("[%s] constant columns kept as they are: %s", rspec.name, excl.constant_columns)
        eff, self.tier = apply_size_tier(cfg, len(data))
        self.effective_config = eff
        self.prep = AdaptivePreprocessor(self.profile, seed).fit(data)
        if self.prep.input_dim == 0:
            raise UnsupportedDataError(
                f"no usable feature columns remain after preprocessing (dropped: {excl.columns_dropped})"
            )
        x, y, s = self.prep.transform_all(data)
        log.info(
            "[%s] training started: %s backend, up to %d epochs (batch size %d), %s; size tier %s, encoded width %d; "
            "training rows=%d, validation rows=%d (%s), target=%s",
            rspec.name, cfg.model.backend, eff.training.epochs, eff.training.batch_size,
            (f"up to {eff.model.copula_factors} factors" if eff.model.copula_factors else "full-rank copula")
            if copula else f"latent_dim={eff.model.latent_dim}",
            self.tier, self.prep.input_dim, len(data), 0 if val is None else len(val),
            self.fit_info["validation_source"], "none" if rspec.label_is_dummy else self.prep.target_type,
        )  # fmt: skip

        xv = yv = sv = None
        if val is not None and len(val):
            xv, yv, sv = self.prep.transform_all(val)
        if copula:
            self.model, self.history = train_fair_copula(
                x, y, s, xv, yv, sv, self.prep, eff, seed, has_target=not rspec.label_is_dummy
            )
        else:
            self.model, self.history = train_fair_vae(x, y, s, xv, yv, sv, self.prep, eff, seed, device)
        self.bank, self.artifacts = build_latent_bank(
            self.model,
            self._bank_input(x, y),
            y,
            s,
            eff,
            rspec.name,
            seed,
            device,
            prep=self.prep,
            train_df=data,
            val_df=val,
        )
        gc = (self.bank.noise_params or {}).get("group_calibration")
        if gc:
            self.fit_info["group_calibration"] = gc
        self.fit_info["backend"] = cfg.model.backend
        self.target_model = None
        if copula and eff.model.copula_target == "gradient_boosting" and not rspec.label_is_dummy:
            # fit on the TRAINING rows only; applied to every sampled table before the optional label repair
            self.target_model = ChainedTargetModel(seed).fit(self.prep, data)
            self.fit_info["copula_target"] = self.target_model.info
        self.label_repair = None
        if eff.generation.label_repair == "proxy":
            # the group predictor is fit on the TRAINING rows only; it is applied to every sampled table
            self.label_repair = ProxyLabelRepair(eff.generation.label_repair_strength, seed).fit(self.prep, data)
            self.fit_info["label_repair_positive"] = str(self._positive_label(data))
        self._device = device
        self._train_df, self._s_train, self._fit_rows, self._holdout_df = data, s, fit_rows, holdout
        self._val_df = val
        self._log_fit_summary(time.time() - t_start)
        return self

    def _log_fit_summary(self, seconds: float) -> None:
        """Log what the fit produced, warning about conditions that weaken the configured mechanisms."""
        name, h = self._rspec.name, self.history
        best, stopped, secs = h.get("best_epoch"), h.get("early_stopped_at"), h.get("seconds")
        log.info(
            "[%s] training finished: %s epochs run%s; kept the model from epoch %s%s%s",
            name, h.get("epochs_run"), f" (early stop after epoch {stopped + 1})" if stopped is not None else "",
            "?" if best is None else best + 1,
            f" (validation loss {h['best_val_loss']:.4g})" if h.get("best_val_loss") is not None else "",
            f"; training took {secs:.1f} s" if secs is not None else "",
        )  # fmt: skip
        act = h.get("fairness_activity") or {}
        if act.get("status") in ("inactive", "partial"):
            ab = act.get("best_epoch")
            log.warning(
                "[%s] fairness losses are %s in the kept model (epoch %s, %.0f%% of the configured strength): the "
                "fairness training had little effect on it. Set fairness.ramp_epochs together with "
                "training.early_stopping_start_epoch='auto' (as the vae / copula presets do)",
                name, act["status"].upper(), "?" if ab is None else ab + 1, 100 * (act.get("share") or 0.0),
            )  # fmt: skip
        if self.bank is not None:
            if self.bank.privatized:
                p = self.bank.noise_params or {}
                log.info("[%s] latent bank of %d records noised once (adaptive latent noise, target_sigma=%s, k=%s)",
                         name, len(self.bank.z), p.get("target_sigma"),
                         p.get("k"))  # fmt: skip
            else:
                log.info("[%s] latent bank of %d records built (not noised)", name, len(self.bank.z))
        if self.target_model is not None:
            log.info("[%s] chained gradient-boosting target fitted: %s", name, self.target_model.info)
        if self.label_repair is not None:
            log.info("[%s] proxy label repair fitted (strength %s)", name, self.label_repair.strength)
        log.info("[%s] fit finished in %.1f s", name, seconds)

    def _bank_input(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Matrix the model encodes into the latent bank: the copula's joint latent covers [features, target]."""
        if getattr(self.model, "has_target", False):
            return np.column_stack([x, np.asarray(y, dtype=np.float32)]).astype(np.float32)
        return x

    # ------------------------------------------------------------------ sample
    def _positive_label(self, ref_df: pd.DataFrame | None = None):
        """Favourable class used by the label repair (evaluation.positive_label -> spec.positive_label -> largest)."""
        pref = self.config.evaluation.positive_label
        pref = pref if pref is not None else self.spec.positive_label
        values = ref_df[self._rspec.label] if ref_df is not None else self.prep.label_categories
        return resolve_positive_label(values, pref)

    def _sample_internal(self, n: int, seed: int) -> pd.DataFrame:
        cfg = self.effective_config
        device = self._device or resolve_device(cfg.device)
        if self.bank is None:
            raise NotFittedError("this model was saved without its latent bank; re-save with include_bank=True")
        out = sample_from_bank(self.model, self.prep, self.bank, n, seed, cfg, device)
        if self.target_model is not None:
            out = self.target_model.apply(self.prep, out, seed)
        if self.label_repair is not None:
            pos = str(self.fit_info.get("label_repair_positive", self._positive_label()))
            out, info = self.label_repair.apply(self.prep, out, self.prep.label_categories.index(pos), seed)
            self.fit_info["last_label_repair"] = info
        return out

    def sample(self, n: int | None = None, seed: int | None = None) -> pd.DataFrame:
        """Generate synthetic rows with the fitted schema, column order and value types.

        Args:
            n: Number of rows (default: the number of training rows).
            seed: Sampling seed (default ``config.seed + 1000``). The same seed gives identical rows on CPU.

        Returns:
            A new DataFrame with the columns of the training data (minus columns dropped for missingness).

        Raises:
            NotFittedError: Before :meth:`fit`, or if the model was saved without its latent bank.
            ConfigError: If ``n < 1``.
        """
        self._check()
        seed = self.effective_config.seed + 1000 if seed is None else int(seed)
        if n is None:
            n = len(self._train_df) if self._train_df is not None else self.fit_info.get("n_train") or 1000
        if int(n) < 1:
            raise ConfigError("n must be >= 1")
        log.debug("[%s] sampling %d rows with seed %d (%s)", self._rspec.name, int(n), seed,
                  resolve_generation(self.effective_config, 0 if self.bank is None else len(self.bank.z), int(n)))  # fmt: skip
        t0 = time.time()
        out = self._sample_internal(int(n), seed)
        info = self.fit_info.get("last_label_repair")
        if info and self.label_repair is not None:
            log.debug("[%s] label repair changed %.1f%% of labels", self._rspec.name, 100 * info["flipped_share"])
        log.info("[%s] generated %d synthetic rows in %.1f s", self._rspec.name, len(out), time.time() - t0)
        return out.drop(columns=self._rspec.sentinel_columns(), errors="ignore")

    # ------------------------------------------------------------------ evaluate
    def _resolve_holdout(self, original, holdout) -> tuple:
        if original is not None and holdout is not None:
            raise ConfigError("pass either original= or holdout=, not both")
        if holdout is not None:
            return prepare_frame(holdout, self.spec, min_rows=5)[0], {
                "name": "provided_holdout",
                "description": "held-out real data supplied by the caller (holdout=); "
                "disjointness from the fitting data is the caller's responsibility and is checked below",
            }
        if original is None:
            if self._holdout_df is None:
                raise LeakageError(
                    "no held-out data: call fit(df, holdout_size=0.2) or pass holdout=/original=, or use "
                    "evaluate_holdout(df) / evaluate_cv(df)"
                )
            return self._holdout_df, {
                "name": "fit_holdout",
                "description": "rows reserved by fit(holdout_size=...) and never used for fitting",
                "split": self.fit_info.get("holdout"),
            }
        orig = prepare_frame(original, self.spec, min_rows=1)[0]
        if self._fit_rows is None:
            log.warning(
                "evaluate(original=...) on a loaded model: the fitting rows are unknown, so `original` is used as "
                "held-out data without a disjointness check; pass holdout=<rows never used for fitting> instead"
            )
            return orig, {
                "name": "provided_original_unverified",
                "description": "model loaded from disk: fitting rows unknown, so `original` is used as held-out data "
                "WITHOUT a disjointness check",
            }
        cols = [c for c in self.spec_columns() if c in orig.columns]
        rest, n_removed = subtract_rows(orig, self._fit_rows, cols)
        if len(rest) < 10:
            raise LeakageError(
                f"`original` has {len(orig)} rows, {n_removed} of which were used to fit this model; only {len(rest)} "
                "held-out rows remain, so an evaluation against `original` would be in-sample. Options: "
                "fit(df, holdout_size=0.2) then evaluate(original=df); evaluate(holdout=<unseen data>); "
                "evaluate_holdout(df); or evaluate_cv(df)."
            )
        return rest, {
            "name": "original_minus_fit_rows",
            "description": f"`original` minus the {n_removed} rows used by fit (multiset of exact rows); "
            f"{len(rest)} remaining rows are the held-out reference",
            "n_original": len(orig),
            "n_removed_as_fit_rows": n_removed,
            "split": self.fit_info.get("holdout"),
        }

    def spec_columns(self) -> list:
        """Columns of the generated table (the fitted output columns without internal sentinel columns)."""
        return [c for c in (self.prep.output_columns if self.prep else []) if c not in self._rspec.sentinel_columns()]

    def evaluate(
        self,
        original: pd.DataFrame | None = None,
        synthetic: pd.DataFrame | None = None,
        config: EvaluationConfig | None = None,
        *,
        holdout: pd.DataFrame | None = None,
        train: pd.DataFrame | None = None,
        n_samples: int | None = None,
        seed: int | None = None,
        classifiers=None,
        test_df=None,
        train_df=None,
        synth_df=None,
        noise_levels=None,
        _protocol: dict | None = None,
    ) -> EvaluationReport:
        """Evaluate synthetic data against held-out real data.

        Which real rows are used as the held-out reference (always recorded in ``report.protocol``):

        * ``evaluate()``: the rows reserved by ``fit(df, holdout_size=...)``.
        * ``evaluate(original=df)``: the rows of ``df`` that were *not* used by :meth:`fit` (exact-row multiset
          difference). Raises :class:`LeakageError` if fewer than 10 rows remain.
        * ``evaluate(holdout=test_df)``: ``test_df`` as given; overlap with the training rows is measured and warned
          about.

        Args:
            original: The full table that ``fit`` was called on (see above).
            synthetic: Synthetic table to evaluate. Default: a fresh sample of ``n_samples`` rows.
            config: Evaluation settings (default: ``config.evaluation``), e.g. thresholds.
            holdout: Held-out real rows supplied by the caller.
            train: Real training rows used as privacy members and for the real-data reference model. Defaults to
                the rows the model was trained on (kept in memory; not available after :meth:`load`).
            n_samples: Rows to sample when ``synthetic`` is not given (default ``config.n_synthetic`` or the number
                of training rows).
            seed: Evaluation seed (default ``config.random_state`` or the synthesizer's seed).
            classifiers: Override ``config.classifiers`` for this call.
            test_df: Deprecated alias of ``holdout``.
            train_df: Deprecated alias of ``train``.
            synth_df: Deprecated alias of ``synthetic``.
            noise_levels: Also run the privacy-noise trade-off at these ``target_sigma`` levels (e.g.
                ``[0, 0.1, 0.5, 1]``; ``True`` = :data:`~fairprivsynth.evaluation.tradeoff.DEFAULT_NOISE_LEVELS`):
                the latent bank is re-noised at each level without retraining and evaluated on the same held-out
                rows (see :func:`~fairprivsynth.evaluation.tradeoff.noise_tradeoff`). Adds
                ``report.noise_tradeoff`` and a figure. Costs one extra evaluation per level; skipped with a reason
                for models loaded from disk.

        Returns:
            An :class:`~fairprivsynth.EvaluationReport`.

        Raises:
            NotFittedError: Before :meth:`fit`.
            LeakageError: If no honest held-out data is available.
            ConfigError: If both ``original`` and ``holdout`` are given or the evaluation config is invalid.
            UnsupportedDataError: If ``synthetic`` lacks columns of the fitted schema.
        """
        self._check()
        holdout = holdout if holdout is not None else test_df
        train = train if train is not None else train_df
        synthetic = synthetic if synthetic is not None else synth_df
        ec = config or self.config.evaluation
        ec = copy.deepcopy(ec).validate()
        seed = (ec.random_state if ec.random_state is not None else self.config.seed) if seed is None else int(seed)
        test, protocol = self._resolve_holdout(original, holdout)
        if _protocol:
            protocol = {**protocol, **_protocol}
        t_eval = time.time()
        log.info("[%s] evaluation started: protocol=%s, %d held-out rows, %d bootstrap resamples",
                 self._rspec.name, protocol.get("name"), len(test), ec.n_bootstrap)  # fmt: skip
        tr = prepare_frame(train, self.spec, min_rows=5)[0] if train is not None else self._train_df
        if synthetic is None:
            n = n_samples or ec.n_synthetic or (len(tr) if tr is not None else None)
            synth = self._sample_internal(int(n or 1000), seed + 1000)
            protocol["synthetic_source"] = f"sampled by evaluate() with seed {seed + 1000}"
        else:
            missing = [c for c in self.spec_columns() if c not in synthetic.columns]
            if missing:
                raise UnsupportedDataError(f"synthetic data lacks columns {missing}")
            synth = prepare_frame(synthetic, self.spec, min_rows=1)[0]
            protocol["synthetic_source"] = "supplied by the caller"
        s_train = self._s_train if (tr is self._train_df) else None
        rep = evaluate_synthetic(
            self.prep,
            synth,
            test,
            self._rspec,
            self.effective_config,
            tr,
            self.artifacts or None if tr is self._train_df else None,
            seed,
            s_train,
            classifiers,
            extra_meta={
                "tier": self.tier,
                "bank_privatized": None if self.bank is None else self.bank.privatized,
                "training_history": {k: v for k, v in self.history.items() if k not in ("train_loss", "val_loss")},
            },
            eval_cfg=ec,
            protocol=protocol,
        )
        self._attach_context(rep, ec)
        if ec.explain:
            from .evaluation.explain import explain_evaluation

            log.info("[%s] explaining the results (SHAP)", self._rspec.name)
            rep.explanations = explain_evaluation(rep, self, synth, test, tr, ec, seed)
            if rep.explanations.get("status") != "computed":
                log.warning("[%s] explanations skipped: %s", self._rspec.name, rep.explanations.get("reason"))
        overlap = rep.meta.get("holdout_rows_also_in_train_fraction")
        if overlap is not None and overlap > 0.2:
            log.warning(
                "[%s] %.0f%% of the held-out rows also appear in the training rows: utility and privacy results are "
                "optimistic because the model has seen these rows. Remove duplicate rows or evaluate on rows that "
                "were never used for fitting", self._rspec.name, 100 * overlap,
            )  # fmt: skip
        log.info(
            "[%s] evaluation finished in %.1f s: acceptance %s, %d warning(s)%s", self._rspec.name,
            time.time() - t_eval, rep.acceptance_overall, len(rep.warnings),
            " (see report.warnings)" if rep.warnings else "",
        )  # fmt: skip
        for w in rep.warnings:
            if "also appear in train" in w:  # already logged as a warning above
                continue
            if "never seen in training" in w:  # the message lists category values: keep them out of the log
                w = w.split(":")[0] + ": values not logged, see report.warnings"
            log.debug("[%s] report warning: %s", self._rspec.name, w)
        if noise_levels is not None and noise_levels is not False:
            rep.noise_tradeoff = self._noise_tradeoff_section(
                noise_levels, ec, seed, original=original, holdout=holdout, train=train,
                n_samples=n_samples or len(synth), classifiers=classifiers, _protocol=_protocol,
            )  # fmt: skip
        if protocol.get("name") == "provided_original_unverified":
            rep.warnings.append(
                "held-out rows were not checked against the fitting rows (model loaded from disk, "
                "evaluate(original=)): if `original` contains training rows, every metric is in-sample; "
                "use evaluate(holdout=...)"
            )
        return rep

    def _noise_tradeoff_section(self, noise_levels, ec, seed, **evaluate_kwargs) -> dict:
        """Run :func:`~fairprivsynth.evaluation.tradeoff.noise_tradeoff` for :meth:`evaluate`; never raises."""
        from .evaluation.tradeoff import DEFAULT_NOISE_LEVELS, noise_tradeoff

        levels = DEFAULT_NOISE_LEVELS if noise_levels is True else noise_levels
        if self._train_df is None:
            reason = "the training rows are not in memory (model loaded from disk); refit to run the sweep"
        else:
            return noise_tradeoff(self, levels, config=ec, seed=seed, **evaluate_kwargs).to_dict()
        log.warning("[%s] privacy-noise trade-off skipped: %s", self._rspec.name, reason)
        return {"skipped": reason}

    def _attach_context(self, rep, ec) -> None:
        rep.meta["mode"] = self.mode
        rep.dataset = {
            "schema": self.schema_summary(),
            "exclusions": self.exclusions.to_dict() if self.exclusions else {},
            "profile_summary": self.profile.summary() if self.profile else None,
            "profile_diagnostics": self.profile.diagnostics if self.profile else None,
        }
        rep.configuration = {
            "spec": self.spec.to_dict(),
            "user": self.config.to_dict(),
            "effective": self.effective_config.to_dict(),
            "evaluation": copy.deepcopy(ec).__dict__,
            "resolved_generation": resolve_generation(
                self.effective_config, 0 if self.bank is None else len(self.bank.z)
            ),
            "training_history": {k: v for k, v in self.history.items() if k not in ("train_loss", "val_loss")},
        }
        rep.reproducibility = {
            "package_version": __version__,
            "seed": self.config.seed,
            "evaluation_seed": rep.meta.get("seed"),
            "fit_info": self.fit_info,
            "environment": environment_info(self._device),
            "determinism": "CPU runs with the same seed, data and versions are reproducible; CUDA runs "
            "are seeded but not guaranteed bit-identical",
        }

    def schema_summary(self) -> dict:
        """Describe each fitted column: role, kind, missing fraction and notes (ranges, categories, ...).

        Returns:
            ``{column: {"role", "kind", "missing_frac", ...}}``; dropped columns appear with role ``"excluded"``.
        """
        if self.prep is None:
            return {}
        out = {}
        sent = set(self._rspec.sentinel_columns())
        for c in self.prep.output_columns:
            if c in sent:
                continue
            if c == self._rspec.label:
                out[c] = {"role": "label", "kind": f"target ({self.prep.target_type})", "missing_frac": 0.0}
            elif c == self._rspec.sensitive:
                out[c] = {
                    "role": "sensitive",
                    "kind": "categorical",
                    "missing_frac": 0.0,
                    "note": f"groups {self.prep.sensitive_categories}",
                }
            else:
                plan = self.profile.column_plans[c]
                note = []
                if c in self.prep.integer_cols:
                    note.append("integer-valued")
                if c in self.prep.numeric_ranges:
                    lo, hi = self.prep.numeric_ranges[c]
                    note.append(f"range [{lo:g}, {hi:g}]")
                if plan.kind == "categorical":
                    note.append(f"{len(self.prep.categorical_maps[c])} categories")
                if plan.kind == "ordinal":
                    note.append("levels " + str(list(self.prep.ordinal_maps[c])[:8]))
                if plan.tier == "keep_with_indicator":
                    note.append("missing-indicator")
                out[c] = {
                    "role": "feature",
                    "kind": plan.kind,
                    "missing_frac": plan.missing_frac,
                    "dtype": self.prep.column_dtypes.get(c),
                    "note": ", ".join(note),
                }
        for c, why in (self.exclusions.columns_dropped if self.exclusions else {}).items():
            out[c] = {"role": "excluded", "kind": None, "missing_frac": None, "note": why}
        return out

    def evaluate_holdout(
        self,
        df: pd.DataFrame,
        config: EvaluationConfig | None = None,
        test_size: float | None = None,
        random_state: int | None = None,
        noise_levels=None,
    ) -> EvaluationReport:
        """Fit a fresh model on a stratified training split of ``df`` and evaluate it on the held-out split.

        ``self`` is not modified (a clone with the same spec and configuration is fitted).

        Args:
            df: Full table.
            config: Evaluation settings (default ``config.evaluation``).
            test_size: Held-out share (default ``config.evaluation.test_size`` = 0.2).
            random_state: Split, model and evaluation seed (default: evaluation or synthesizer seed).
            noise_levels: Also run the privacy-noise trade-off (see :meth:`evaluate`).

        Returns:
            An :class:`~fairprivsynth.EvaluationReport` whose ``protocol`` records the split.
        """
        from .splitting import holdout_split

        ec = copy.deepcopy(config or self.config.evaluation).validate()
        seed = (
            random_state
            if random_state is not None
            else (ec.random_state if ec.random_state is not None else self.config.seed)
        )
        ts = test_size if test_size is not None else ec.test_size
        data, _ = prepare_frame(df, self.spec)
        ttype = DatasetProfile(data, self._rspec, self.config.preprocessing, diagnostics=False).target_type
        tr, te, info = holdout_split(data, self._rspec, ttype, ts, seed, ec.stratify)
        syn = self.clone(seed=seed).fit(data.iloc[tr].drop(columns=self._rspec.sentinel_columns()))
        rep = syn.evaluate(
            holdout=data.iloc[te].drop(columns=self._rspec.sentinel_columns()),
            config=ec,
            seed=seed,
            noise_levels=noise_levels,
            _protocol={
                "name": "holdout",
                "description": f"single stratified split ({ts:g} held out); a fresh model was fit on the training part",
                "split": info,
            },
        )
        return rep

    def evaluate_cv(
        self,
        df: pd.DataFrame,
        n_splits: int | None = None,
        random_state: int | None = None,
        config: EvaluationConfig | None = None,
        stratify=None,
        progress: bool = False,
    ) -> CVReport:
        """K-fold cross-validation of the whole procedure.

        For each fold an independent model (same spec and configuration, seed ``random_state + fold``) is fit on
        that fold's training rows only, including preprocessing, size tiering and early stopping, and evaluated on
        the fold's held-out rows. ``self`` is not modified. A final model fit on all data is not covered by this
        evaluation.

        Args:
            df: Full table.
            n_splits: Number of folds (default ``config.evaluation.n_splits`` = 5).
            random_state: Base seed (default: evaluation or synthesizer seed).
            config: Evaluation settings (default ``config.evaluation``).
            stratify: ``"auto"``, ``"joint"``, ``"target"``, ``"sensitive"`` or ``"none"`` (default from config).
            progress: Print one line per finished fold.

        Returns:
            A :class:`~fairprivsynth.CVReport` with per-fold metrics, aggregates and threshold checks.
        """
        from .evaluation.cv import run_cross_validation

        return run_cross_validation(
            self, df, n_splits=n_splits, random_state=random_state, config=config, stratify=stratify, progress=progress
        )

    def clone(self, seed: int | None = None) -> TabularSynthesizer:
        """Return an unfitted copy with the same spec and configuration, optionally with a different seed."""
        cfg = self.config if seed is None else self.config.with_overrides(seed=int(seed))
        return type(self)(copy.deepcopy(self.spec), cfg)

    # ------------------------------------------------------------------ persistence
    def save(self, path: str, include_bank: bool = True) -> None:
        """Save the fitted synthesizer to a directory (created if needed).

        Writes ``config.json``, ``effective_config.json``, ``meta.json``, the model (``model.pt`` for the VAE,
        ``copula_model.joblib`` for the copula), ``preprocessor.joblib``, optional ``label_repair.joblib`` /
        ``copula_target.joblib`` and the latent bank ``bank.npz``. The training rows themselves are not saved.

        Warning:
            Saved artifacts are derived from the training data. The latent bank stores one latent code per training
            record together with that record's real label and sensitive value (noised latents when the adaptive
            latent noise is on; the labels and sensitive values are still real). The preprocessor stores category
            lists, numeric ranges and quantiles; the copula stores the empirical marginals (sorted training values);
            the label-repair and chained-target models are fit on training rows. Treat a saved model directory like
            the training data. Joblib files are pickles: only load directories you trust.

        Args:
            path: Target directory.
            include_bank: Save the latent bank (needed to :meth:`sample` after :meth:`load`).

        Raises:
            NotFittedError: Before :meth:`fit`.
        """
        self._check()
        os.makedirs(path, exist_ok=True)
        log.info("[%s] saving model to %s (latent bank: %s)", self._rspec.name, path,
                 "yes" if (self.bank is not None and include_bank) else "no")  # fmt: skip
        self.config.save_json(os.path.join(path, "config.json"))
        self.effective_config.save_json(os.path.join(path, "effective_config.json"))
        if self.effective_config.model.backend == "copula":
            joblib.dump(self.model, os.path.join(path, "copula_model.joblib"))  # marginals are numpy step functions
        else:
            torch.save(
                {"state_dict": self.model.state_dict(), "init_kwargs": self.model.init_kwargs},
                os.path.join(path, "model.pt"),
            )
        joblib.dump(self.prep, os.path.join(path, "preprocessor.joblib"))
        if self.label_repair is not None:
            joblib.dump(self.label_repair, os.path.join(path, "label_repair.joblib"))
        if self.target_model is not None:
            joblib.dump(self.target_model, os.path.join(path, "copula_target.joblib"))
        bank_saved = False
        if self.bank is not None and include_bank:
            np.savez(os.path.join(path, "bank.npz"), z=self.bank.z, y=self.bank.y, s=self.bank.s)
            bank_saved = True
            if not self.bank.privatized:
                log.warning(
                    "[%s] saving an UNPRIVATISED latent bank: it encodes training records (latents, labels, "
                    "sensitive values), so treat the model folder like the training data. Fit with privacy enabled "
                    "or save with include_bank=False before sharing it", self._rspec.name,
                )  # fmt: skip
        meta = {
            "version": __version__,
            "spec": self.spec.to_dict(),
            "tier": self.tier,
            "mode": self.mode,
            "bank_saved": bank_saved,
            "bank_privatized": None if self.bank is None else self.bank.privatized,
            "bank_noise_params": None if self.bank is None else self.bank.noise_params,
            "fit_info": self.fit_info,
            "exclusions": self.exclusions.to_dict() if self.exclusions else None,
            "history": {k: v for k, v in self.history.items() if k not in ("train_loss", "val_loss")},
            "environment": environment_info(self._device),
        }
        with open(os.path.join(path, "meta.json"), "w") as fh:
            fh.write(dumps(meta))
        log.info("[%s] model saved to %s", self._rspec.name, path)

    @classmethod
    def load(cls, path: str) -> TabularSynthesizer:
        """Load a synthesizer written by :meth:`save`.

        Warning:
            This unpickles joblib files, which can execute arbitrary code. Only load directories you trust.

        The training rows are not part of a saved model, so after loading, :meth:`evaluate` needs ``holdout=`` (and
        ``train=`` for the privacy attacks and real-data reference), and :meth:`with_privacy_noise` is unavailable.

        Args:
            path: Directory written by :meth:`save`.

        Returns:
            A fitted :class:`TabularSynthesizer`.

        Raises:
            FileNotFoundError: If ``path`` is not a saved model directory.
            UnsupportedDataError: If the model was trained with a privacy mechanism this release does not support.
        """
        meta_path = os.path.join(path, "meta.json")
        if not os.path.isfile(meta_path):
            raise FileNotFoundError(
                f"{path!r} is not a saved FairPrivSynth model directory (no meta.json); create one with "
                "TabularSynthesizer.save(path)"
            )
        with open(meta_path) as fh:
            meta = json.load(fh)
        if meta.get("version") != __version__:
            log.warning(
                "model saved with fairprivsynth %s, loaded with %s: sampling may differ from the original run. "
                "To reproduce it exactly, install fairprivsynth %s or refit the model with this version",
                meta.get("version"), __version__, meta.get("version"),
            )  # fmt: skip
        spec = DatasetSpec.from_dict(meta["spec"])
        with open(os.path.join(path, "effective_config.json")) as fh:
            mechanism = (json.load(fh).get("privacy") or {}).get("mechanism", "adaptive_latent_noise")
        if mechanism != "adaptive_latent_noise":
            raise UnsupportedDataError(
                f"{path} was trained with the privacy mechanism {mechanism!r}, which this release does not support; "
                "refit the model with this release"
            )
        obj = cls(spec, SynthConfig.load_json(os.path.join(path, "config.json"), strict=False))
        obj.effective_config = SynthConfig.load_json(os.path.join(path, "effective_config.json"), strict=False)
        if obj.effective_config.model.backend == "copula":
            obj.model = joblib.load(os.path.join(path, "copula_model.joblib"))
            obj._device = torch.device("cpu")
        else:
            ck = torch.load(os.path.join(path, "model.pt"), map_location="cpu", weights_only=True)
            obj.model = FairVAE(**ck["init_kwargs"])
            obj.model.load_state_dict(ck["state_dict"])
            obj._device = resolve_device(obj.effective_config.device)
        obj.model.eval()
        obj.model.to(obj._device)
        rp = os.path.join(path, "label_repair.joblib")
        obj.label_repair = joblib.load(rp) if os.path.exists(rp) else None
        tp = os.path.join(path, "copula_target.joblib")
        obj.target_model = joblib.load(tp) if os.path.exists(tp) else None
        obj.prep = joblib.load(os.path.join(path, "preprocessor.joblib"))
        obj.profile = obj.prep.profile
        obj.tier = meta["tier"]
        obj.fit_info = meta.get("fit_info") or {}
        obj.history = meta.get("history") or {}
        if meta.get("exclusions"):
            obj.exclusions = ExclusionReport(**meta["exclusions"])
        bp = os.path.join(path, "bank.npz")
        if os.path.exists(bp):
            z = np.load(bp)
            obj.bank = LatentBank(z["z"], z["y"], z["s"], bool(meta["bank_privatized"]), meta.get("bank_noise_params"))
        log.info("[%s] loaded model from %s (backend=%s, mode=%s, latent bank: %s)", spec.name, path,
                 obj.effective_config.model.backend, obj.mode, "yes" if obj.bank is not None else "no")  # fmt: skip
        return obj

    # ------------------------------------------------------------------ cheap re-noising
    def with_privacy_noise(
        self, target_sigma: float | None = None, k: int | None = None, **privacy_overrides
    ) -> TabularSynthesizer:
        """Return a new synthesizer that shares this model's weights but has a re-noised latent bank.

        The training latents are re-encoded and noised with the empirical adaptive latent-noise mechanism, without
        retraining. Useful for sweeping the noise level.

        Args:
            target_sigma: Noise multiplier (``None`` = dataset preset or 0.05).
            k: Neighbourhood size for the local-density estimate (``None`` = preset or 10).
            **privacy_overrides: Further ``privacy`` options, e.g. ``group_calibration`` or ``noise_shape``.

        Returns:
            A new :class:`TabularSynthesizer`; ``self`` is unchanged.

        Raises:
            NotFittedError: Before :meth:`fit`, or after :meth:`load` (the training rows are not saved).
        """
        self._check()
        if self._train_df is None:
            raise NotFittedError("training rows are not in memory (loaded model); refit to re-noise")
        v = copy.copy(self)
        log.info("[%s] re-noising the latent bank: target_sigma=%s, k=%s %s", self._rspec.name, target_sigma, k,
                 privacy_overrides or "")  # fmt: skip
        ov = {
            "privacy": {
                "enabled": True,
                "target_sigma": target_sigma,
                "k": k,
                **privacy_overrides,
            }
        }
        v.config = self.config.with_overrides(**ov).validate()
        v.effective_config = self.effective_config.with_overrides(**ov).validate()
        x, y, s = self.prep.transform_all(self._train_df)
        v.bank, v.artifacts = build_latent_bank(
            self.model,
            self._bank_input(x, y),
            y,
            s,
            v.effective_config,
            self._rspec.name,
            self.config.seed,
            self._device,
            prep=self.prep,
            train_df=self._train_df,
            val_df=self._val_df,
        )
        v.fit_info = dict(self.fit_info)
        gc = (v.bank.noise_params or {}).get("group_calibration")
        v.fit_info.pop("group_calibration", None)
        if gc:
            v.fit_info["group_calibration"] = gc
        return v

    def with_generation(self, **generation_overrides) -> TabularSynthesizer:
        """Return a new synthesizer that shares this model and latent bank but uses different ``generation`` settings.

        No retraining. Settings that need a different model (e.g. ``model.decoder_conditions_on_s``) must be set
        before :meth:`fit`.

        Args:
            **generation_overrides: ``generation`` options, e.g. ``sensitive_strategy="marginal"``.

        Returns:
            A new :class:`TabularSynthesizer`; ``self`` is unchanged.

        Raises:
            ConfigError: If an option is invalid.
            NotFittedError: Before :meth:`fit`, or when enabling ``label_repair`` after :meth:`load`.
        """
        self._check()
        v = copy.copy(self)
        v.config = self.config.with_overrides(generation=generation_overrides).validate()
        v.effective_config = self.effective_config.with_overrides(generation=generation_overrides).validate()
        v.fit_info = dict(self.fit_info)
        g = v.effective_config.generation
        if g.label_repair == "none":
            v.label_repair = None
        elif self.label_repair is not None:  # reuse the fitted group predictor, possibly a new strength
            v.label_repair = copy.copy(self.label_repair)
            v.label_repair.strength = float(g.label_repair_strength)
        else:
            if self._train_df is None:
                raise NotFittedError("label_repair needs the training rows (not available after load); refit")
            v.label_repair = ProxyLabelRepair(g.label_repair_strength, self.config.seed).fit(self.prep, self._train_df)
            v.fit_info["label_repair_positive"] = str(self._positive_label(self._train_df))
        return v


FairPrivSynthesizer = TabularSynthesizer  # backwards-compatible name
