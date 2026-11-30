"""``FairSyntheticGenerator``: one entry point, four explicitly selected modes.

    mode               what runs                                                              generator
    "none"             no protection                                                          backend="latent_diffusion" (lambda = 0 encoder + trained
                                                                                              latent diffusion) or "pretrained_decoder" (frozen decoder fed
                                                                                              the REAL image embedding: the notebooks' ORACLE row)
    "privacy"          latent identity anonymisation (privacy notebooks)                      frozen pretrained decoder
    "fairness"         Variant D: cMMD + EO encoder, composition control, quality gates      trained latent diffusion
    "privacy_fairness" privacy at the data boundary, then the unchanged fairness pipeline     both, in that order (docs/ARCHITECTURE.md)
                       trained ONLY on anonymised images

``mode`` has no default: protections are never switched on or off for you. Configs of a disabled mechanism are rejected, not ignored.
"""
from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from .composition import make_plan
from .config import (BACKENDS, MODES, DatasetConfig, FairnessConfig, GenerationConfig, IntegrationConfig, LatentConfig, PrivacyConfig)
from .data import ImageDataset, assert_disjoint, split_dataset
from .generation import LinearProbe, draw_sources
from .latent import LatentGenerator, _clean
from .utils import ConfigError, DataValidationError, FairSynthError, logger, resolve_device

PRIVACY_WITHOUT_IDENTITY = (
    "The privacy mechanism needs an identity / subject column with >= 2 images per subject. Without it the following CANNOT be done: "
    "learning the identity code Z_sensitive (CosFace identity head), the adversarial removal of identity from Z_utility, the Gaussian "
    "model of training identities from which new identities are sampled, both similarity guards (source guard and memorisation guard), "
    "and every identity-based evaluation (verification / rank-k re-identification, linkage, source re-identification of released images, "
    "subject-level memorisation). Only image-level nearest-neighbour memorisation checks would remain, which is not this method. "
    "Set DatasetConfig(identity_column=...) or use mode='none' / 'fairness'.")


@dataclass
class FitReport:
    """What fit did, per stage, plus every compatibility check and warning. It selects nothing."""
    mode: str
    backend: str
    data: dict
    stages: Dict[str, Any] = field(default_factory=dict)
    compatibility: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        st = {k: (v.to_dict() if hasattr(v, "to_dict") else v) for k, v in self.stages.items()}
        return _clean({"mode": self.mode, "backend": self.backend, "data": self.data, "stages": st, "compatibility": self.compatibility,
                       "warnings": self.warnings})

    def summary(self) -> str:
        lines = [f"mode={self.mode} backend={self.backend} data={self.data.get('splits')}"]
        for k, v in self.stages.items():
            if hasattr(v, "summary"):
                lines.append(f"[{k}]\n{v.summary()}")
            elif isinstance(v, dict):
                keep = {kk: vv for kk, vv in v.items() if kk not in ("history",)}
                lines.append(f"[{k}] {keep}")
        if self.compatibility:
            lines.append(f"[compatibility] {self.compatibility}")
        lines += [f"WARNING: {w}" for w in self.warnings]
        return "\n".join(lines)


@dataclass
class DecoderGenerationReport:
    """Generation report of the pretrained-decoder backends (mode 'none' / 'privacy'): natural-composition quota, guard statistics.
    ``audit_map`` links every output to its real source and MUST NOT be released with the images (it is the re-identification key)."""
    plan: Any
    quota: np.ndarray
    achieved: np.ndarray
    guards: Optional[pd.DataFrame]
    audit_map: pd.DataFrame
    notes: List[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return bool((self.achieved >= self.quota).all())

    def to_dict(self) -> dict:
        """Everything except the audit map (keep that confidential)."""
        return _clean({"plan": self.plan.to_dict(), "quota": self.quota, "achieved": self.achieved, "complete": self.complete,
                       "guards_per_cell": None if self.guards is None else self.guards.reset_index().to_dict("records"), "notes": self.notes})

    def summary(self) -> str:
        return (f"composition=natural quota={self.quota.tolist()} achieved={self.achieved.tolist()}\n"
                + ("" if self.guards is None else self.guards.round(3).to_string()) + "".join(f"\nNOTE: {n}" for n in self.notes))


class FairSyntheticGenerator:
    """Synthetic image generation with explicitly selected protections. See the module docstring and README."""

    def __init__(self, mode: str, dataset=None, *, backend: Optional[str] = None, latent: Optional[LatentConfig] = None,
                 fairness: Optional[FairnessConfig] = None, privacy: Optional[PrivacyConfig] = None,
                 integration: Optional[IntegrationConfig] = None, extractor=None, semantic_encoder=None, decoder=None,
                 label_auditor: Optional[Callable] = None, checkpoint_dir: Optional[str] = None, output_dir: Optional[str] = None,
                 device: str = "auto"):
        if mode not in MODES:
            raise ConfigError(f"mode must be one of {MODES} (there is no default: choose the protections explicitly), got {mode!r}")
        self.mode = mode
        self.backend = self._resolve_backend(mode, backend)
        uses_latent = self.backend == "latent_diffusion" or mode == "privacy_fairness"
        uses_privacy = mode in ("privacy", "privacy_fairness")
        uses_fair = mode in ("fairness", "privacy_fairness")
        uses_decoder = self.backend == "pretrained_decoder" or uses_privacy
        self._reject_unused(mode, latent=(latent, uses_latent), fairness=(fairness, uses_fair), privacy=(privacy, uses_privacy),
                            integration=(integration, mode == "privacy_fairness"), extractor=(extractor, uses_latent),
                            semantic_encoder=(semantic_encoder, uses_privacy), decoder=(decoder, uses_decoder),
                            label_auditor=(label_auditor, mode == "privacy_fairness"))
        self.defaults_used: List[str] = []

        def default(obj, cls, name):
            if obj is None:
                self.defaults_used.append(f"{name} = {cls.__name__}() (notebook defaults, not tuned for your data)")
                return cls()
            return obj
        self.latent_config = default(latent, LatentConfig, "latent") if uses_latent else None
        self.fairness_config = default(fairness, FairnessConfig, "fairness").validate() if uses_fair else None
        self.privacy_config = default(privacy, PrivacyConfig, "privacy").validate() if uses_privacy else None
        self.integration_config = default(integration, IntegrationConfig, "integration").validate() if mode == "privacy_fairness" else None
        if self.latent_config is not None:  # against the supplied extractor (or provisionally the SD-VAE's x8; re-checked in fit)
            self.latent_config.validate(extractor.latent_downsample if extractor is not None else 8)
        if isinstance(dataset, DatasetConfig):
            dataset.validate()
        elif dataset is not None and not isinstance(dataset, ImageDataset):
            raise ConfigError("dataset must be a DatasetConfig, an ImageDataset or None (then pass data to fit)")
        self.dataset = dataset
        self.extractor, self.semantic_encoder, self.decoder = extractor, semantic_encoder, decoder
        self.label_auditor = label_auditor
        self.checkpoint_dir, self.output_dir, self.device_str = checkpoint_dir, output_dir, device
        self.device: Optional[torch.device] = None
        self.latent: Optional[LatentGenerator] = None
        self.privacy = None
        self.decoder_bank: Optional[dict] = None
        self.anon_audit: Optional[pd.DataFrame] = None
        self.splits: Dict[str, ImageDataset] = {}
        self.fit_report: Optional[FitReport] = None
        self.last_report = None
        self.data_info: dict = {}

    # ------------------------------------------------------------------ construction checks
    @staticmethod
    def _resolve_backend(mode: str, backend: Optional[str]) -> str:
        if backend is not None and backend not in BACKENDS:
            raise ConfigError(f"backend must be one of {BACKENDS}, got {backend!r}")
        if mode == "none":
            if backend is None:
                raise ConfigError("mode='none' needs an explicit backend: 'latent_diffusion' (train the fairness notebook's latent diffusion "
                                  "without regularisation) or 'pretrained_decoder' (frozen decoder fed real image embeddings)")
            return backend
        fixed = {"fairness": "latent_diffusion", "privacy": "pretrained_decoder", "privacy_fairness": "privacy_then_fairness"}[mode]
        if backend is not None and backend != fixed and not (mode == "privacy_fairness"):
            raise ConfigError(f"mode={mode!r} uses backend {fixed!r}; {backend!r} is not compatible with it")
        if mode == "privacy_fairness" and backend is not None:
            raise ConfigError("mode='privacy_fairness' has a fixed staged architecture (privacy stage -> fairness stage); do not pass backend")
        return fixed

    @staticmethod
    def _reject_unused(mode, **items):
        for name, (val, used) in items.items():
            if val is not None and not used:
                raise ConfigError(f"{name} was given but is not used in mode={mode!r}; refusing to ignore it silently")

    # ------------------------------------------------------------------ data
    def _load_dataset(self) -> ImageDataset:
        if isinstance(self.dataset, ImageDataset):
            return self.dataset
        if self.dataset is None:
            raise ConfigError("no data: pass dataset=DatasetConfig(...) to the constructor or a train ImageDataset to fit()")
        res = self.latent_config.resolution if self.latent_config else (self.privacy_config.image_resolution if self.privacy_config else 256)
        return self.dataset.load(resolution=res)

    def _split(self, full: ImageDataset) -> Tuple[ImageDataset, Optional[ImageDataset], Optional[ImageDataset]]:
        dc = self.dataset if isinstance(self.dataset, DatasetConfig) else DatasetConfig(metadata_path="<in memory>")
        val_f, test_f = dc.validation_fraction, dc.test_fraction
        fr = [1 - val_f - test_f] + [f for f in (val_f, test_f) if f > 0]
        parts = split_dataset(full, fr, seed=dc.split_seed) if len(fr) > 1 else (full,)
        it = iter(parts[1:])
        val = next(it) if val_f > 0 else None
        test = next(it) if test_f > 0 else None
        return parts[0], val, test

    def _check_data(self, train: ImageDataset, warns: List[str]):
        fair = self.mode in ("fairness", "privacy_fairness")
        if fair and len(train.sensitive_columns) != 1:
            raise DataValidationError(f"the fairness method (Variant D) supports exactly ONE binary sensitive attribute; got "
                                      f"{list(train.sensitive_columns)}. Multiple / multi-valued sensitive attributes are not implemented.")
        if self.backend == "latent_diffusion" and not train.has_sensitive:
            warns.append("no sensitive attribute: the generator is conditioned on (z, target) only (s is the constant 0)")
        if self.mode == "none" and self.backend == "latent_diffusion" and len(train.sensitive_columns) > 1:
            warns.append(f"several sensitive columns given; the generator is conditioned on the first ({train.sensitive_columns[0]!r})")
        if self.mode in ("privacy", "privacy_fairness"):
            if train.identity is None:
                raise DataValidationError(PRIVACY_WITHOUT_IDENTITY)

    def _identity_prepare(self, train: ImageDataset, warns: List[str]) -> ImageDataset:
        cfg = self.privacy_config
        counts = train.identity_counts()
        small = counts[counts < cfg.min_images_per_identity]
        if len(small):
            msg = (f"{len(small)} of {len(counts)} training identities have fewer than min_images_per_identity="
                   f"{cfg.min_images_per_identity} images (e.g. {small.index[:3].tolist()})")
            if cfg.small_identities == "raise":
                raise DataValidationError(msg + ". Filter them, lower min_images_per_identity (>= 2), or set PrivacyConfig(small_identities='drop').")
            warns.append(msg + "; dropped (small_identities='drop')")
            keep = ~pd.Series(train.identity).isin(small.index).to_numpy()
            train = train.subset(np.flatnonzero(keep))
        if train.identity_counts().size < 2:
            raise DataValidationError("the privacy mechanism needs at least 2 training identities")
        if cfg.min_images_per_identity < 5:
            warns.append("min_images_per_identity < 5: the notebooks required 5 (ISIC) / 8 (CelebA) photos per identity for identity learning")
        return train

    def _columns(self, ds: ImageDataset):
        cfg = self.privacy_config
        preserve = list(cfg.preserve_columns) if cfg.preserve_columns is not None else [ds.target_column, *ds.sensitive_columns, *ds.attribute_columns]
        match = list(cfg.match_columns) if cfg.match_columns is not None else [c for c in [ds.target_column, *ds.sensitive_columns] if c in preserve]
        unknown = [c for c in preserve + match + list(cfg.identity_any_columns) if c not in ds.label_columns]
        if unknown:
            raise ConfigError(f"privacy columns {unknown} are not label columns of the dataset ({ds.label_columns})")
        if not set(match) <= set(preserve):
            raise ConfigError("match_columns must be a subset of preserve_columns")
        return preserve, match, [c for c in cfg.identity_any_columns]

    # ------------------------------------------------------------------ fit
    def fit(self, train: Optional[ImageDataset] = None, validation_data: Optional[ImageDataset] = None,
            test_data: Optional[ImageDataset] = None) -> FitReport:
        """Fit the selected mode. Without ``train``, the DatasetConfig is loaded and split identity-disjointly into
        train / validation / test (``test`` is held out for :meth:`evaluate` and never touched by fit)."""
        warns: List[str] = list(f"default config used: {d}" for d in self.defaults_used)
        if train is None:
            train, val, test = self._split(self._load_dataset())
            validation_data = validation_data if validation_data is not None else val
            test_data = test_data if test_data is not None else test
        named = {"train": train, **({"validation": validation_data} if validation_data is not None else {}),
                 **({"test": test_data} if test_data is not None else {})}
        if len(named) > 1:
            assert_disjoint(**named)  # images and identities
        self._check_data(train, warns)
        self.device = resolve_device(self.device_str)
        self.splits = named
        self.data_info = {"splits": {k: len(v) for k, v in named.items()}, "label_columns": train.label_columns,
                          "identity": train.identity is not None}
        report = FitReport(self.mode, self.backend, self.data_info, warnings=warns)
        if self.mode in ("none", "fairness") and self.backend == "latent_diffusion":
            self.latent = LatentGenerator(self.latent_config, self.fairness_config, self.extractor)
            report.stages["latent"] = self.latent.fit(train, validation_data)
            self.extractor = self.latent.extractor
        elif self.mode == "none":
            self._fit_decoder_bank(train, report)
        elif self.mode == "privacy":
            train = self._fit_privacy(train, report)
        else:
            self._fit_privacy_fairness(train, validation_data, report)
        if self.latent is not None:
            report.warnings += [f"latent stage: {w}" for w in self.latent.fit_report.warnings]
        self.fit_report = report
        if self.checkpoint_dir:
            self.save(self.checkpoint_dir)
        return report

    def _require_decoder(self):
        if self.decoder is None:
            from .encoders import KandinskyDecoder
            logger.info("no decoder given: building KandinskyDecoder (downloads Kandinsky 2.2 from the Hugging Face hub)")
            self.decoder = KandinskyDecoder()
        return self.decoder

    def _fit_decoder_bank(self, train: ImageDataset, report: FitReport):
        dec = self._require_decoder()
        u8 = train.load_u8(256 if self.privacy_config is None else self.privacy_config.image_resolution)
        emb = torch.cat([torch.as_tensor(dec.embed(u8[i:i + 32])).float() for i in range(0, len(u8), 32)])
        self.decoder_bank = {"embeddings": emb.numpy(), "target": train.target, "sensitive": train.sensitive, "ids": np.asarray(train.ids, dtype=object),
                             "labels": train.binary(train.label_columns), "label_columns": train.label_columns, "has_sensitive": train.has_sensitive}
        report.stages["pretrained_decoder"] = {"n_sources": len(u8), "note": "no training: the frozen decoder is fed the REAL image embeddings "
                                               "(notebooks' ORACLE). Outputs are image variations of real training images; no protection."}

    def _fit_privacy(self, train: ImageDataset, report: FitReport) -> ImageDataset:
        from .encoders import HFDinoEncoder
        from .privacy import PrivacyEngine, per_identity_fit_mask
        cfg = self.privacy_config
        train = self._identity_prepare(train, report.warnings)
        if self.semantic_encoder is None:
            logger.info("no semantic_encoder given: building HFDinoEncoder (downloads facebook/dinov2-base)")
            self.semantic_encoder = HFDinoEncoder()
        dec = self._require_decoder()
        preserve, match, any_cols = self._columns(train)
        if cfg.selection == "v3" and train.target_column not in preserve:
            raise ConfigError("PrivacyConfig.selection='v3' needs the target column among preserve_columns")
        id_codes, id_uniques = pd.factorize(pd.Series(train.identity).astype(str), sort=True)   # str: same codes after a CSV round trip
        fit_mask = per_identity_fit_mask(train.identity, cfg.val_fraction, cfg.seed)
        self.privacy = PrivacyEngine(cfg, self.semantic_encoder, dec, preserve, match, any_cols, train.target_column, self.device)
        u8 = train.load_u8(cfg.image_resolution)
        rep = self.privacy.fit(train, id_codes.astype(np.int64), fit_mask, u8)
        self.privacy.train_ids = np.asarray(train.ids, dtype=object)
        self.privacy.train_identity = np.asarray(train.identity, dtype=object)
        self.privacy.group = train.group
        self.privacy.has_sensitive = train.has_sensitive
        self.privacy.label_columns = preserve
        report.stages["privacy"] = rep
        self.splits["train"] = train
        g = rep["split_model_final_val"]
        if g.get("val_adv_id_acc(Z_u+noise)", 0) > 10 / rep["n_identities"]:
            report.warnings.append(f"identity is still decodable from Z_utility + noise on held-out photos (adversary accuracy "
                                   f"{g['val_adv_id_acc(Z_u+noise)']:.3f}, chance {1 / rep['n_identities']:.4f})")
        return train

    def _fit_privacy_fairness(self, train: ImageDataset, val: Optional[ImageDataset], report: FitReport):
        icfg = self.integration_config
        sens = train.sensitive_columns[0]
        preserve, match, _ = self._columns(train)
        # ---- compatibility checks that do not need a fitted model
        problems = []
        for col, role in ((train.target_column, "target"), (sens, "sensitive attribute")):
            if col not in preserve:
                problems.append(f"the fairness {role} {col!r} is not in PrivacyConfig.preserve_columns: the anonymised images would not carry it, "
                                "so the fairness stage would train on labels the images do not show")
        if problems:
            raise ConfigError("privacy_fairness is incompatible with this configuration:\n  - " + "\n  - ".join(problems))
        comp = {"target_preserved": True, "sensitive_preserved": True, "sensitive_anonymised": False,
                "target_in_match_columns": train.target_column in match, "sensitive_in_match_columns": sens in match,
                "note": "the sensitive attribute is PRESERVED by design: composition control and the cMMD / EO terms need it"}
        for col in (train.target_column, sens):
            if col not in match:
                report.warnings.append(f"{col!r} is preserved but not a match column: the new identity is not constrained to share it, "
                                       "which the notebooks found to erase part of the label (CelebA v1 -> v2 change)")
        # ---- stage P: privacy on the real data
        train = self._fit_privacy(train, report)
        anon_train, audit_tr = self._anonymise_split(train, exclude_own_identity=True, seed=self.privacy_config.seed + 501, name="train")
        anon_val = None
        if val is not None:
            anon_val, audit_val = self._anonymise_split(val, exclude_own_identity=False, seed=self.privacy_config.seed + 777, name="validation")
        self.anon_audit = audit_tr
        # ---- label agreement: do the anonymised images still SHOW the source's (target, sensitive)?
        auditor, independent = self._label_auditor(train)
        ref_ds = val if val is not None else train
        ref = _agreement(auditor, ref_ds.load_u8(self.privacy_config.image_resolution), ref_ds.target, ref_ds.sensitive)
        got = _agreement(auditor, anon_train.load_u8(anon_train.resolution), anon_train.target, anon_train.sensitive)
        comp.update({"label_auditor_independent": independent, "label_agreement_anonymised": got, "label_agreement_real_reference": ref,
                     "min_label_agreement": icfg.min_label_agreement})
        failing = {c: v for c, v in got["per_cell_joint"].items() if not (v >= icfg.min_label_agreement)}
        comp["label_check_passed"] = not failing
        if not independent:
            report.warnings.append("label agreement was measured with a probe on the privacy encoder's own features (not independent); "
                                   "pass label_auditor= for an independent check")
        if failing:
            msg = (f"privacy stage changes the labels the fairness stage relies on: share of anonymised images whose measured (target, sensitive) "
                   f"equal the source labels, per cell {failing} < min_label_agreement={icfg.min_label_agreement} (real-image reference "
                   f"{ref['per_cell_joint']}). Training the fairness stage on these images would optimise cMMD / EO against wrong labels.")
            if icfg.on_label_mismatch == "raise":
                self.fit_report = report
                report.compatibility = comp
                raise FairSynthError(msg + " Set IntegrationConfig(on_label_mismatch='warn') to continue anyway.")
            report.warnings.append(msg)
        report.compatibility = comp
        # ---- stage F: the unchanged fairness pipeline on anonymised data only
        self.latent = LatentGenerator(self.latent_config, self.fairness_config, self.extractor)
        report.stages["fairness_on_anonymised"] = self.latent.fit(anon_train, anon_val)
        self.extractor = self.latent.extractor
        self.splits["anonymised_train"] = anon_train

    def _anonymise_split(self, ds: ImageDataset, exclude_own_identity: bool, seed: int, name: str):
        eng, icfg = self.privacy, self.integration_config
        u8 = ds.load_u8(self.privacy_config.image_resolution)
        exclude = eng.bank["id_class"] if exclude_own_identity else None
        src_attrs = ds.binary(eng.preserve)
        outs, infos = eng.anonymize_u8(u8, seed=seed, samples_per_image=icfg.samples_per_image, exclude=exclude, src_attrs=src_attrs)
        imgs = torch.cat(outs)
        k = icfg.samples_per_image
        rep = np.tile(np.arange(len(ds)), k)
        extra_attrs = {c: ds.binary([c])[rep, 0] for c in eng.preserve if c not in (ds.target_column, ds.sensitive_columns[0])}
        anon = ImageDataset.from_arrays(imgs, ds.target[rep], {ds.sensitive_columns[0]: ds.sensitive[rep]},
                                        identity=np.asarray(ds.identity, dtype=object)[rep],  # SOURCE identity: only for split disjointness
                                        ids=[f"anon_{name}_{i:06d}" for i in range(len(rep))], attributes=extra_attrs,
                                        target_column=ds.target_column)
        info = {kk: np.concatenate([inf[kk] for inf in infos]) for kk in infos[0]}
        audit = pd.DataFrame({"anon_id": anon.ids, "source_index": rep, "source_image_id": np.asarray(ds.ids, dtype=object)[rep],
                              "source_identity": np.asarray(ds.identity, dtype=object)[rep], "sample": np.repeat(np.arange(k), len(ds)),
                              "guard_ok": info["guard_ok"], "nearest_train_id": info["nearest_train_id"]})
        if not info["guard_ok"].all():
            logger.warning("%s: %d anonymised images did not pass both guards (least-violating candidate used)", name, int((~info['guard_ok']).sum()))
        return anon, audit

    def _label_auditor(self, train: ImageDataset):
        if self.label_auditor is not None:
            return self.label_auditor, True
        eng = self.privacy
        X = eng.bank["z_raw"]
        pt, ps = LinearProbe().fit(X, train.target), LinearProbe().fit(X, train.sensitive)

        def auditor(u8):
            f = np.concatenate([torch.as_tensor(eng.encoder.encode(u8[i:i + 64])).float().numpy() for i in range(0, len(u8), 64)])
            return np.stack([1 / (1 + np.exp(-pt.decision(f))), 1 / (1 + np.exp(-ps.decision(f)))], 1)
        return auditor, False

    # ------------------------------------------------------------------ generate
    @property
    def is_fitted(self) -> bool:
        return (self.latent is not None and self.latent.is_fitted) or self.privacy is not None or self.decoder_bank is not None

    def generate(self, config: Optional[GenerationConfig] = None, auditor: Optional[Callable] = None) -> Tuple[torch.Tensor, pd.DataFrame]:
        """Returns (uint8 images (N,3,R,R), metadata). Labels are INTENDED labels (conditioning / source labels). In the privacy modes the
        metadata contains no source ids; the re-identification key is ``self.last_report.audit_map`` (never release it)."""
        if not self.is_fitted:
            raise FairSynthError("call fit() or load a checkpoint first")
        if self.device is None:
            self.device = resolve_device(self.device_str)
        gen_backend = "latent_diffusion" if self.latent is not None else "pretrained_decoder"
        gcfg = (config or GenerationConfig()).resolved(self.mode, gen_backend)
        if self.latent is not None:
            images, meta = self.latent.generate(gcfg, auditor)
            self.last_report = self.latent.last_report
            if self.mode == "privacy_fairness":
                a = self.anon_audit.iloc[meta["source_index"].to_numpy()].reset_index(drop=True)
                audit = pd.DataFrame({"output_index": np.arange(len(meta)), "anon_source_index": meta["source_index"].to_numpy(),
                                      "real_source_image_id": a["source_image_id"].to_numpy(), "real_source_identity": a["source_identity"].to_numpy(),
                                      "real_source_index": a["source_index"].to_numpy(), "nearest_train_id": a["nearest_train_id"].to_numpy()})
                self.last_report.audit_map = audit
                meta = meta.drop(columns=["source_index", "source_id"])
            else:
                self.last_report.audit_map = pd.DataFrame({"output_index": np.arange(len(meta)), "real_source_index": meta["source_index"].to_numpy(),
                                                           "real_source_image_id": meta["source_id"].to_numpy()})
            return images, meta
        if auditor is not None:
            raise ConfigError("auditor is only used by the latent-diffusion backend; evaluate attributes with evaluate(attribute_classifier=...)")
        return self._generate_decoder(gcfg)

    def _generate_decoder(self, gcfg: GenerationConfig):
        if self.privacy is not None:
            group, has_s = self.privacy.group, self.privacy.has_sensitive
        else:
            group, has_s = 2 * self.decoder_bank["target"] + self.decoder_bank["sensitive"], self.decoder_bank["has_sensitive"]
        counts = np.bincount(group, minlength=4)
        if gcfg.target_class is not None:   # class-conditional request: only sources of that class (natural composition within it)
            counts = np.where(np.arange(4) // 2 == gcfg.target_class, counts, 0)
            if counts.sum() == 0:
                raise FairSynthError(f"no training images of target class {gcfg.target_class}")
        plan = make_plan("natural", gcfg.num_images, counts)
        src = draw_sources(plan.quota, group, np.random.default_rng(gcfg.seed))
        notes = [n for n in plan.notes]
        if self.privacy is not None:
            images, info = self.privacy.generate_from_sources(src, gcfg.seed)
            eng = self.privacy
            labels = eng.bank["attrs"][src]
            meta = pd.DataFrame(labels, columns=eng.preserve)
            guards = pd.DataFrame({"group": group[src], "guard_ok": info["guard_ok"], "sim_to_source": info["sim_to_source"],
                                   "max_sim_to_train": info["max_sim_to_train"]}).groupby("group").mean()
            for k in ("guard_ok", "sim_to_source", "max_sim_to_train", "group_level", "group_size"):
                meta[k] = info[k]
            audit = pd.DataFrame({"output_index": np.arange(len(src)), "real_source_index": src, "real_source_image_id": eng.train_ids[src],
                                  "real_source_identity": eng.train_identity[src], "source_id_class": eng.bank["id_class"][src],
                                  "nearest_train_id": info["nearest_train_id"]})
            if not info["guard_ok"].all():
                notes.append(f"{int((~info['guard_ok']).sum())} images: no candidate passed both guards; the least-violating one was used")
        else:
            b = self.decoder_bank
            images = self.decoder.decode(torch.as_tensor(b["embeddings"][src]), [gcfg.seed + i for i in range(len(src))])
            meta = pd.DataFrame(b["labels"][src], columns=b["label_columns"])
            meta["source_id"] = b["ids"][src]
            guards = None
            audit = pd.DataFrame({"output_index": np.arange(len(src)), "real_source_index": src, "real_source_image_id": b["ids"][src]})
            notes.append("mode='none', backend='pretrained_decoder': outputs are variations of real training images; no privacy protection")
        meta.insert(0, "group", group[src])
        self.last_report = DecoderGenerationReport(plan, plan.quota, np.bincount(group[src], minlength=4), guards, audit, notes)
        meta.attrs["generation_report"] = self.last_report
        return images, meta

    # ------------------------------------------------------------------ privacy-mode utilities
    def anonymize(self, images_u8: torch.Tensor, samples_per_image: int = 1, seed: int = 0, labels: Optional[np.ndarray] = None,
                  exclude_identity_classes: Optional[np.ndarray] = None) -> List[torch.Tensor]:
        """Privacy modes: anonymise arbitrary images (notebooks' ``anonymize``). ``labels``: (N, len(preserve_columns)) source labels used
        to match the new identity (else predicted from Z_utility). Returns one uint8 tensor per sample."""
        if self.privacy is None:
            raise FairSynthError("anonymize() needs a fitted privacy stage (mode 'privacy' or 'privacy_fairness')")
        outs, _ = self.privacy.anonymize_u8(images_u8, seed=seed, samples_per_image=samples_per_image, exclude=exclude_identity_classes,
                                            src_attrs=labels)
        return outs

    def oracle_check(self, images_u8: torch.Tensor, seed: int = 0) -> torch.Tensor:
        """Decoder ceiling (go / no-go): decode the REAL embeddings of these images with the frozen decoder, no model in between."""
        dec = self.decoder if self.decoder is not None else (self.privacy.decoder if self.privacy else None)
        if dec is None:
            raise FairSynthError("oracle_check needs a pretrained decoder (modes 'privacy', 'privacy_fairness', or 'none' + pretrained_decoder)")
        return dec.decode(torch.as_tensor(dec.embed(images_u8)), [seed + i for i in range(len(images_u8))])

    # ------------------------------------------------------------------ evaluation / persistence
    def evaluate(self, synthetic: Optional[Tuple[torch.Tensor, pd.DataFrame]] = None, test_data: Optional[ImageDataset] = None, **kw):
        """Mode-relevant evaluation (``run="all"`` for everything available). See :func:`fair_synthetic_images.evaluation.evaluate`."""
        from .evaluation import evaluate
        return evaluate(self, synthetic, test_data, **kw)

    def save(self, path: str) -> str:
        from .checkpoints import save
        return save(self, path)

    @classmethod
    def load(cls, path: str, extractor=None, semantic_encoder=None, decoder=None, device: Optional[str] = None) -> "FairSyntheticGenerator":
        from .checkpoints import load
        return load(path, extractor=extractor, semantic_encoder=semantic_encoder, decoder=decoder, device=device)


def _agreement(auditor: Callable, u8: torch.Tensor, y: np.ndarray, s: np.ndarray, batch: int = 128) -> dict:
    probs = np.concatenate([np.asarray(auditor(u8[i:i + batch]), dtype=float) for i in range(0, len(u8), batch)])
    if probs.ndim != 2 or probs.shape[1] != 2:
        raise ValueError("label_auditor must return (batch, 2) = [P(target=1), P(sensitive=1)]")
    pt, ps = (probs[:, 0] > 0.5).astype(int), (probs[:, 1] > 0.5).astype(int)
    grp = 2 * y + s
    cells = {f"t{g // 2}_s{g % 2}": float(((pt == y) & (ps == s))[grp == g].mean()) if (grp == g).any() else float("nan") for g in range(4)}
    return {"target": float((pt == y).mean()), "sensitive": float((ps == s).mean()), "per_cell_joint": cells}
