"""The fairness notebook's generator stack as one engine: frozen two-stream features -> encoder -> conditional latent diffusion ->
composition-matched sampling with quality gates.

* with a ``FairnessConfig``: Variant D, the encoder is trained with
      L = L_recon + lam_util * BCE(target|z) + lam_fair * sum_y MMD^2(Z | S=1,Y=y ; Z | S=0,Y=y) + lam_eo * L_EO(soft)
  (mode "fairness"; also the fairness stage of "privacy_fairness").
* without one: the unregularised reference encoder only (lambda = 0, the notebook's variant A) -> mode "none", backend "latent_diffusion".
Nothing here claims the method reduces unfairness on your data: evaluate downstream classifiers on real held-out data.
"""
from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from .config import FairnessConfig, GenerationConfig, LatentConfig
from .data import ImageDataset, assert_disjoint
from .generation import GenerationAssets, GenerationReport, LinearProbe, compute_features, generate_images, l2n
from .losses import MMDProtocol, conditional_mmd_eval
from .evaluation.fairness import fairness_metrics, leakage_given_target
from .encoders import FeatureExtractor, HFDualStreamExtractor
from .diffusion import atomic_save, diffusion_noise_loss, load_resume, make_scheduler, train_diffusion, vae_latent_bank
from .fairness import encode, train_fair_encoder
from .utils import ConfigError, FairSynthError, logger, resolve_device, seed_everything


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, pd.DataFrame):
        return _clean(o.reset_index().to_dict("records"))
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


@dataclass
class LatentFitReport:
    """What happened during ``fit``. Encoder rows compare the reference (lambda = 0) encoder with the fair encoder on the same data.
    Validation rows are only present if validation data was given. Nothing here selects a model: it is evidence for you to read."""
    train_dataset: dict
    validation_dataset: Optional[dict]
    encoder: pd.DataFrame
    diffusion: dict
    protocol: dict
    lam_fair: float
    lam_eo: float
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return _clean({"train_dataset": self.train_dataset, "validation_dataset": self.validation_dataset, "encoder": self.encoder,
                       "diffusion": self.diffusion, "protocol": self.protocol, "lam_fair": self.lam_fair, "lam_eo": self.lam_eo, "warnings": self.warnings})

    def summary(self) -> str:
        cols = [c for c in ("model", "split", "bal_acc", "AUROC", "EO_gap", "cond_MMD", "z_scale_vs_reference", "leakage|y", "recon_semantic", "recon_latent")
                if c in self.encoder.columns]
        return self.encoder[cols].round(4).to_string(index=False) + f"\ndiffusion: {self.diffusion}\n" + "\n".join(f"WARNING: {w}" for w in self.warnings)


class LatentGenerator:
    """Encoder + conditional latent diffusion (fairness notebook). ``fairness=None`` -> unregularised (mode "none")."""

    def __init__(self, config: Optional[LatentConfig] = None, fairness: Optional[FairnessConfig] = None,
                 extractor: Optional[FeatureExtractor] = None):
        self.config = config or LatentConfig()
        self.fairness = fairness.validate() if fairness is not None else None
        self.extractor = extractor
        self.config.validate(extractor.latent_downsample if extractor is not None else 8)  # re-validated against the real extractor in fit
        self.device: Optional[torch.device] = None
        self.encoder = self.diffusion = self.protocol = self.assets = self.fit_report = None
        self.feat_mu = self.feat_sd = None
        self.lam_fair = self.fairness.lam_fair if self.fairness else 0.0
        self.lam_eo = self.fairness.lam_eo if self.fairness else 0.0
        self.target_names, self.sensitive_names = ("target=0", "target=1"), ("s=0", "s=1")
        self.last_report: Optional[GenerationReport] = None

    # ------------------------------------------------------------------ helpers
    @property
    def is_fitted(self) -> bool:
        return self.assets is not None and self.diffusion is not None

    def _init_device(self):
        self.device = resolve_device(self.config.device)
        if self.extractor is not None:
            self.extractor.to(self.device)

    def _features(self, u8: torch.Tensor) -> np.ndarray:
        return compute_features(self.extractor, u8, self.config.feature_resolution, self.config.feature_batch, self.device)

    def embed(self, images_u8: torch.Tensor) -> np.ndarray:
        """Frozen-extractor features of uint8 images (N,3,R,R): use them for feature-space fidelity metrics (see ``metrics.fidelity_report``)."""
        if self.extractor is None:
            raise FairSynthError("no feature extractor available")
        return self._features(images_u8)

    def _encoder_rows(self, name, model, X_t, y, s, split, protocol, z_train_std, z_fit=None, sy_fit=None) -> dict:
        z, p = encode(model, X_t)
        fm = fairness_metrics(y, (p > 0.5).astype(int), s, p, self.sensitive_names)
        s_t = torch.as_tensor(s, dtype=torch.long, device=self.device)
        with torch.no_grad():
            zz, _ = model(X_t)
            xh = model.reconstruct(zz, s_t)
        sem = self.extractor.semantic_dim
        row = {"model": name, "split": split, "n": int(len(y)), **{k: fm[k] for k in ("bal_acc", "AUROC", "TPR_gap", "FPR_gap", "EO_gap", "DP_gap")},
               "cond_MMD": conditional_mmd_eval(z, y, s, protocol),
               "recon_semantic": float(torch.nn.functional.mse_loss(xh[:, :sem], X_t[:, :sem])),
               "recon_latent": float(torch.nn.functional.mse_loss(xh[:, sem:], X_t[:, sem:])), "z_std_train": z_train_std}
        row.update(leakage_given_target(*z_fit, z, s, y) if z_fit is not None else {"leakage": float("nan"), "leakage|y": float("nan")})
        return row

    # ------------------------------------------------------------------ fit
    def fit(self, dataset: ImageDataset, validation_data: Optional[ImageDataset] = None) -> LatentFitReport:
        cfg = self.config
        if self.extractor is None:
            logger.info("no extractor given: building HFDualStreamExtractor (downloads pretrained weights from the Hugging Face hub)")
            self.extractor = HFDualStreamExtractor()
        cfg.validate(self.extractor.latent_downsample)
        self._init_device()
        warns: List[str] = []
        rep_tr = dataset.validate(fair_per_group=cfg.fair_per_group, require_all_cells=self.fairness is not None)
        warns += rep_tr.warnings
        rep_val = None
        if validation_data is not None:
            assert_disjoint(train=dataset, validation=validation_data)  # raises on shared images / identities
            rep_val = validation_data.validate(min_group_count=2, require_all_cells=False)
            empty = [f"t{t}_s{c}" for t in (0, 1) for c in (0, 1) if rep_val.counts[t, c] == 0]
            if empty and validation_data.has_sensitive:
                warns.append(f"validation data has empty (target, sensitive) cells {empty}: per-group validation diagnostics are undefined there")
            warns += [f"validation: {w}" for w in rep_val.warnings]
        else:
            warns.append("no validation_data: the memorization gate will be disabled and no validation diagnostics are produced")
            logger.warning(warns[-1])
        self.target_names, self.sensitive_names = dataset.target_names, dataset.sensitive_names
        y, s = dataset.target, dataset.sensitive

        # ---- resumable training: everything up to the diffusion model is saved once ("prepared"), the diffusion state periodically
        fp, prep_path, dif_path, prepared = "", None, None, None
        if cfg.resume_dir:
            os.makedirs(cfg.resume_dir, exist_ok=True)
            fp = self._fingerprint(dataset)
            prep_path, dif_path = os.path.join(cfg.resume_dir, "prepared.pt"), os.path.join(cfg.resume_dir, "diffusion_resume.pt")
            prepared = load_resume(prep_path, fp)
            if prepared is not None:
                logger.info("loaded the prepared features / encoders / latents from %s (skipping those stages)", prep_path)

        # ---- pixels and frozen features
        if prepared is None or "lat" not in prepared:
            u8 = dataset.load_u8(cfg.resolution, None, cfg.cache_dir)
        if prepared is None:
            X = self._features(u8)
            self.feat_mu, self.feat_sd = X.mean(0), X.std(0) + 1e-6
        else:
            X, self.feat_mu, self.feat_sd = prepared["X"].numpy(), prepared["feat_mu"].numpy(), prepared["feat_sd"].numpy()
        to_dev = lambda a: torch.as_tensor((a - self.feat_mu) / self.feat_sd, dtype=torch.float32, device=self.device)
        X_t = to_dev(X)
        sem = self.extractor.semantic_dim
        if validation_data is not None:
            u8_val = validation_data.load_u8(cfg.resolution, None, cfg.cache_dir)
            X_val = self._features(u8_val)
            Xv_t, y_val, s_val = to_dev(X_val), validation_data.target, validation_data.sensitive

        # ---- Stage 2a: reference encoder (lambda = 0) fixes the MMD protocol; Stage 2b: fair encoder
        from .models import FairEncoder
        if prepared is None:
            ref = train_fair_encoder(X_t, y, s, cfg, sem, 0.0, 0.0, None, cfg.seed, self.device)
        else:
            ref = FairEncoder(X.shape[1], cfg.emb_dim, cfg.enc_hidden, cfg.dec_hidden).to(self.device)
            ref.load_state_dict(prepared["ref"]); ref.eval()
        z_ref, _ = encode(ref, X_t)
        factors = self.fairness.mmd_factors if self.fairness else FairnessConfig().mmd_factors  # diagnostic only when fairness is off
        self.protocol = MMDProtocol.fix(z_ref, factors, self.device, cfg.seed) if prepared is None else MMDProtocol.from_state(prepared["protocol"], self.device)
        if self.fairness is None:
            enc = ref  # mode "none": the unregularised reference encoder IS the encoder
        elif prepared is None:
            enc = train_fair_encoder(X_t, y, s, cfg, sem, self.lam_fair, self.lam_eo, self.protocol, cfg.seed, self.device)
        else:
            enc = FairEncoder(X.shape[1], cfg.emb_dim, cfg.enc_hidden, cfg.dec_hidden).to(self.device)
            enc.load_state_dict(prepared["enc"]); enc.eval()
        self.encoder = enc
        z_tr, _ = encode(enc, X_t)
        z_mean, z_std = z_tr.mean(0), z_tr.std(0) + 1e-6
        z_cond = ((z_tr - z_mean) / z_std).astype(np.float32) if prepared is None else prepared["z_cond"].numpy()   # the generator's condition

        # ---- Stage 3: diffusion on the generation-resolution latents. The prepared stage is saved twice: before the VAE latents (so a
        #      failure there keeps the features and encoders) and with them.
        state = {"fingerprint": fp, "X": torch.as_tensor(X), "feat_mu": torch.as_tensor(self.feat_mu), "feat_sd": torch.as_tensor(self.feat_sd),
                 "ref": ref.state_dict(), "enc": enc.state_dict(), "protocol": self.protocol.state(), "z_cond": torch.as_tensor(z_cond)}
        if prep_path and prepared is None:
            atomic_save(state, prep_path)
            logger.info("saved the features / encoders to %s", prep_path)
        if prepared is not None and "lat" in prepared:
            lat = prepared["lat"]
        else:
            lat = vae_latent_bank(self.extractor, u8, self.device, cfg.hflip_augment)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()   # release the VAE's full-resolution activations before the diffusion training
            if prep_path:
                atomic_save({**state, "lat": lat}, prep_path)
                logger.info("saved the prepared stage (incl. latents) to %s", prep_path)
        ema, losses = train_diffusion(lat, z_cond, y, s, cfg, self.device, cfg.seed, dif_path, fp)
        self.diffusion = ema.eval()

        # ---- gate machinery: label verifiers on TRAIN features, memorization reference on held-out VALIDATION images
        train_sem_n = l2n(X[:, :sem]).astype(np.float32)
        val_nn_sim = None
        if validation_data is not None:
            vs = l2n(X_val[:, :sem]).astype(np.float32)
            val_nn_sim = np.concatenate([(vs[i:i + 1024] @ train_sem_n.T).max(1) for i in range(0, len(vs), 1024)])
        self.assets = GenerationAssets(z_cond, y.copy(), s.copy(), train_sem_n, LinearProbe().fit(X, y), LinearProbe().fit(X, s), val_nn_sim, dataset.ids)

        # ---- evidence report (no selection is made from it)
        rows = []
        zsd = {"reference": float(z_ref.std(0).mean()), "fair": float(z_tr.std(0).mean())}
        models = (("reference", ref),) if self.fairness is None else (("reference", ref), ("fair", enc))
        for name, m in models:
            rows.append(self._encoder_rows(name, m, X_t, y, s, "train", self.protocol, zsd[name]))
        if validation_data is not None:
            for name, m in models:
                zf = (encode(m, X_t)[0], s, y)
                rows.append(self._encoder_rows(name, m, Xv_t, y_val, s_val, "validation", self.protocol, zsd[name], z_fit=zf))
        enc_df = pd.DataFrame(rows)
        enc_df["z_scale_vs_reference"] = enc_df["z_std_train"] / zsd["reference"]
        if self.lam_fair > 0 and (enc_df.loc[enc_df.model == "fair", "z_scale_vs_reference"].iloc[0] < 0.5):
            warns.append("the fair encoder's representation scale fell below 50% of the reference encoder's: a fixed-statistics MMD can be lowered by "
                         "shrinking z instead of removing group dependence. Check the leakage|y column before trusting cond_MMD.")
        sched = make_scheduler(cfg)
        use_amp = cfg.amp and self.device.type == "cuda"
        perm = np.arange(len(y))
        rng = np.random.default_rng(cfg.seed)
        for g in range(4):
            ix = np.flatnonzero(2 * y + s == g)
            perm[ix] = rng.permutation(ix)
        dif = {"train_noise_loss_last": losses[-1] if losses else float("nan"),
               "train_cond_check": {"mse_true_z": diffusion_noise_loss(self.diffusion, sched, lat, z_cond, y, s, self.device, use_amp),
                                    "mse_z_permuted_within_cell": diffusion_noise_loss(self.diffusion, sched, lat, z_cond[perm], y, s, self.device, use_amp)}}
        dif["train_cond_check"]["ratio_true_over_permuted"] = dif["train_cond_check"]["mse_true_z"] / dif["train_cond_check"]["mse_z_permuted_within_cell"]
        if validation_data is not None:
            lat_v = vae_latent_bank(self.extractor, u8_val, self.device, False)
            zv = ((encode(enc, Xv_t)[0] - z_mean) / z_std).astype(np.float32)
            dif["validation_noise_loss"] = diffusion_noise_loss(self.diffusion, sched, lat_v, zv, y_val, s_val, self.device, use_amp)
        self.fit_report = LatentFitReport(rep_tr.to_dict(), rep_val.to_dict() if rep_val else None, enc_df, dif,
                                    {"sigma2s": self.protocol.sigma2s, "mean_sd": float(self.protocol.sd.mean())}, self.lam_fair, self.lam_eo, warns)
        return self.fit_report

    # ------------------------------------------------------------------ generate
    def generate(self, config: GenerationConfig, auditor: Optional[Callable] = None) -> Tuple[torch.Tensor, pd.DataFrame]:
        """Returns (uint8 images (N,3,R,R), metadata DataFrame). Labels in the metadata are the INTENDED conditioning labels; pass an
        ``auditor`` to additionally measure attributes on the pixels. The full ``GenerationReport`` is ``self.last_report`` and
        ``metadata.attrs['generation_report']``."""
        if not self.is_fitted:
            raise FairSynthError("call fit() or load a checkpoint first")
        if self.device is None:
            self._init_device()
        config = config.resolved("fairness" if self.fairness is not None else "none", "latent_diffusion")
        images, meta, report = generate_images(self.diffusion, self.extractor, self.assets, self.config, config, self.device,
                                               make_scheduler, auditor)
        self.last_report = report
        return images, meta

    def _fingerprint(self, dataset: ImageDataset) -> str:
        """Identifies data + settings of a run for resuming. Excludes fields that do not change the result (device, logging, paths,
        resume cadence) and gen_steps, so a resumed run may also be trained LONGER."""
        import hashlib
        import json
        c = self.config.to_dict()
        for k in ("device", "log_every", "cache_dir", "resume_dir", "resume_every", "gen_steps", "feature_batch"):
            c.pop(k, None)
        payload = {"latent": c, "fairness": self.fairness.to_dict() if self.fairness else None, "extractor": self.extractor.spec(),
                   "ids": hashlib.sha256("|".join(map(str, dataset.ids)).encode()).hexdigest(), "target": dataset.target.tolist(),
                   "sensitive": dataset.sensitive.tolist()}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()

    # ------------------------------------------------------------------ persistence (format: see checkpoints.py)
    def state(self) -> dict:
        a = self.assets
        t = lambda x: torch.as_tensor(np.asarray(x))
        return {"encoder": self.encoder.state_dict(), "diffusion_ema": self.diffusion.state_dict(), "feat_mu": t(self.feat_mu), "feat_sd": t(self.feat_sd),
                "mmd_protocol": self.protocol.state(), "z_cond": t(a.z_cond), "target": t(a.target), "sensitive": t(a.sensitive),
                "train_sem_n": t(a.train_sem_n), "val_nn_sim": t(a.val_nn_sim if a.val_nn_sim is not None else np.zeros(0, np.float32)),
                "probe_target": a.probe_target.state(), "probe_sensitive": a.probe_sensitive.state()}

    def meta(self) -> dict:
        return {"latent_config": self.config.to_dict(), "fairness_config": self.fairness.to_dict() if self.fairness else None,
                "extractor_spec": self.extractor.spec(), "z_dim": int(self.assets.z_cond.shape[1]), "in_dim": int(self.feat_mu.shape[0]),
                "latent_channels": int(self.extractor.latent_channels), "latent_res": int(self.config.resolution // self.extractor.latent_downsample),
                "has_val_nn_sim": self.assets.val_nn_sim is not None, "n_train": int(len(self.assets.target)), "lam_fair": self.lam_fair,
                "lam_eo": self.lam_eo, "dataset": {"target_names": list(self.target_names), "sensitive_names": list(self.sensitive_names)},
                "train_ids": list(self.assets.train_ids), "fit_summary": self.fit_report.to_dict() if self.fit_report is not None else None}

    @classmethod
    def from_state(cls, meta: dict, w: dict, extractor: FeatureExtractor, device: Optional[str] = None) -> "LatentGenerator":
        from .diffusion import build_generator_model
        from .generation import GenerationAssets, LinearProbe
        from .models import FairEncoder
        from .utils import CheckpointError
        want, got = meta["extractor_spec"], extractor.spec()
        if want != got:
            raise CheckpointError(f"the supplied feature extractor does not match the one used for training.\n  checkpoint: {want}\n  supplied:   {got}")
        cfg = LatentConfig.from_dict(meta["latent_config"])
        if device is not None:
            cfg.device = device
        fair = FairnessConfig.from_dict(meta["fairness_config"]) if meta.get("fairness_config") else None
        gen = cls(cfg, fair, extractor)
        gen._init_device()
        enc = FairEncoder(meta["in_dim"], cfg.emb_dim, cfg.enc_hidden, cfg.dec_hidden)
        dif = build_generator_model(cfg, meta["z_dim"], meta["latent_res"], meta["latent_channels"])
        try:
            enc.load_state_dict(w["encoder"])
            dif.load_state_dict(w["diffusion_ema"])
        except RuntimeError as e:
            raise CheckpointError(f"weights do not fit the architecture described by the checkpoint's own config: {e}") from e
        gen.encoder, gen.diffusion = enc.to(gen.device).eval(), dif.to(gen.device).eval()
        gen.feat_mu, gen.feat_sd = w["feat_mu"].numpy(), w["feat_sd"].numpy()
        gen.protocol = MMDProtocol.from_state(w["mmd_protocol"], gen.device)
        gen.target_names, gen.sensitive_names = tuple(meta["dataset"]["target_names"]), tuple(meta["dataset"]["sensitive_names"])
        gen.assets = GenerationAssets(z_cond=w["z_cond"].numpy(), target=w["target"].numpy(), sensitive=w["sensitive"].numpy(),
                                      train_sem_n=w["train_sem_n"].numpy(), probe_target=LinearProbe.from_state(w["probe_target"]),
                                      probe_sensitive=LinearProbe.from_state(w["probe_sensitive"]),
                                      val_nn_sim=w["val_nn_sim"].numpy() if meta["has_val_nn_sim"] else None, train_ids=list(meta["train_ids"]))
        return gen
