"""Generation: composition-matched sampling, DDIM + classifier-free guidance, quality gates, top-up rounds, shortfall policy.

Each synthetic image i is generated from the conditioning vector (z, y, s) of ONE real training image (its "source"); labels are never
reassigned. Sources are drawn per (target, sensitive) cell according to the requested composition quota. The conditioning labels are the
*intended* attributes; whether the pixels show them is only known if a user-supplied ``auditor`` measures it (see ``GenerationReport.audit``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .composition import CompositionPlan, composition_row, composition_quota, make_plan, shrink_to_feasible
from .config import GenerationConfig, LatentConfig
from .diffusion import run_chunked, vae_batch_for
from .utils import FairSynthError, autocast, logger


# ------------------------------------------------------------------------------------------------ features / verifier
@torch.no_grad()
def compute_features(extractor, u8: torch.Tensor, feature_resolution: int, batch: int, device: torch.device) -> np.ndarray:
    """Frozen-extractor features [semantic | flattened latent] of uint8 images (N,3,R,R), resized to ``feature_resolution``."""
    out = []
    for i in range(0, len(u8), batch):
        x = u8[i:i + batch].to(device).float() / 255
        if x.shape[-1] != feature_resolution:
            x = F.interpolate(x, size=(feature_resolution, feature_resolution), mode="bilinear", align_corners=False)
        out.append(extractor(x).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, extractor.feature_dim(feature_resolution)), dtype=np.float32)


def l2n(a: np.ndarray) -> np.ndarray:
    return a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-8)


class LinearProbe:
    """StandardScaler + L2 logistic regression (C=0.1, balanced), stored as plain arrays so checkpoints contain no pickled objects."""

    def __init__(self, mean=None, scale=None, coef=None, intercept=None):
        self.mean, self.scale, self.coef, self.intercept = mean, scale, coef, intercept

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearProbe":
        from sklearn.linear_model import LogisticRegression
        if len(np.unique(y)) == 1:   # e.g. no sensitive attribute (constant 0): a constant classifier that always agrees with the label
            self.mean, self.scale = X.mean(0).astype(np.float32), np.ones(X.shape[1], np.float32)
            self.coef, self.intercept = np.zeros(X.shape[1], np.float32), 10.0 if int(np.unique(y)[0]) == 1 else -10.0
            return self
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler().fit(X)
        clf = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced").fit(sc.transform(X), y)
        self.mean, self.scale = sc.mean_.astype(np.float32), sc.scale_.astype(np.float32)
        self.coef, self.intercept = clf.coef_[0].astype(np.float32), float(clf.intercept_[0])
        return self

    def decision(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) / np.where(self.scale == 0, 1.0, self.scale)) @ self.coef + self.intercept

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.decision(X) > 0).astype(int)

    def state(self) -> dict:
        return {"mean": torch.as_tensor(self.mean), "scale": torch.as_tensor(self.scale), "coef": torch.as_tensor(self.coef),
                "intercept": torch.tensor(self.intercept, dtype=torch.float64)}

    @classmethod
    def from_state(cls, st: dict) -> "LinearProbe":
        return cls(st["mean"].numpy(), st["scale"].numpy(), st["coef"].numpy(), float(st["intercept"]))


@dataclass
class GenerationAssets:
    """Everything (besides the two networks) needed to generate: the real-image conditioning bank and the gate machinery."""
    z_cond: np.ndarray                       # (N, emb) standardised encoder representations of the TRAIN images
    target: np.ndarray                       # (N,) intended labels of the sources
    sensitive: np.ndarray
    train_sem_n: np.ndarray                  # (N, Dsem) L2-normalised semantic features of the TRAIN images (memorization / duplicate gates)
    probe_target: LinearProbe                # label verifiers fitted on TRAIN features (pixel-independent of the generator)
    probe_sensitive: LinearProbe
    val_nn_sim: Optional[np.ndarray]         # cosine similarity of each held-out VALIDATION image to its nearest TRAIN image (None = no validation data)
    train_ids: List[str]

    @property
    def group(self) -> np.ndarray:
        return 2 * self.target + self.sensitive

    def memorization_threshold(self, percentile: float) -> Optional[float]:
        """Similarity above which a generated image counts as a near-copy of a training image: the given percentile of what held-out real
        images achieve. None if no validation data was supplied at fit time."""
        return None if self.val_nn_sim is None else float(np.percentile(self.val_nn_sim, percentile))


# ------------------------------------------------------------------------------------------------ sampling
@torch.no_grad()
def sample_images(model, extractor, ddim, z, y, s, noise, cfg_scale: float, steps: int, batch: int, device: torch.device, amp: bool) -> torch.Tensor:
    """DDIM sampling with classifier-free guidance. z, y, s, noise on CPU -> uint8 images (N, 3, R, R)."""
    ddim.set_timesteps(steps, device=device)
    model.eval()
    out = []
    for i in range(0, len(z), batch):
        zb, yb, sb, x = (a[i:i + batch].to(device) for a in (z, y, s, noise))
        x = x * ddim.init_noise_sigma
        b = len(x)
        drop = torch.cat([torch.zeros(b, dtype=torch.bool), torch.ones(b, dtype=torch.bool)]).to(device)
        for t in ddim.timesteps:
            with autocast(device, amp):
                eps = model(torch.cat([x, x]), t, torch.cat([zb, zb]), torch.cat([yb, yb]), torch.cat([sb, sb]), drop).float()
            eps_cond, eps_uncond = eps.chunk(2)
            x = ddim.step(eps_uncond + cfg_scale * (eps_cond - eps_uncond), t, x).prev_sample
        dec = lambda lat: ((extractor.decode_latents(lat).clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu()
        ds = getattr(extractor, "latent_downsample", 8)
        out.append(run_chunked(dec, x, vae_batch_for(x.shape[-1] * ds)))   # the decoder at full resolution needs far more memory than the UNet
    return torch.cat(out)


def make_noise(n: int, shape: Tuple[int, int, int], seed: int) -> torch.Tensor:
    return torch.randn((n,) + tuple(shape), generator=torch.Generator().manual_seed(seed))


def draw_sources(need: np.ndarray, group: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """``need[g]`` source indices from cell g (with replacement only if the cell has fewer training images than needed)."""
    parts = []
    for g in range(4):
        pool = np.flatnonzero(group == g)
        c = int(need[g])
        if c > 0:
            parts.append(rng.choice(pool, c, replace=c > len(pool)))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=int)


# ------------------------------------------------------------------------------------------------ gates
def run_gates(feats: np.ndarray, src: np.ndarray, assets: GenerationAssets, gcfg: GenerationConfig, semantic_dim: int, active: Dict[str, bool],
              seed: int, mem_thr: Optional[float] = None, y_cond: Optional[np.ndarray] = None) -> dict:
    """Quality gates on generated images' frozen features. Returns per-image flags and, per cell, the indices that pass all active gates.
    1. label verifier agrees with the INTENDED target and sensitive label; 2. nearest real train image is not closer than the
    held-out-calibrated memorization threshold; 3. no near-duplicate (cosine > threshold) of an already kept image of the same cell."""
    y, s = (assets.target[src] if y_cond is None else np.asarray(y_cond)), assets.sensitive[src]   # y_cond: intended labels (counterfactual)
    grp = 2 * y + s
    n = len(src)
    verified = np.ones(n, dtype=bool)
    if active["verify_labels"]:
        verified = (assets.probe_target.predict(feats) == y) & (assets.probe_sensitive.predict(feats) == s)
    sem = l2n(feats[:, :semantic_dim])
    nn_sim = np.zeros(n, dtype=np.float32)
    for i in range(0, n, 1024):
        nn_sim[i:i + 1024] = (sem[i:i + 1024] @ assets.train_sem_n.T).max(axis=1)
    not_mem = nn_sim <= mem_thr if active["memorization"] else np.ones(n, dtype=bool)
    rng = np.random.default_rng(seed)
    passing: Dict[int, List[int]] = {}
    for g in range(4):
        kept: List[int] = []
        bank = np.empty((0, sem.shape[1]), dtype=np.float32)
        cand = rng.permutation(np.flatnonzero((grp == g) & verified & not_mem))
        if active["duplicates"]:
            bank = np.empty((len(cand), sem.shape[1]), dtype=np.float32)
        for i in cand:
            if active["duplicates"]:
                if kept and (bank[:len(kept)] @ sem[i]).max() > gcfg.duplicate_threshold:
                    continue
                bank[len(kept)] = sem[i]
            kept.append(int(i))
        passing[g] = kept
    return {"verified": verified, "not_mem": not_mem, "nn_sim": nn_sim, "group": grp, "passing": passing}


# ------------------------------------------------------------------------------------------------ report
@dataclass
class GenerationReport:
    plan: CompositionPlan
    requested_total: int
    returned_total: int
    quota: np.ndarray                    # what was targeted (per cell)
    achieved: np.ndarray                 # what is returned (per cell)
    shortfall: np.ndarray                # quota - achieved (>= 0)
    complete: bool                       # every cell reached its quota
    shortfall_policy: str
    proportions_preserved: bool          # returned per-cell counts equal the integer quota of the (possibly reduced) returned total
    max_share_error: float               # max |observed share - requested share| over cells (intended labels)
    funnel: pd.DataFrame                 # per cell: generated / label-verified / not-memorised / passed all gates / returned
    gates_active: Dict[str, object]
    topup: List[dict]
    audit: Optional[dict]                # None unless an `auditor` was supplied: observed attributes of the generated pixels
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"plan": self.plan.to_dict(), "requested_total": self.requested_total, "returned_total": self.returned_total,
                "quota": self.quota.tolist(), "achieved": self.achieved.tolist(), "shortfall": self.shortfall.tolist(), "complete": self.complete,
                "shortfall_policy": self.shortfall_policy, "proportions_preserved": self.proportions_preserved,
                "max_share_error": self.max_share_error, "funnel": self.funnel.reset_index().to_dict("records"),
                "gates_active": self.gates_active, "topup": self.topup, "audit": self.audit, "notes": list(self.notes)}

    def summary(self) -> str:
        lines = [f"composition={self.plan.mode} requested={self.requested_total} returned={self.returned_total} complete={self.complete} "
                 f"proportions_preserved={self.proportions_preserved} max_share_error={self.max_share_error:.4f}",
                 f"quota={self.quota.tolist()} achieved={self.achieved.tolist()} shortfall={self.shortfall.tolist()}"]
        lines += [f"NOTE: {n}" for n in self.notes]
        return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ main entry point
@torch.no_grad()
def generate_images(model, extractor, assets: GenerationAssets, tcfg: LatentConfig, gcfg: GenerationConfig, device: torch.device,
                    scheduler_factory, auditor: Optional[Callable] = None) -> Tuple[torch.Tensor, pd.DataFrame, GenerationReport]:
    from diffusers import DDIMScheduler
    gcfg.validate()
    ddim = DDIMScheduler.from_config(scheduler_factory(tcfg).config)
    counts = np.bincount(assets.group, minlength=4)
    if gcfg.target_class is not None:   # class-conditional request: only sources of that class (natural composition within it)
        counts = np.where(np.arange(4) // 2 == gcfg.target_class, counts, 0)
        if counts.sum() == 0:
            raise FairSynthError(f"no training images of target class {gcfg.target_class}")
    relabel = gcfg.source_class is not None and gcfg.source_class != gcfg.target_class
    tc, sc = gcfg.target_class, gcfg.source_class
    if relabel:   # counterfactual: cells of the TARGET class are filled from sources of the SOURCE class (same sensitive value)
        src_counts = np.where(np.arange(4) // 2 == sc, np.bincount(assets.group, minlength=4), 0)
        if src_counts.sum() == 0:
            raise FairSynthError(f"no training images of source class {sc}")
        counts = np.zeros(4, dtype=int)
        counts[[2 * tc, 2 * tc + 1]] = src_counts[[2 * sc, 2 * sc + 1]]

    def to_src(need_):          # per-target-cell counts -> per-source-cell counts
        if not relabel:
            return need_
        out = np.zeros(4, dtype=int)
        out[[2 * sc, 2 * sc + 1]] = np.asarray(need_)[[2 * tc, 2 * tc + 1]]
        return out

    def y_of(src_):             # intended (conditioning) labels of the generated images
        return assets.target[src_] if not relabel else np.full(len(src_), tc, dtype=assets.target.dtype)
    plan = make_plan(gcfg.composition, gcfg.num_images, counts, gcfg.custom_proportions)
    quota = plan.quota.copy()
    side = tcfg.resolution // extractor.latent_downsample
    latent_shape = (extractor.latent_channels, side, side)
    sem_dim = extractor.semantic_dim
    use_amp = tcfg.amp and device.type == "cuda"

    notes: List[str] = []
    q = gcfg.quality_filter
    mem_thr = assets.memorization_threshold(gcfg.memorization_percentile)
    active = {"verify_labels": q and gcfg.verify_labels, "memorization": q and gcfg.memorization_gate and mem_thr is not None,
              "duplicates": q and gcfg.duplicate_gate}
    if q and gcfg.memorization_gate and mem_thr is None:
        notes.append("memorization gate DISABLED: no validation data was given at fit time, so its threshold could not be calibrated on held-out images")
        logger.warning(notes[-1])
    if not q:
        notes.append("quality_filter=False: no gate was applied; labels are the conditioning labels only")
    if relabel:
        notes.append(f"COUNTERFACTUAL: conditioning codes come from class-{sc} sources, the requested label is {tc}; the label verifier "
                     + ("keeps only images it judges as class " + str(tc) if active["verify_labels"] else "is OFF, so nothing checks that the label is shown"))
    any_gate = any(active.values())
    rng = np.random.default_rng(gcfg.seed)

    def render(src: np.ndarray, seed: int) -> torch.Tensor:
        return sample_images(model, extractor, ddim, torch.as_tensor(assets.z_cond[src]), torch.as_tensor(y_of(src), dtype=torch.long),
                             torch.as_tensor(assets.sensitive[src], dtype=torch.long), make_noise(len(src), latent_shape, seed),
                             gcfg.cfg_scale, gcfg.ddim_steps, gcfg.sample_batch, device, use_amp)

    need = np.ceil(quota * gcfg.margin).astype(int) if any_gate else quota.copy()
    src = draw_sources(to_src(need), assets.group, rng)
    u8 = render(src, gcfg.seed)
    gates = None
    topup: List[dict] = []

    def gate(u8_, src_, seed_):
        if not any_gate:
            grp = 2 * y_of(src_) + assets.sensitive[src_]
            return {"verified": np.ones(len(src_), bool), "not_mem": np.ones(len(src_), bool), "nn_sim": np.full(len(src_), np.nan, np.float32),
                    "group": grp, "passing": {g: np.flatnonzero(grp == g).tolist() for g in range(4)}}
        feats = compute_features(extractor, u8_, tcfg.feature_resolution, tcfg.feature_batch, device)
        extra_kw = {"y_cond": y_of(src_)} if relabel else {}
        return run_gates(feats, src_, assets, gcfg, sem_dim, active, seed_, mem_thr, **extra_kw)

    gates = gate(u8, src, gcfg.seed)
    for rnd in range(1, gcfg.max_topup_rounds + 1):
        passed = np.array([len(gates["passing"][g]) for g in range(4)])
        short = np.maximum(quota - passed, 0)
        if not short.any():
            break
        generated = np.bincount(gates["group"], minlength=4)
        rate = np.maximum(passed / np.maximum(generated, 1), 0.1)
        extra = np.where(short > 0, np.ceil(short * gcfg.topup_margin / rate), 0).astype(int)
        extra = np.minimum(extra, 3 * np.maximum(quota, 1))
        src_x = draw_sources(to_src(extra), assets.group, np.random.default_rng(gcfg.seed + 100 * rnd))
        u8 = torch.cat([u8, render(src_x, gcfg.seed + 100 * rnd)])
        src = np.concatenate([src, src_x])
        gates = gate(u8, src, gcfg.seed + 100 * rnd)  # re-run on the union: duplicates are judged against everything kept
        topup.append({"round": rnd, "extra_sources_per_cell": extra.tolist(), "short_before": short.tolist()})

    passed = np.array([len(gates["passing"][g]) for g in range(4)])
    achieved = np.minimum(quota, passed)
    shortfall = quota - achieved
    policy = gcfg.shortfall_policy
    preserved = True
    if shortfall.any():
        msg = (f"quality gates left cells short of their quota: quota={quota.tolist()} passed={passed.tolist()} (cell order t0s0,t0s1,t1s0,t1s1)")
        if policy == "raise":
            raise FairSynthError(msg + ". Train the generator longer, raise `margin`/`max_topup_rounds`, relax a gate explicitly, or use another shortfall_policy.")
        if policy == "shrink":
            new_q = shrink_to_feasible(gcfg.composition, int(quota.sum()), counts, passed, gcfg.custom_proportions)
            if new_q.sum() == 0:
                raise FairSynthError(msg + ". Not even one image per requested proportion survived the gates.")
            notes.append(msg + f". shortfall_policy='shrink': returning {int(new_q.sum())} images with the requested proportions instead of {int(quota.sum())}.")
            achieved = new_q
        else:
            notes.append(msg + ". shortfall_policy='report': returning what passed per cell; the composition DEVIATES from the request (complete=False).")
            preserved = False
        logger.warning(notes[-1])
    idx = np.concatenate([np.asarray(gates["passing"][g][:int(c)], dtype=int) for g, c in enumerate(achieved)])
    images = u8[torch.as_tensor(idx)]
    y_out, s_out = y_of(src[idx]), assets.sensitive[src[idx]]
    meta = pd.DataFrame({"target": y_out, "sensitive": s_out, "group": 2 * y_out + s_out, "source_index": src[idx],
                         "source_id": np.asarray(assets.train_ids, dtype=object)[src[idx]], "label_verified": gates["verified"][idx],
                         "nearest_train_similarity": gates["nn_sim"][idx]})
    if relabel:
        meta["source_target"] = assets.target[src[idx]]      # the source's real label (differs from the intended 'target')
    shares_req = plan.shares
    obs = np.bincount(2 * y_out + s_out, minlength=4) / max(len(idx), 1)
    gen_cells = np.bincount(gates["group"], minlength=4)
    funnel = pd.DataFrame({"generated": gen_cells,
                           "label_verified": np.bincount(gates["group"][gates["verified"]], minlength=4),
                           "not_memorised": np.bincount(gates["group"][gates["not_mem"]], minlength=4),
                           "passed_all_gates": passed, "returned": np.bincount(2 * y_out + s_out, minlength=4)},
                          index=["t0_s0", "t0_s1", "t1_s0", "t1_s1"])
    audit = None
    if auditor is not None:
        from .evaluation.fairness import audit_composition
        audit = audit_composition(auditor, images, y_out, s_out)
        probs = audit.pop("_probs")
        meta["audit_target_prob"], meta["audit_sensitive_prob"] = probs[:, 0], probs[:, 1]
    report = GenerationReport(plan=plan, requested_total=int(gcfg.num_images), returned_total=int(len(idx)), quota=quota, achieved=achieved.astype(int),
                              shortfall=shortfall, complete=not shortfall.any(), shortfall_policy=policy, proportions_preserved=preserved,
                              max_share_error=float(np.abs(obs - shares_req).max()) if len(idx) else float("nan"), funnel=funnel,
                              gates_active={**active, "memorization_threshold": mem_thr}, topup=topup, audit=audit, notes=notes)
    meta.attrs["generation_report"] = report
    return images, meta, report
