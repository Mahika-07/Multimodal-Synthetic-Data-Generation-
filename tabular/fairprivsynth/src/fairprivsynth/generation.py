"""Sampling from a trained generator (FairVAE or copula; the original implementation's three generators, factored into parts).

  latent source   : raw training latents (none / fairness) | adaptively-noised latents (privacy / both)
  latent sampler  : 'interpolation' (anchor + kNN mix, default for n<3000) | 'jitter' (anchor + gaussian
                    jitter; the original implementation called this "gaussian") | 'anchor' (use the anchor latents directly,
                    original implementation's privacy mode)

The *latent bank* (training latents, labels, sensitive values) is built once at fit time. When privacy
noise is on, only the noised bank is kept for sampling, so repeated ``sample()`` calls do not re-noise
(averaging independent re-noisings of the same records would erode the protection).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors

from .config import ANCHOR_STRATEGIES, SynthConfig
from .exceptions import ConfigError
from .privacy.audits import latent_distinguishability_audit
from .privacy.noise import TabularPrivacyModule, resolve_noise_params
from .utils import get_logger

log = get_logger("generation")


@dataclass
class LatentBank:
    """Sampling state built at fit time: one latent per training record with its label and sensitive value.

    Attributes:
        z: Latent codes (noised when ``privatized``).
        y: Encoded labels of the training records.
        s: Encoded sensitive values of the training records.
        privatized: Whether the adaptive latent noise was applied.
        noise_params: Noise parameters used, if any.
    """

    z: np.ndarray
    y: np.ndarray
    s: np.ndarray
    privatized: bool
    noise_params: dict | None = None


def encode_latent(model, x, device) -> np.ndarray:
    """Encode rows to the model's latent mean (no sampling noise)."""
    model.eval()
    with torch.no_grad():
        mu, _ = model.encode(torch.tensor(x, dtype=torch.float32, device=device))
    return mu.cpu().numpy()


def clean_decoder_output(recon: np.ndarray, prep) -> np.ndarray:
    """Hard one-hot the categorical blocks of a decoder output (original helper)."""
    out = recon.copy()
    for sl in prep.categorical_slices:
        block = out[:, sl]
        clean = np.zeros_like(block)
        clean[np.arange(len(block)), np.argmax(block, axis=1)] = 1.0
        out[:, sl] = clean
    return out


def build_latent_bank(
    model, x, y, s, cfg: SynthConfig, dataset_name: str, seed: int, device, prep=None, train_df=None, val_df=None
):
    """Encode the training data and (if the empirical privacy mechanism is on) noise the whole latent.
    Returns ``(bank, artifacts)``; artifacts hold in-memory audit material and are never persisted.

    With ``privacy.group_calibration != "none"`` the noise is scaled per sensitive group (see
    ``privacy.group_calibration``); automatic calibration needs ``prep`` and ``train_df`` (and ``val_df`` for
    ``val_auc``), all of which are TRAINING-side data."""
    z_raw = encode_latent(model, x, device)
    artifacts: dict = {"z_raw": z_raw}
    p = cfg.privacy
    if p.enabled:
        params = resolve_noise_params(dataset_name, p.target_sigma, p.k)
        k = min(params["k"], max(2, len(z_raw) - 1))
        module = TabularPrivacyModule(k=k, target_sigma=params["target_sigma"])
        rng = np.random.default_rng([seed, 7919])
        noise_params = {**params, "k": k}
        if p.noise_shape == "fixed":
            # same draw and the same average scale as the adaptive mechanism, but one scale for every record
            z_np, eps, scale0 = module.noise_components(z_raw, rng)
            scale = np.full_like(scale0, float(scale0.mean()))
            z_priv = z_np + eps * scale
            noise_params["noise_shape"] = "fixed"
        elif p.group_calibration == "none":
            z_priv, scale = module.apply_bounded_noise(z_raw, rng)
        else:
            z_np, eps, scale0 = module.noise_components(z_raw, rng)
            calib = _group_multipliers(
                p,
                model,
                prep,
                z_np,
                eps,
                scale0,
                np.asarray(y),
                np.asarray(s).astype(int),
                cfg,
                seed,
                device,
                train_df,
                val_df,
            )
            names = list(prep.sensitive_categories) if prep is not None else None
            mult = {
                i: float(calib["multipliers"].get(str(names[i]) if names else str(i), 1.0))
                for i in range(len(names) if names else int(np.max(s)) + 1)
            }
            mrow = np.array([mult[int(i)] for i in np.asarray(s).astype(int)], dtype=float).reshape(-1, 1)
            z_priv, scale = z_np + eps * scale0 * mrow, scale0 * mrow
            artifacts["group_calibration_trace"] = calib.pop("trace", None)
            noise_params["group_calibration"] = {"method": p.group_calibration, **calib}
            log.info("group-calibrated noise (%s): multipliers %s", p.group_calibration, calib.get("multipliers"))
        z_priv = z_priv.astype(np.float32)
        artifacts.update(
            z_private=z_priv,
            noise_scale=scale,
            noise_params=noise_params,
            latent_audit=latent_distinguishability_audit(z_raw, z_priv, seed=seed),
        )
        return LatentBank(z_priv, np.asarray(y), np.asarray(s), True, noise_params), artifacts
    return LatentBank(z_raw.astype(np.float32), np.asarray(y), np.asarray(s), False, None), artifacts


def _group_multipliers(p, model, prep, z_np, eps, scale0, y, s, cfg, seed, device, train_df, val_df) -> dict:
    """Per-group noise multipliers (manual, or searched with an exposure measure on training-side data)."""
    from .privacy.group_calibration import calibrate_group_multipliers, nn_ratio_exposure, val_auc_exposure

    if prep is None:
        raise ConfigError("group-calibrated noise needs the fitted preprocessor")
    names = [str(c) for c in prep.sensitive_categories]
    if p.group_calibration == "manual":
        given = {str(k): float(v) for k, v in p.group_sigma_multipliers.items()}
        unknown = sorted(set(given) - set(names))
        if unknown:
            raise ConfigError(f"privacy.group_sigma_multipliers has unknown groups {unknown}; groups are {names}")
        return {"multipliers": {g: given.get(g, 1.0) for g in names}, "reference_group": None}
    if train_df is None:
        raise ConfigError("automatic group calibration needs the training rows (refit the model)")
    method, note = p.group_calibration, None
    g_val = prep.transform_sensitive(val_df) if (val_df is not None and len(val_df)) else None
    if method == "val_auc":
        counts = np.bincount(g_val, minlength=len(names)) if g_val is not None else np.zeros(len(names))
        present = np.bincount(s, minlength=len(names)) > 0
        if g_val is None or counts[present].min() < 10:
            method, note = "nn_ratio", ("val_auc needs >= 10 internal validation rows per group; fell back to nn_ratio")

    def exposure(mrow: np.ndarray) -> dict:
        bank = LatentBank((z_np + eps * scale0 * mrow.reshape(-1, 1)).astype(np.float32), y, s, True, None)
        synth = sample_from_bank(model, prep, bank, len(train_df), seed + 5000, cfg, device)  # common random numbers
        if method == "val_auc":
            return val_auc_exposure(prep, synth, train_df, val_df, s, g_val)
        return nn_ratio_exposure(prep, synth, train_df, s)

    out = calibrate_group_multipliers(s, exposure, list(p.calibration_grid), names)
    out["measure"] = method
    if note:
        out["note"] = note
    return out


def resolve_generation(cfg: SynthConfig, n_bank: int, n_requested: int | None = None) -> dict:
    """Concrete sampler and label strategy for ``auto`` settings.

    The original implementation's privacy mode decodes the noised anchor latents directly ('anchor'). When more rows are requested
    than the bank holds, that would repeat latents and produce exact duplicate rows, so the automatic choice then
    falls back to 'interpolation' (an explicitly requested 'anchor' sampler is kept and noted)."""
    g = cfg.generation
    privacy_only = cfg.privacy.enabled and not cfg.fairness.enabled
    sampler = "jitter" if g.sampler == "gaussian" else g.sampler
    note = None
    if sampler == "auto":
        sampler = "anchor" if privacy_only else ("interpolation" if n_bank < 3000 else "jitter")
        if sampler == "anchor" and n_requested is not None and n_requested > n_bank:
            log.info("privacy-only sampling: %d rows requested from a bank of %d, using 'interpolation' instead of "
                     "'anchor' to avoid repeated rows", n_requested, n_bank)  # fmt: skip
            sampler, note = (
                "interpolation",
                (
                    f"{n_requested} rows requested from a bank of {n_bank}: 'anchor' would "
                    "repeat latents, used 'interpolation' instead"
                ),
            )
    elif sampler == "anchor" and n_requested is not None and n_requested > n_bank:
        note = f"sampler='anchor' with {n_requested} rows from a bank of {n_bank}: rows will repeat"
    label = g.label_strategy
    if label == "auto":
        label = "classifier" if privacy_only else "hybrid"
    out = {"sampler": sampler, "label_strategy": label}
    if note:
        out["note"] = note
    return out


# ----------------------------------------------------------------------------- anchors / mixing
def _proportional_counts(sizes: np.ndarray, n: int) -> np.ndarray:
    """Largest-remainder allocation of ``n`` draws proportional to ``sizes`` (deterministic, sums to n)."""
    raw = n * sizes / sizes.sum()
    base = np.floor(raw).astype(int)
    order = np.argsort(-(raw - base), kind="stable")
    base[order[: n - base.sum()]] += 1
    return base


def sample_anchor_indices(y, s, n, rng, target_type: str = "classification", strategy: str = "balanced"):
    """Stratified (target-bucket x sensitive-group) anchor sampling.

    ``balanced`` (default): equal share per non-empty cell -> rebalances labels and groups.
    ``proportional``: share proportional to each cell's training frequency -> preserves the joint distribution."""
    if target_type == "classification":
        y_bucket = y
    elif len(np.unique(y)) > 1:
        y_bucket = (
            pd.qcut(pd.Series(y), q=min(5, max(2, len(np.unique(y)))), duplicates="drop", labels=False)
            .fillna(0)
            .astype(int)
            .to_numpy()
        )
    else:
        y_bucket = np.zeros(len(y), dtype=int)
    buckets = [np.where((y_bucket == yy) & (s == ss))[0] for yy in np.unique(y_bucket) for ss in np.unique(s)]
    buckets = [b for b in buckets if len(b)]
    if not buckets:
        return rng.choice(np.arange(len(y)), size=n, replace=True)
    if strategy == "proportional":
        counts = _proportional_counts(np.array([len(b) for b in buckets], dtype=float), n)
        sampled = [rng.choice(b, size=c, replace=True) for b, c in zip(buckets, counts) if c > 0]
    elif strategy == "balanced":
        per, rem = n // len(buckets), n % len(buckets)
        sampled = [
            rng.choice(b, size=per + int(i < rem), replace=True)
            for i, b in enumerate(buckets)
            if per + int(i < rem) > 0
        ]
    else:
        raise ConfigError(f"unknown anchor strategy {strategy!r}; choose from {ANCHOR_STRATEGIES}")
    out = np.concatenate(sampled)
    rng.shuffle(out)
    return out


def sample_latent_mixture(z_train, anchors, rng, noise_scale=0.08, k_neighbors=10):
    """Interpolate each anchor latent with a random nearby bank latent and add scaled noise.

    The result is clipped to the 1st-99th percentile of the bank per dimension.
    """
    k = max(1, min(k_neighbors, len(z_train)))
    knn = NearestNeighbors(n_neighbors=k).fit(z_train)
    neighbours = knn.kneighbors(z_train[anchors], return_distance=False)
    chosen = np.array([rng.choice(nb[1:]) if len(nb) > 1 else nb[0] for nb in neighbours])
    z_anchor, z_neigh = z_train[anchors], z_train[chosen]
    alpha = rng.beta(2.0, 2.0, size=(len(anchors), 1))
    z_mix = alpha * z_anchor + (1 - alpha) * z_neigh
    latent_std = np.maximum(z_train.std(axis=0), 1e-3)
    dist = np.linalg.norm(z_anchor - z_neigh, axis=1, keepdims=True)
    z_mix += rng.normal(0, noise_scale * latent_std * (1 + dist), size=z_mix.shape)
    lo, hi = np.percentile(z_train, 1, axis=0), np.percentile(z_train, 99, axis=0)
    return np.clip(z_mix, lo, hi)


def _sample_categorical(probs: np.ndarray, rng) -> np.ndarray:
    u = rng.random((len(probs), 1))
    return np.minimum((np.cumsum(probs, axis=1) > u).argmax(axis=1), probs.shape[1] - 1)


def _y_buckets(y_bank: np.ndarray, target_type: str):
    """Bucketing used for P(s | label): classes, or 5 quantile bins of a continuous target (edges from the bank)."""
    if target_type == "classification":
        return np.asarray(y_bank).astype(int), None
    edges = np.unique(np.quantile(y_bank, [0.2, 0.4, 0.6, 0.8]))
    return np.digitize(y_bank, edges), edges


def sensitive_distribution(bank, n_s: int, target_type: str, strategy: str) -> dict:
    """Group probabilities used by the non-anchor sensitive strategies, estimated from the TRAINING bank only."""
    counts = np.bincount(np.asarray(bank.s).astype(int), minlength=n_s).astype(float)
    if strategy == "uniform":
        present = counts > 0
        return {"marginal": present / present.sum()}
    marginal = counts / counts.sum()
    if strategy == "marginal":
        return {"marginal": marginal}
    yb, edges = _y_buckets(np.asarray(bank.y), target_type)
    table = {}
    for b in np.unique(yb):
        c = np.bincount(np.asarray(bank.s)[yb == b].astype(int), minlength=n_s).astype(float)
        table[int(b)] = c / c.sum() if c.sum() else marginal
    return {"marginal": marginal, "conditional": table, "edges": edges}


def _sample_sensitive(strategy: str, dist: dict, y_final, target_type: str, rng) -> np.ndarray:
    n = len(y_final)
    if strategy in ("marginal", "uniform"):
        return _sample_categorical(np.tile(dist["marginal"], (n, 1)), rng)
    if target_type == "classification":
        yb = np.asarray(y_final).astype(int)
    else:
        yb = np.digitize(np.asarray(y_final, dtype=float), dist["edges"])
    probs = np.vstack([dist["conditional"].get(int(b), dist["marginal"]) for b in yb])
    return _sample_categorical(probs, rng)


def _finish(model, prep, z, cfg, device, rng, label_strategy, y_anchor=None, s_anchor=None, s_dist=None):
    """Labels first, then the sensitive value, then decode (the decoder may be conditioned on s).
    With sensitive_strategy='anchor' and an unconditioned decoder this reproduces the original implementation exactly."""
    model.eval()
    strategy = cfg.generation.sensitive_strategy
    with torch.no_grad():
        z_t = torch.tensor(z, dtype=torch.float32, device=device)
        y_logits = model.y_head(z_t)
        if prep.target_type == "regression":
            y_pred = y_logits.cpu().numpy().reshape(-1)
            y_final = (
                (0.5 * y_pred + 0.5 * y_anchor)
                if label_strategy == "hybrid"
                else (y_anchor if label_strategy == "anchor" else y_pred)
            )
        else:
            y_prob = torch.softmax(y_logits, dim=1).cpu().numpy()
            y_pred, conf = np.argmax(y_prob, axis=1), np.max(y_prob, axis=1)
            y_final = (
                y_pred
                if label_strategy == "classifier"
                else (y_anchor if label_strategy == "anchor" else np.where(conf >= 0.8, y_pred, y_anchor))
            )
        s_final = (
            s_anchor if strategy == "anchor" else _sample_sensitive(strategy, s_dist, y_final, prep.target_type, rng)
        )
        s_t = torch.tensor(np.asarray(s_final).astype(np.int64), device=device)
        recon = model.decode(z_t, s_t).cpu().numpy()
    calibrate = cfg.generation.marginal_calibration
    # With calibration the numeric columns are decoded unrounded, so that calibration ranks the generator's real
    # values (not values already rounded to 0/1, which would all tie); calibration then rounds and stays in range.
    feats = prep.decode_features(
        recon, cfg.generation.enforce_domain and not calibrate, cfg.generation.restore_missingness
    )
    if calibrate:
        feats = prep.calibrate_marginals(feats, rng=rng)
    return prep.assemble(feats, y_final, s_final)


def sample_from_bank(model, prep, bank: LatentBank, n: int, seed: int, cfg: SynthConfig, device) -> pd.DataFrame:
    """Generate ``n`` rows from the latent bank with the configured sampler, label and sensitive strategies."""
    rng = np.random.default_rng(seed)
    if hasattr(model, "reseed"):  # copula backend: decoding randomness tied to this call's seed
        model.reseed(seed)
    r = resolve_generation(cfg, len(bank.z), n)
    anchors = sample_anchor_indices(bank.y, bank.s, n, rng, prep.target_type, cfg.generation.anchor_strategy)
    g = cfg.generation
    if r["sampler"] == "interpolation":
        z = sample_latent_mixture(bank.z, anchors, rng, g.noise_scale, g.k_neighbors)
    elif r["sampler"] == "jitter":
        latent_std = np.maximum(bank.z.std(axis=0), 1e-3)
        z = bank.z[anchors] + rng.normal(0, g.noise_scale * latent_std, size=(len(anchors), bank.z.shape[1]))
    else:  # anchor
        z = bank.z[anchors]
    s_dist = None
    if cfg.generation.sensitive_strategy != "anchor":
        s_dist = sensitive_distribution(bank, prep.n_sensitive, prep.target_type, cfg.generation.sensitive_strategy)
    return _finish(
        model, prep, z, cfg, device, rng, r["label_strategy"], bank.y[anchors], bank.s[anchors], s_dist=s_dist
    )
