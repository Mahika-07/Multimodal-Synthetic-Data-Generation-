"""Image-quality / fidelity / diversity in a FEATURE space you choose (not Inception-FID unless you pass Inception features).

``frechet_distance`` / ``prdc`` are the fairness notebook's implementations; the ISIC notebook's ``frechet`` and ``prdc`` compute the same
quantities (checked numerically in tests/test_notebook_equivalence.py) and its protocol (PCA projection + a real-vs-real reference
row) is :func:`fidelity_with_reference`.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch

# ------------------------------------------------------------------------------------------------ fidelity / diversity (feature space)
def _psd_sqrt(m):
    w, v = torch.linalg.eigh((m + m.T) / 2)
    return (v * w.clamp_min(0).sqrt()) @ v.T


def frechet_distance(a, b) -> float:
    """Frechet distance between Gaussians fitted to two feature sets, float64, symmetric eigh formulation (no complex arithmetic).
    With Inception features this is the FID; with other features (e.g. DINOv2) it is a different, non-comparable quantity: say which you used.
    Depends on the sample size, so compare sets of equal size only."""
    a, b = (torch.as_tensor(np.asarray(x), dtype=torch.float64) for x in (a, b))
    if len(a) < 2 or len(b) < 2:
        raise ValueError(f"frechet_distance needs at least 2 samples in each set (got {len(a)} and {len(b)}); a covariance cannot be estimated from fewer")
    mu = a.mean(0) - b.mean(0)
    s1, s2 = torch.cov(a.T), torch.cov(b.T)
    r1 = _psd_sqrt(s1)
    inner = r1 @ s2 @ r1
    ev = torch.linalg.eigvalsh((inner + inner.T) / 2)
    return float(mu @ mu + s1.trace() + s2.trace() - 2 * ev.clamp_min(0).sqrt().sum())


def kid(a, b, subsets: int = 100, subset_size: int = 200, seed: int = 0):
    """Kernel distance: unbiased MMD^2 with a cubic polynomial kernel averaged over subsets. Returns (mean, std)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    m, d = min(subset_size, len(a), len(b)), a.shape[1]
    if m < 2:
        return float("nan"), float("nan")
    vals = []
    for _ in range(subsets):
        x, y = a[rng.choice(len(a), m, replace=False)], b[rng.choice(len(b), m, replace=False)]
        kxx, kyy, kxy = ((x @ x.T / d + 1) ** 3, (y @ y.T / d + 1) ** 3, (x @ y.T / d + 1) ** 3)
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))


def prdc(real, fake, k: int = 5) -> dict:
    """Precision / recall (Kynkaanniemi 2019) and density / coverage (Naeem 2020) with k-NN balls."""
    real, fake = torch.as_tensor(real, dtype=torch.float32), torch.as_tensor(fake, dtype=torch.float32)
    if len(real) <= k or len(fake) <= k:
        raise ValueError(f"need more than k={k} samples in both sets")
    d_rf = torch.cdist(real, fake)
    r_real = torch.cdist(real, real).kthvalue(k + 1, dim=1).values
    r_fake = torch.cdist(fake, fake).kthvalue(k + 1, dim=1).values
    inside = d_rf <= r_real[:, None]
    return {"precision": inside.any(0).float().mean().item(), "recall": (d_rf <= r_fake[None, :]).any(1).float().mean().item(),
            "density": (inside.sum(0).float().mean() / k).item(), "coverage": (d_rf.min(1).values <= r_real).float().mean().item()}


def fidelity_report(real_features, fake_features, k: int = 5, kid_subset_size: int = 200, seed: int = 0) -> dict:
    """Frechet distance, KID, precision/recall/density/coverage between two feature sets of the same feature extractor."""
    kid_mean, kid_std = kid(real_features, fake_features, subset_size=kid_subset_size, seed=seed)
    out = {"frechet_distance": frechet_distance(real_features, fake_features), "kid": kid_mean, "kid_std": kid_std,
           "n_real": int(len(real_features)), "n_fake": int(len(fake_features))}
    out.update(prdc(real_features, fake_features, k))
    return out



def fidelity_with_reference(real_a, real_b, fake, pca_components: Optional[int] = 64, k: int = 5, seed: int = 0, pca_fit=None) -> dict:
    """ISIC-notebook protocol: fake (generated from sources in split A) vs real split B, next to the real-A vs real-B reference, in a PCA
    projection fitted on ``pca_fit`` (default: real_a). A synthetic FD far above the reference means the distributions differ."""
    real_a, real_b, fake = (np.asarray(x, dtype=np.float64) for x in (real_a, real_b, fake))
    proj = lambda z: z
    if pca_components:
        from sklearn.decomposition import PCA
        fit = real_a if pca_fit is None else np.asarray(pca_fit)
        pca = PCA(n_components=min(pca_components, fit.shape[0], fit.shape[1]), random_state=seed).fit(fit)
        proj = pca.transform
    ra, rb, fk = proj(real_a), proj(real_b), proj(fake)
    return {"real A vs real B (reference)": {"FD": frechet_distance(ra, rb), **prdc(rb, ra, k)},
            "synthetic vs real B": {"FD": frechet_distance(fk, rb), **prdc(rb, fk, k)}}


def mean_pairwise_cos(E) -> float:
    """Mean off-diagonal cosine of unit-norm embeddings (privacy notebooks' diversity check: similar to real = no collapse)."""
    E = np.asarray(E)
    S = E @ E.T
    return float(S[~np.eye(len(E), dtype=bool)].mean())
