"""The two fairness regularisers of the selected method, ported from the notebook with unchanged mathematics.

1. Conditional MMD:  sum_y MMD^2( Z | S=1, Y=y ;  Z | S=0, Y=y )   (unbiased estimator, multi-scale RBF kernel, FIXED normalisation
   statistics and bandwidth taken once from a reference (lambda = 0) encoder: :class:`MMDProtocol`).
2. Soft equalized odds: (TPR_0 - TPR_1)^2 + (FPR_0 - FPR_1)^2 on the soft predictions sigmoid(head(z)) of the encoder's target head,
   estimated on the class/group-balanced estimation batch.

Convention: y = 1 is the positive target class; s in {0, 1} are the two sensitive groups.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
import torch


def sq_dists(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.pow(2).sum(1, keepdim=True) + b.pow(2).sum(1) - 2 * a @ b.T).clamp_min(0)


def standardize(z: torch.Tensor, mu: Optional[torch.Tensor] = None, sd: Optional[torch.Tensor] = None) -> torch.Tensor:
    """With (mu, sd): fixed-statistics normalisation (the MMD protocol). Without: batch statistics (diagnostics only)."""
    if mu is None:
        mu, sd = z.mean(0, keepdim=True), z.std(0, keepdim=True)
    return (z - mu) / (sd + 1e-6)


def rbf_kernel(a: torch.Tensor, b: torch.Tensor, sigma2s: Sequence[float]) -> torch.Tensor:
    return sum(torch.exp(-sq_dists(a, b) / (2 * s2)) for s2 in sigma2s)


def mmd2_unbiased(x: torch.Tensor, y: torch.Tensor, sigma2s: Sequence[float]) -> torch.Tensor:
    """Unbiased MMD^2 (diagonal removed); can be slightly negative for near-identical samples."""
    kxx, kyy, kxy = rbf_kernel(x, x, sigma2s), rbf_kernel(y, y, sigma2s), rbf_kernel(x, y, sigma2s)
    m, n = len(x), len(y)
    return ((kxx.sum() - kxx.diagonal().sum()) / (m * (m - 1)) + (kyy.sum() - kyy.diagonal().sum()) / (n * (n - 1)) - 2 * kxy.mean())


@torch.no_grad()
def median_sigma2s(z: torch.Tensor, factors: Sequence[float], max_n: int = 2000, seed: int = 42) -> List[float]:
    z = torch.as_tensor(z, dtype=torch.float32)
    if len(z) > max_n:
        g = torch.Generator().manual_seed(seed)
        z = z[torch.randperm(len(z), generator=g)[:max_n].to(z.device)]
    d2 = sq_dists(z, z)
    pos = d2[d2 > 0]
    if pos.numel() == 0:
        raise ValueError("all reference representations are identical: cannot set an MMD bandwidth (is the reference encoder degenerate?)")
    med = pos.median().clamp_min(1e-6)
    return [float(med * f) for f in factors]


@dataclass
class MMDProtocol:
    """Fixed per-dimension statistics (mu, sd) and kernel bandwidths used by the MMD loss AND every MMD evaluation.

    Obtained once from the reference (lambda_fair = lambda_eo = 0) encoder's eval-mode representation of the TRAIN images. Consequence
    (kept from the notebook): with fixed statistics the MMD is not scale-invariant, so an encoder could lower it by shrinking z. Check
    ``z_scale_vs_reference`` in the fit report together with the leakage probes.
    """
    mu: torch.Tensor
    sd: torch.Tensor
    sigma2s: List[float]

    @classmethod
    @torch.no_grad()
    def fix(cls, z_ref, factors: Sequence[float] = (0.25, 1.0, 4.0), device: Optional[torch.device] = None, seed: int = 42) -> "MMDProtocol":
        z_ref = torch.as_tensor(z_ref, dtype=torch.float32)
        mu, sd = z_ref.mean(0, keepdim=True), z_ref.std(0, keepdim=True)
        sig = median_sigma2s(standardize(z_ref, mu, sd), factors, seed=seed)
        return cls(mu.to(device) if device else mu, sd.to(device) if device else sd, sig)

    def to(self, device) -> "MMDProtocol":
        return MMDProtocol(self.mu.to(device), self.sd.to(device), list(self.sigma2s))

    def state(self) -> dict:
        return {"mu": self.mu.cpu(), "sd": self.sd.cpu(), "sigma2s": torch.tensor(self.sigma2s, dtype=torch.float64)}

    @classmethod
    def from_state(cls, st: dict, device=None) -> "MMDProtocol":
        p = cls(st["mu"].float(), st["sd"].float(), [float(x) for x in st["sigma2s"]])
        return p.to(device) if device else p


def conditional_mmd_loss(z: torch.Tensor, y: torch.Tensor, s: torch.Tensor, protocol: MMDProtocol, min_per_group: int = 2) -> torch.Tensor:
    """sum over y in {0,1} of MMD^2(Z | S=1, Y=y ; Z | S=0, Y=y). Conditional on Y so target information is kept.
    A class with fewer than ``min_per_group`` samples in either group contributes no term."""
    z = standardize(z, protocol.mu, protocol.sd)
    terms = []
    for c in (0, 1):
        z1, z0 = z[(y == c) & (s == 1)], z[(y == c) & (s == 0)]
        if len(z1) >= min_per_group and len(z0) >= min_per_group:
            terms.append(mmd2_unbiased(z1, z0, protocol.sigma2s))
    return torch.stack(terms).sum() if terms else z.sum() * 0.0


@torch.no_grad()
def conditional_mmd_eval(z, y, s, protocol: MMDProtocol, max_per_cell: int = 400, seed: int = 42) -> float:
    """Held-out estimate with the SAME estimator, statistics and bandwidth as the training loss. Groups are sub-sampled without replacement.
    Returns NaN if some cell has fewer than 2 samples."""
    rng = np.random.default_rng(seed)
    z = torch.as_tensor(z, dtype=torch.float32)
    z = standardize(z, protocol.mu.to(z.device), protocol.sd.to(z.device))
    y, s = np.asarray(y), np.asarray(s)
    total = 0.0
    for c in (0, 1):
        ix1, ix0 = np.flatnonzero((y == c) & (s == 1)), np.flatnonzero((y == c) & (s == 0))
        if len(ix1) < 2 or len(ix0) < 2:
            return float("nan")
        a, b = (z[torch.as_tensor(rng.choice(ix, min(len(ix), max_per_cell), replace=False))] for ix in (ix1, ix0))
        total += mmd2_unbiased(a, b, protocol.sigma2s).item()
    return total


def soft_eo_penalty(prob: torch.Tensor, y: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Differentiable equalized-odds surrogate on soft predictions p = sigmoid(logit):
        (TPR_0 - TPR_1)^2 + (FPR_0 - FPR_1)^2,  soft TPR_g = mean p over (y=1, s=g),  soft FPR_g = mean p over (y=0, s=g).
    A (y, s) cell that is empty in the batch contributes no term. Gradients flow penalty -> p -> head -> z -> encoder."""
    terms = []
    for yy in (1, 0):
        p0, p1 = prob[(y == yy) & (s == 0)], prob[(y == yy) & (s == 1)]
        if len(p0) > 0 and len(p1) > 0:
            terms.append((p0.mean() - p1.mean()) ** 2)
    return torch.stack(terms).sum() if terms else prob.sum() * 0.0
