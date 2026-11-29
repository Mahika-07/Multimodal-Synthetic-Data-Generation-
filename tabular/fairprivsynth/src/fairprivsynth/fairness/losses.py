"""Fairness mechanisms on the latent code (ported unchanged from the original implementation unless noted):

  * gradient-reversal adversary (adversarial debiasing),
  * target-conditional MMD between sensitive groups,
  * HSIC independence between latent and sensitive attribute,
  * ``AdaptiveFairnessScheduler`` ramping the weights in after a warm-up.

These *encourage* the latent code to be (conditionally) independent of the sensitive attribute; the effect on
downstream decisions is measured by ``evaluation.fairness``.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch.autograd import Function


class GradientReversal(Function):
    """Identity on the forward pass; multiplies the gradient by ``-alpha`` on the backward pass."""

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


def grad_reverse(x, alpha: float = 1.0):
    """Apply the gradient-reversal layer with strength ``alpha``."""
    return GradientReversal.apply(x, alpha)


def gaussian_kernel(x, y, sigma=None):
    """Gaussian kernel matrix between ``x`` and ``y``; bandwidth = median pairwise distance if not given."""
    if sigma is None:
        sigma = torch.clamp(torch.median(torch.cdist(x, y)).detach(), min=1e-3)
    return torch.exp(-(torch.cdist(x, y) ** 2) / (2 * sigma**2))


def pairwise_mmd(z1, z2, legacy_bandwidth: bool = False):
    """Biased MMD^2 with a Gaussian kernel.

    Fix vs the original: the original implementation re-estimated the median bandwidth separately for k(z1,z1), k(z2,z2)
    and k(z1,z2), so the three terms used different kernels (for well-separated groups the estimate could
    even go negative). A single bandwidth from the pooled sample is used here; ``legacy_bandwidth=True``
    restores the original behaviour."""
    if legacy_bandwidth:
        return gaussian_kernel(z1, z1).mean() + gaussian_kernel(z2, z2).mean() - 2 * gaussian_kernel(z1, z2).mean()
    pooled = torch.cat([z1, z2], dim=0)
    sigma = torch.clamp(torch.median(torch.cdist(pooled, pooled)).detach(), min=1e-3)
    return (
        gaussian_kernel(z1, z1, sigma).mean()
        + gaussian_kernel(z2, z2, sigma).mean()
        - 2 * gaussian_kernel(z1, z2, sigma).mean()
    )


def conditional_mmd_loss(
    z, sensitive, y, target_type: str = "classification", n_bins: int = 5, legacy_bandwidth: bool = False
):
    """Mean pairwise MMD between sensitive groups *within* each target bucket, so signal that is
    legitimately correlated with the outcome is not removed."""
    groups = torch.unique(sensitive)
    if len(groups) < 2:
        return torch.tensor(0.0, device=z.device)
    if target_type == "classification":
        bins = y.long()
    else:
        y_np = y.detach().float().cpu().numpy().reshape(-1)
        if len(np.unique(y_np)) < 2:
            bins = torch.zeros_like(y.long())
        else:
            qs = np.unique(np.quantile(y_np, np.linspace(0, 1, n_bins + 1)[1:-1]))
            bins = torch.tensor(
                np.digitize(y_np, qs) if len(qs) else np.zeros_like(y_np, dtype=int), dtype=torch.long, device=z.device
            )
    losses = []
    for b in torch.unique(bins):
        mask = bins == b
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                z1 = z[mask & (sensitive == groups[i])]
                z2 = z[mask & (sensitive == groups[j])]
                if len(z1) >= 2 and len(z2) >= 2:
                    losses.append(pairwise_mmd(z1, z2, legacy_bandwidth))
    return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=z.device)


def hsic_loss(z, s):
    """Biased HSIC with a linear kernel. Binary groups use the original implementation's scalar kernel; with
    >2 groups a one-hot kernel is used (a scalar group index would impose a spurious ordering)."""
    if z.shape[0] < 2:
        return torch.tensor(0.0, device=z.device)
    s = s.long().view(-1)
    if int(s.max().item()) > 1:
        oh = F.one_hot(s).float()
        L = oh @ oh.T
    else:
        sf = s.float().view(-1, 1)
        L = sf @ sf.T
    K = z @ z.T
    n = K.shape[0]
    H = torch.eye(n, device=z.device) - torch.ones(n, n, device=z.device) / n
    return torch.trace(H @ K @ H @ L) / ((n - 1) ** 2)


def latent_consistency_loss(z, mu):
    """MSE between a sampled latent and its (detached) mean; 0 for batches with fewer than two rows."""
    if z.shape[0] < 2:
        return torch.tensor(0.0, device=z.device)
    return F.mse_loss(z, mu.detach())


class AdaptiveFairnessScheduler:
    """Ramp fairness-loss weights up (quadratically) only after a warm-up period."""

    def __init__(
        self, warmup: int = 10, max_adv: float = 1.0, max_mmd: float = 2.0, max_hsic: float = 1.0, ramp_epochs=None
    ):
        self.warmup, self.max_adv, self.max_mmd, self.max_hsic = warmup, max_adv, max_mmd, max_hsic
        self.ramp_epochs = ramp_epochs  # None = original behaviour: ramp until the last epoch

    def weights(self, epoch: int, total_epochs: int) -> dict:
        """Fairness-loss weights at ``epoch``: 0 during warm-up, then a quadratic ramp to the maximum."""
        span = (total_epochs - self.warmup) if self.ramp_epochs is None else self.ramp_epochs
        progress = min(1.0, max(0, (epoch - self.warmup) / max(span, 1))) ** 2
        return {"adv": self.max_adv * progress, "mmd": self.max_mmd * progress, "hsic": self.max_hsic * progress}
