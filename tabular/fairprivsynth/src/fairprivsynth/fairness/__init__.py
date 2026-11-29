"""In-training fairness losses (gradient reversal, conditional MMD, HSIC, scheduler) and the post-generation
proxy-aware label repair (:mod:`fairprivsynth.fairness.repair`).

These mechanisms *encourage* reduced dependence on the sensitive attribute.
"""

from .losses import (
    AdaptiveFairnessScheduler,
    GradientReversal,
    conditional_mmd_loss,
    gaussian_kernel,
    grad_reverse,
    hsic_loss,
    latent_consistency_loss,
    pairwise_mmd,
)

__all__ = [
    "AdaptiveFairnessScheduler",
    "GradientReversal",
    "conditional_mmd_loss",
    "gaussian_kernel",
    "grad_reverse",
    "hsic_loss",
    "latent_consistency_loss",
    "pairwise_mmd",
]
