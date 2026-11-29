"""Generator backends: :class:`FairVAE` (default) and the factor Gaussian copula
(:mod:`fairprivsynth.models.copula`).
"""

from .vae import FairVAE, LinearSCM

__all__ = ["FairVAE", "LinearSCM"]
