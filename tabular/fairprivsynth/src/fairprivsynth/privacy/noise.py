"""Adaptive bounded latent noise (original implementation's ``TabularPrivacyModule``).

Noise for each latent point is Gaussian with scale proportional to the point's local density
(mean distance to its k nearest latent neighbours, capped at the 95th percentile). Its effect is measured with the
attack diagnostics in ``evaluation.privacy``.
"""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors

# Per-dataset presets ported from the original implementation's CONFIG["privacy"]["per_dataset"].
PRIVACY_PRESETS = {
    "adult": {"target_sigma": 0.05, "k": 10},
    "compas": {"target_sigma": 0.05, "k": 10},
    "german": {"target_sigma": 0.09, "k": 15},
    "cirrhosis": {"target_sigma": 0.15, "k": 25},
    "heart": {"target_sigma": 0.12, "k": 20},
}
DEFAULT_SIGMA, DEFAULT_K = 0.05, 10


def resolve_noise_params(dataset_name: str, target_sigma: float | None, k: int | None) -> dict:
    """Noise parameters: explicit values win, else the preset for ``dataset_name``, else ``(0.05, 10)``."""
    preset = PRIVACY_PRESETS.get(dataset_name, {"target_sigma": DEFAULT_SIGMA, "k": DEFAULT_K})
    return {
        "target_sigma": preset["target_sigma"] if target_sigma is None else float(target_sigma),
        "k": preset["k"] if k is None else int(k),
    }


class TabularPrivacyModule:
    """Adaptive bounded Gaussian noise on latent codes.

    Each latent ``z_i`` receives ``N(0, s_i^2 I)`` noise with ``s_i = target_sigma * min(d_i, P95(d))``, where
    ``d_i`` is the mean distance of ``z_i`` to its ``k`` nearest latent neighbours (itself included, as in the
    original method).

    Args:
        k: Neighbourhood size for the local-density estimate.
        target_sigma: Base noise multiplier; 0 disables the noise.
    """

    def __init__(self, k: int = 10, target_sigma: float = 0.05):
        self.k = k
        self.target_sigma = target_sigma
        self.neighbor_model = NearestNeighbors(n_neighbors=k)

    def noise_components(self, z, rng: np.random.Generator | None = None):
        """Return ``(z, eps, adaptive_scale)`` with ``eps ~ N(0, I)``; the added noise is ``eps * adaptive_scale``.

        :meth:`apply_bounded_noise` uses exactly these components, so ``z + eps * scale * m`` with ``m = 1``
        reproduces it (group calibration varies ``m`` per row with common random numbers).

        Args:
            z: Latent codes, array or tensor of shape ``(n, latent_dim)``.
            rng: Random generator (pass one for reproducibility).
        """
        rng = rng if rng is not None else np.random.default_rng()
        z_np = z if isinstance(z, np.ndarray) else z.detach().cpu().numpy()
        if self.target_sigma == 0:
            return z_np, np.zeros_like(z_np), np.zeros((len(z_np), 1))
        k = min(self.k, len(z_np))
        self.neighbor_model.set_params(n_neighbors=k)
        self.neighbor_model.fit(z_np)
        distances, _ = self.neighbor_model.kneighbors(z_np)
        local_density = np.mean(distances, axis=1).reshape(-1, 1)
        max_scale = np.percentile(local_density, 95)
        adaptive_scale = np.clip(local_density, 0, max_scale) * self.target_sigma
        return z_np, rng.normal(0.0, 1.0, size=z_np.shape), adaptive_scale

    def apply_bounded_noise(self, z, rng: np.random.Generator | None = None, multipliers=None):
        """Noise the latent codes and return ``(z_private, adaptive_scale)``.

        Args:
            z: Latent codes, array or tensor of shape ``(n, latent_dim)``.
            rng: Random generator. Pass one for reproducibility (the original research implementation used the global NumPy RNG).
            multipliers: Optional per-row factors that scale each row's noise (group-calibrated noise). ``None``
                reproduces the original mechanism exactly.
        """
        rng = rng if rng is not None else np.random.default_rng()
        z_np = z if isinstance(z, np.ndarray) else z.detach().cpu().numpy()
        if self.target_sigma == 0:
            return z_np.copy(), np.zeros((len(z_np), 1))
        z_np, eps, scale = self.noise_components(z_np, rng)
        if multipliers is not None:
            scale = scale * np.asarray(multipliers, dtype=float).reshape(-1, 1)
        return z_np + eps * scale, scale
