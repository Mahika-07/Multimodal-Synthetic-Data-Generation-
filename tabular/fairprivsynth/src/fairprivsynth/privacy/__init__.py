"""Privacy mechanisms.

* :mod:`~fairprivsynth.privacy.noise` -- adaptive latent noise.
* :mod:`~fairprivsynth.privacy.audits` and :mod:`~fairprivsynth.privacy.group_calibration` -- latent audit and
  per-group noise calibration.
"""

from .audits import latent_distinguishability_audit, run_membership_inference_audit
from .noise import PRIVACY_PRESETS, TabularPrivacyModule, resolve_noise_params

__all__ = [
    "latent_distinguishability_audit",
    "run_membership_inference_audit",
    "PRIVACY_PRESETS",
    "TabularPrivacyModule",
    "resolve_noise_params",
]
