"""Named configuration presets ("variants").

Two presets, named after the generator they use. Both apply the same set of options on top of the library defaults:

* synthetic rows keep the real proportions of (label x sensitive group) combinations
  (``generation.anchor_strategy="proportional"``; the library default draws equally many rows per combination);
* the fairness losses reach full strength ``FAIRNESS_RAMP_EPOCHS`` epochs after warm-up and early stopping may only
  keep a model from that epoch on (``fairness.ramp_epochs``, ``training.early_stopping_start_epoch="auto"``);
* the decoder also receives the sensitive attribute, so features that act as proxies of it stay consistent with each
  row's group (``model.decoder_conditions_on_s=True``);
* each synthetic row's group is drawn at random in the real group proportions instead of being copied from a real row
  (``generation.sensitive_strategy="marginal"``);
* after generation, labels are adjusted so they depend less on the group and its proxies
  (``generation.label_repair="proxy"``; binary labels only).

* ``vae``     these options on the neural-network generator (FairVAE).
* ``copula``  the same options on the factor Gaussian copula generator (24 factors, chained gradient-boosting
              target).

``FAIRNESS_RAMP_EPOCHS`` was fixed a
priori (not tuned on any test fold). Group-calibrated noise (``privacy.group_calibration``) is deliberately NOT part of
either preset: in the 3-seed study it did not beat uniform noise at matched utility.

``fairness_off`` (helper below) keeps a preset's generation options but switches the adversary / MMD / HSIC losses off
(strength 0).
"""

from __future__ import annotations

from .config import SynthConfig

FAIRNESS_RAMP_EPOCHS = 50

_VAE = {
    "generation": {"anchor_strategy": "proportional", "sensitive_strategy": "marginal", "label_repair": "proxy"},
    "fairness": {"ramp_epochs": FAIRNESS_RAMP_EPOCHS},
    "training": {"early_stopping_start_epoch": "auto"},
    "model": {"decoder_conditions_on_s": True},
}

VARIANTS = {
    "vae": _VAE,
    # copula_factors=24 and copula_target="gradient_boosting" are the library defaults for this backend
    "copula": {**_VAE, "model": {"decoder_conditions_on_s": True, "backend": "copula"}},
}

#: One-line, plain-language description of every preset (shown by ``fairprivsynth variants``).
VARIANT_DESCRIPTIONS = {
    "vae": (
        "neural-network generator (VAE) with real label/group proportions, fairness losses at full strength in the "
        "kept model, a group-aware decoder, randomly drawn groups and label debiasing"
    ),
    "copula": "the same options on the factor Gaussian copula generator (a statistical model)",
}
if set(VARIANT_DESCRIPTIONS) != set(VARIANTS):  # pragma: no cover - guards edits of the two tables
    raise RuntimeError("VARIANT_DESCRIPTIONS and VARIANTS list different presets")


def variant_config(variant: str, mode: str, seed: int = 42, base: SynthConfig | None = None) -> SynthConfig:
    """Build the configuration of a named variant.

    Args:
        variant: A key of :data:`VARIANTS` (e.g. ``"vae"``, ``"copula"``).
        mode: Operating mode (``none``, ``fairness``, ``privacy``, ``both``).
        seed: Seed.
        base: Configuration to start from (default: library defaults). Not modified.

    Returns:
        A validated :class:`SynthConfig` with the variant's overrides applied on top of ``base``.

    Raises:
        KeyError: If ``variant`` is unknown (kept as ``KeyError`` for backward compatibility).
    """
    if variant not in VARIANTS:
        raise KeyError(f"unknown variant {variant!r}; choose from {list(VARIANTS)}")
    cfg = (base or SynthConfig()).with_overrides(mode=mode, seed=seed)
    for section, opts in VARIANTS[variant].items():
        cfg = cfg.with_overrides(**{section: dict(opts)})
    return cfg.validate()


def fairness_off(cfg: SynthConfig) -> SynthConfig:
    """Return a copy with the in-training fairness losses switched off (strength 0); generation settings are kept."""
    return cfg.with_overrides(fairness={"strength": 0.0}).validate()
