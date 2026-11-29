"""Privacy-noise trade-off: utility, fairness, fidelity and empirical privacy at several latent-noise levels.

The sweep re-noises the latent bank of an already fitted model with
:meth:`~fairprivsynth.TabularSynthesizer.with_privacy_noise` at each ``target_sigma`` (no retraining) and evaluates
every noised copy on the same held-out rows with the same seed. It answers "how much utility and fairness does
more latent noise cost, and how much does it lower the membership-attack AUC?".

A model loaded from disk cannot be re-noised (its training rows are not saved).
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass, field

import pandas as pd

from ..utils import get_logger

log = get_logger("tradeoff")

#: Noise multipliers swept by default (``target_sigma``); the fitted model's own level is added when missing.
DEFAULT_NOISE_LEVELS = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0)

#: Report metrics recorded at every level, by panel of the trade-off figure.
TRADEOFF_METRICS = {
    "privacy": ("mia_auc", "mia_auc_group_gap", "dcr_ratio_vs_holdout"),
    "utility": ("tstr_score",),
    "fairness": ("demographic_parity_diff", "equalized_odds_diff"),
    "fidelity": ("mean_ks", "mean_tvd"),
}

NOTE = (
    "Each level re-noises the fitted model's latent bank (no retraining) and is evaluated on the same held-out rows "
    "with the same seed, without bootstrap intervals."
)


@dataclass
class NoiseTradeoff:
    """Metrics of one model at several latent-noise levels.

    Attributes:
        rows: One dict per level: ``target_sigma`` plus the metrics in :data:`TRADEOFF_METRICS` (``None`` when
            unavailable).
        reference: Real-data reference values of the same metrics (model trained on real rows), where defined.
        current_target_sigma: Noise level of the fitted model itself (``0.0`` when it was fitted without latent
            noise).
        k: Neighbourhood size of the local-density estimate used at every level.
        note: How the sweep was run and what it does not show.
    """

    rows: list = field(default_factory=list)
    reference: dict = field(default_factory=dict)
    current_target_sigma: float | None = None
    k: int | None = None
    note: str = NOTE

    def to_frame(self) -> pd.DataFrame:
        """One row per noise level."""
        return pd.DataFrame(self.rows)

    def to_dict(self) -> dict:
        """Plain dict (JSON-serialisable)."""
        return {"rows": self.rows, "reference": self.reference, "current_target_sigma": self.current_target_sigma,
                "k": self.k, "metrics": {k: list(v) for k, v in TRADEOFF_METRICS.items()}, "note": self.note}  # fmt: skip

    def plot(self, out_path: str, dpi: int = 120) -> str | None:
        """Write the trade-off figure (needs matplotlib); see :func:`fairprivsynth.report_figures.plot_noise_tradeoff`."""
        from ..report_figures import plot_noise_tradeoff

        return plot_noise_tradeoff(self.to_dict(), out_path, dpi=dpi)


def tradeoff_markdown(tradeoff: dict, section: int) -> list:
    """Markdown lines of the "Privacy-noise trade-off" section of a report (empty when absent)."""
    if not tradeoff:
        return []
    lines = [f"## {section}. Privacy-noise trade-off", ""]
    if tradeoff.get("skipped"):
        return lines + [f"Not computed: {tradeoff['skipped']}", ""]
    from .registry import REPORT_HIDDEN

    cols = [
        m
        for ms in TRADEOFF_METRICS.values()
        for m in ms
        if m not in REPORT_HIDDEN and any(r.get(m) is not None for r in tradeoff["rows"])
    ]
    lines += ["| target_sigma | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    ref = tradeoff.get("reference") or {}
    if any(ref.get(c) is not None for c in cols):
        lines.append("| real-data reference | " + " | ".join(_fmt(ref.get(c)) for c in cols) + " |")
    cur = tradeoff.get("current_target_sigma")
    for r in tradeoff["rows"]:
        s = r["target_sigma"]
        label = f"**{s:g}** (fitted model's level)" if cur is not None and abs(s - cur) < 1e-12 else f"{s:g}"
        lines.append(f"| {label} | " + " | ".join(_fmt(r.get(c)) for c in cols) + " |")
    return lines + ["", tradeoff.get("note", NOTE), ""]


def _fmt(v) -> str:
    return "—" if v is None else f"{v:.3f}"


def noise_tradeoff(
    synthesizer,
    levels: Sequence[float] = DEFAULT_NOISE_LEVELS,
    config=None,
    seed: int | None = None,
    **evaluate_kwargs,
) -> NoiseTradeoff:
    """Evaluate a fitted model at several latent-noise levels without retraining.

    Args:
        synthesizer: A fitted :class:`~fairprivsynth.TabularSynthesizer` with its training rows in memory.
        levels: ``target_sigma`` values (noise multipliers, >= 0). The fitted model's own level is added if missing.
        config: Evaluation settings (default: the model's; bootstrap intervals are switched off for the sweep).
        seed: Evaluation seed, the same for every level.
        **evaluate_kwargs: Passed to :meth:`TabularSynthesizer.evaluate` for every level (e.g. ``holdout=`` or
            ``original=`` so that the sweep uses the same held-out rows as the main evaluation).

    Returns:
        A :class:`NoiseTradeoff`.

    Raises:
        ConfigError: For a negative level.
        NotFittedError: Before ``fit`` or after ``load`` (the training rows are not saved).
    """
    from ..exceptions import ConfigError

    if any(float(s) < 0 for s in levels):
        raise ConfigError(f"noise levels must be >= 0, got {list(levels)}")
    synthesizer._check()
    params = getattr(synthesizer.bank, "noise_params", None) or {}
    privatized = bool(getattr(synthesizer.bank, "privatized", False))
    current = float(params.get("target_sigma", 0.0)) if privatized else 0.0
    k = params.get("k")
    grid = sorted({round(float(s), 12) for s in levels} | {round(current, 12)})
    ec = copy.deepcopy(config or synthesizer.config.evaluation)
    ec.n_bootstrap = 0
    log.info("[%s] privacy-noise trade-off over target_sigma=%s (k=%s)", synthesizer._rspec.name, grid, k)
    out = NoiseTradeoff(current_target_sigma=current, k=k)
    names = [m for ms in TRADEOFF_METRICS.values() for m in ms]
    for sigma in grid:
        noisy = synthesizer.with_privacy_noise(target_sigma=sigma, k=k)
        rep = noisy.evaluate(config=ec, seed=seed, **evaluate_kwargs)
        row = {"target_sigma": sigma}
        row.update({m: rep.metrics.get(m) for m in names})
        out.rows.append(row)
        if not out.reference:
            out.reference = {m: rep.reference.get(m) for m in names if rep.reference.get(m) is not None}
        log.info("[%s] target_sigma=%g: mia_auc=%s, tstr_score=%s", synthesizer._rspec.name, sigma,
                 _fmt(row.get("mia_auc")), _fmt(row.get("tstr_score")))  # fmt: skip
    return out
