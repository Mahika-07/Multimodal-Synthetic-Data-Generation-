"""Side-by-side comparison of the four operating modes (and optional extra configs) over seeds.

Every mode in a seed sees the same train/test split. By default ``align_generation`` forces the same sampler
and label strategy for all modes so differences are attributable to the mechanisms rather than to the
original implementation's per-mode legacy generators (privacy-only legacy = noised anchors + classifier labels)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import MODES, SynthConfig
from .evaluation.report import EvaluationReport
from .exceptions import ConfigError
from .spec import DatasetSpec
from .splits import split_data
from .synthesizer import TabularSynthesizer
from .utils import dumps, get_logger

log = get_logger("benchmark")

LOWER_IS_BETTER = {
    "mean_ks": True,
    "mean_tvd": True,
    "correlation_difference": True,
    "demographic_parity_diff": True,
    "equal_opportunity_diff": True,
    "equalized_odds_diff": True,
    "group_mean_gap": True,
    "mia_advantage": True,
    "aia_member_gap": True,
    "tstr_score": False,
    "tstr_f1_macro": False,
    "dcr_ratio_vs_holdout": False,
    "valid_row_fraction": False,
}
GROUPS = {
    "utility": ["tstr_score", "tstr_f1_macro"],
    "fidelity": ["mean_ks", "mean_tvd", "correlation_difference"],
    "fairness": ["demographic_parity_diff", "equal_opportunity_diff", "equalized_odds_diff", "group_mean_gap"],
    "privacy (empirical)": ["mia_advantage", "aia_member_gap", "dcr_ratio_vs_holdout"],
}


def config_for_mode(base: SynthConfig, mode: str) -> SynthConfig:
    """Return a copy of ``base`` switched to ``mode`` (privacy uses the adaptive latent noise)."""
    if mode not in MODES:
        raise ConfigError(f"unknown mode {mode!r}; choose from {MODES}")
    return base.with_overrides(
        fairness={"enabled": mode in ("fairness", "both")},
        privacy={"enabled": mode in ("privacy", "both")},
    )


@dataclass
class ComparisonResult:
    """Result of :func:`compare_modes`.

    Attributes:
        runs: One row per (configuration, seed) with the headline metrics.
        mean: Mean of each metric per configuration across seeds.
        std: Sample standard deviation across seeds (NaN with a single seed).
        reports: ``{(name, seed): EvaluationReport}``.
        n_seeds: Number of seeds.
    """

    runs: pd.DataFrame  # one row per (config, seed), headline metrics
    mean: pd.DataFrame
    std: pd.DataFrame
    reports: dict = field(default_factory=dict)  # (name, seed) -> EvaluationReport
    n_seeds: int = 0

    def tradeoffs(self, baseline: str = "none") -> list:
        """Human-readable differences of every configuration from ``baseline``, flagged when within seed noise."""
        out = []
        if baseline not in self.mean.index:
            return out
        for name in self.mean.index:
            if name == baseline:
                continue
            parts = []
            for grp, keys in GROUPS.items():
                for k in keys:
                    if (
                        k not in self.mean.columns
                        or pd.isna(self.mean.loc[name, k])
                        or pd.isna(self.mean.loc[baseline, k])
                    ):
                        continue
                    d = self.mean.loc[name, k] - self.mean.loc[baseline, k]
                    sd = np.nanmax([self.std.loc[name, k], self.std.loc[baseline, k]]) if self.n_seeds > 1 else np.nan
                    better = (d < 0) == LOWER_IS_BETTER.get(k, True)
                    noise = "" if np.isnan(sd) else (" (within seed noise)" if abs(d) <= sd else "")
                    parts.append(
                        f"{grp}/{k}: {self.mean.loc[baseline, k]:.3g} -> {self.mean.loc[name, k]:.3g} "
                        f"({'better' if better else 'worse'}{noise})"
                    )
            out.append(f"**{name} vs {baseline}**: " + "; ".join(parts))
        return out

    def to_markdown(self) -> str:
        """Markdown table of means (+- std) and trade-offs."""
        cols = [c for g in GROUPS.values() for c in g if c in self.mean.columns] + [
            c for c in ("valid_row_fraction",) if c in self.mean.columns
        ]
        L = [
            f"# Mode comparison ({self.n_seeds} seed(s); mean +- std across seeds)",
            "",
            "| config | " + " | ".join(cols) + " |",
            "|" + "---|" * (len(cols) + 1),
        ]
        for name in self.mean.index:
            cells = []
            for c in cols:
                m, s = self.mean.loc[name, c], self.std.loc[name, c]
                cells.append(
                    "n/a" if pd.isna(m) else (f"{m:.3g}" if pd.isna(s) or self.n_seeds < 2 else f"{m:.3g}+-{s:.2g}")
                )
            L.append(f"| {name} | " + " | ".join(cells) + " |")
        L += [
            "",
            "## Trade-offs relative to `none`",
            "",
            "Differences smaller than the across-seed std are flagged; with few seeds treat all of them as tentative.",
            "",
        ]
        L += [f"- {t}" for t in self.tradeoffs()]
        L += ["", "Privacy columns (mia_advantage, aia_member_gap, dcr_ratio) are attack results on each split."]
        return "\n".join(L)

    def to_json(self) -> str:
        """Strict JSON with means, standard deviations, per-run rows and trade-offs."""
        return dumps(
            {
                "mean": self.mean.to_dict("index"),
                "std": self.std.to_dict("index"),
                "n_seeds": self.n_seeds,
                "runs": self.runs.to_dict("records"),
                "tradeoffs": self.tradeoffs(),
            }
        )


def compare_modes(
    df: pd.DataFrame,
    spec: DatasetSpec,
    base_config: SynthConfig | None = None,
    modes=("none", "fairness", "privacy", "both"),
    seeds=(0, 1, 2),
    test_size: float = 0.25,
    extra_configs: dict | None = None,
    align_generation: bool = True,
    classifiers=None,
) -> ComparisonResult:
    """Compare operating modes (and optional extra configurations) on repeated seeded splits.

    For every seed the data are split once into train / test (:func:`~fairprivsynth.split_data`), and every
    configuration is fit on the same training rows and evaluated on the same test rows.

    Args:
        df: Full table.
        spec: Dataset spec.
        base_config: Configuration the modes are derived from (default: library defaults).
        modes: Modes to compare.
        seeds: One split and model seed per value.
        test_size: Held-out share per split.
        extra_configs: ``{name: SynthConfig}`` compared as well (e.g. a named preset).
        align_generation: Use the same sampler and label strategy for every configuration (instead of the
            per-mode ``auto`` choices), so differences come from the mechanisms.
        classifiers: Downstream models (default: the evaluation config's).

    Returns:
        A :class:`ComparisonResult`.
    """
    base = base_config or SynthConfig()
    configs = {m: config_for_mode(base, m) for m in modes}
    for name, c in (extra_configs or {}).items():
        configs[name] = c
    rows, reports = [], {}
    for seed in seeds:
        split = split_data(df, spec, val_size=0.0, test_size=test_size, seed=seed)
        for name, cfg in configs.items():
            cfg = cfg.with_overrides(seed=int(seed))
            if align_generation and cfg.generation.sampler == "auto":
                cfg = cfg.with_overrides(
                    generation={
                        "sampler": "interpolation" if len(split.train) < 3000 else "jitter",
                        "label_strategy": "hybrid",
                    }
                )
            log.info("compare: %s seed=%s", name, seed)
            syn = TabularSynthesizer(spec, cfg).fit(split.train)
            rep: EvaluationReport = syn.evaluate(holdout=split.test, classifiers=classifiers)
            rows.append({"config": name, "seed": seed, **rep.headline()})
            reports[(name, seed)] = rep
    runs = pd.DataFrame(rows)
    num = (
        runs.drop(columns=["utility_metric"], errors="ignore")
        .apply(pd.to_numeric, errors="coerce")
        .assign(config=runs["config"])
    )
    g = num.drop(columns=["seed"]).groupby("config", sort=False)
    return ComparisonResult(runs, g.mean(), g.std(ddof=1) if len(seeds) > 1 else g.mean() * np.nan, reports, len(seeds))
