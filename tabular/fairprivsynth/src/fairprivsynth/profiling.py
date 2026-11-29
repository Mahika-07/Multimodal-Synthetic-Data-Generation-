"""Dataset profiling: column plans (used by the preprocessor), diagnostics and recommendations.

The ``DatasetProfile`` class extends the original implementation's profiler (type inference, tiered
missingness plan) with: size tier, missingness structure, class / sensitive-group imbalance,
intersectional cell counts, base-rate gaps, rare categories, correlations, sensitive-attribute
proxies, outliers and duplicate rate. ``recommend()`` turns those diagnostics into
**rule-based heuristics** (not learned or validated predictions).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .cleaning import clean_censored_numeric
from .config import PreprocessingConfig, SynthConfig, apply_size_tier
from .exceptions import SpecError
from .spec import DatasetSpec
from .utils import cramers_v, dumps, get_logger, resolve_positive_label

log = get_logger("profiling")


# --------------------------------------------------------------------------- type inference
def infer_feature_types(
    df: pd.DataFrame,
    label: str,
    sensitive: str,
    ordinal_columns: list,
    categorical=(),
    numerical=(),
    integer_categorical_max_unique=None,
) -> dict:
    """Classify every non-target/sensitive column as continuous / categorical / ordinal.

    Order of precedence: explicit ``ordinal_columns`` > explicit ``categorical`` > explicit ``numerical`` >
    inference.  Inference (original behaviour): bool -> categorical, numeric -> continuous, mostly-numeric
    object columns (incl. censored lab values like '>25.8') -> continuous, everything else -> categorical.
    ``integer_categorical_max_unique`` (default None = off, as in the original implementation) additionally treats an
    integer-valued numeric column with at most that many distinct values as categorical.
    """
    categorical, numerical = set(categorical), set(numerical)
    feature_types = {}
    for col in df.columns:
        if col in (label, sensitive):
            continue
        series = df[col]
        if col in ordinal_columns:
            feature_types[col] = "ordinal"
        elif col in categorical:
            feature_types[col] = "categorical"
        elif col in numerical:
            cleaned, _ = clean_censored_numeric(series)
            nn = series.notna().sum()
            if nn and cleaned.notna().sum() / nn < 0.90:
                raise SpecError(
                    f"column {col!r} was declared numerical but fewer than 90% of its non-missing values "
                    "parse as numbers; declare it categorical or clean it first"
                )
            feature_types[col] = "continuous"
        elif pd.api.types.is_bool_dtype(series):
            feature_types[col] = "categorical"
        elif pd.api.types.is_numeric_dtype(series):
            v = pd.to_numeric(series, errors="coerce").dropna()
            as_cat = (
                integer_categorical_max_unique is not None
                and len(v) > 0
                and np.all(np.isclose(v, np.round(v)))
                and v.nunique() <= integer_categorical_max_unique
            )
            feature_types[col] = "categorical" if as_cat else "continuous"
        else:
            cleaned, _ = clean_censored_numeric(series)
            ratio = cleaned.notna().mean() if len(series) else 0
            feature_types[col] = "continuous" if ratio >= 0.90 else "categorical"
    return feature_types


def detect_target_type(series: pd.Series) -> str:
    """``"regression"`` for a mostly numeric target with many distinct values, else ``"classification"``."""
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().mean() >= 0.90 and series.dropna().nunique() > max(10, int(0.05 * len(series))):
        return "regression"
    return "classification"


def prepare_dataset(df: pd.DataFrame, spec: DatasetSpec) -> pd.DataFrame:
    """Validate the frame, drop rows with a missing label or sensitive attribute (neither a real demographic
    group nor a supervised example) instead of letting them become a spurious '__missing__' group, and add
    sentinel columns for a missing label / sensitive role.  Use :func:`fairprivsynth.schema.prepare_frame` to
    also obtain the :class:`~fairprivsynth.schema.ExclusionReport`."""
    from .schema import prepare_frame

    return prepare_frame(df, spec)[0]


@dataclass
class ColumnPlan:
    """How one feature column is treated: kind (continuous / categorical / ordinal), missing share and tier."""

    name: str
    kind: str  # continuous | categorical | ordinal
    missing_frac: float
    tier: str  # keep | keep_with_indicator | drop
    categories: list | None = None
    ordinal_map: dict | None = None


@dataclass
class Recommendation:
    """One rule-based recommendation (topic, severity ``info`` / ``warning``, message)."""

    topic: str
    severity: str  # info | warning
    message: str


class DatasetProfile:
    """Profile of a (training) dataframe.

    ``n_rows, n_cols, target_type, feature_types, column_plans, dropped_columns`` match the
    original implementation's class; ``diagnostics`` is new.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        spec: DatasetSpec,
        cfg: PreprocessingConfig | None = None,
        diagnostics: bool = True,
        rare_freq: float = 0.01,
    ):
        self.spec = spec
        self.cfg = cfg or PreprocessingConfig()
        self.n_rows, self.n_cols = df.shape
        self.target_type = detect_target_type(df[spec.label])
        self.feature_types = infer_feature_types(
            df,
            spec.label,
            spec.sensitive,
            spec.all_ordinal,
            spec.categorical,
            spec.numerical,
            self.cfg.integer_categorical_max_unique,
        )
        self.missing_frac = {c: float(df[c].isna().mean()) for c in self.feature_types}
        self.column_plans = self._build_column_plans()
        self.dropped_columns = [c for c, p in self.column_plans.items() if p.tier == "drop"]
        self.diagnostics: dict = self._diagnostics(df, rare_freq) if diagnostics else {}

    # ---- planning (original behaviour) -----------------------------------------------------
    def _build_column_plans(self) -> dict:
        high, keep_high = self.cfg.high_missing_threshold, self.cfg.keep_high_missing_columns
        plans = {}
        for col, kind in self.feature_types.items():
            frac = self.missing_frac[col]
            if frac == 0:
                tier = "keep"
            elif frac <= high or keep_high:
                tier = "keep_with_indicator"
            else:
                tier = "drop"
            plans[col] = ColumnPlan(name=col, kind=kind, missing_frac=frac, tier=tier)
        return plans

    def summary(self) -> dict:
        """Row/column counts, target type, dropped columns and columns that get a missing indicator."""
        return {
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "target_type": self.target_type,
            "dropped_high_missing_columns": self.dropped_columns,
            "columns_with_indicator": [c for c, p in self.column_plans.items() if p.tier == "keep_with_indicator"],
        }

    # ---- diagnostics (new) -----------------------------------------------------------------
    def _diagnostics(self, df: pd.DataFrame, rare_freq: float) -> dict:
        spec = self.spec
        d: dict = {}
        _, tier = apply_size_tier(SynthConfig(), self.n_rows)
        d["size"] = {"n_rows": self.n_rows, "n_cols": self.n_cols, "tier": tier}

        # missingness
        feats = list(self.feature_types)
        miss = df[feats].isna()
        groups: dict = {}
        for c in feats:
            if miss[c].any():
                groups.setdefault(tuple(miss[c].to_numpy().tolist()), []).append(c)
        d["missing"] = {
            "overall_frac": float(miss.to_numpy().mean()) if feats else 0.0,
            "columns": {c: f for c, f in self.missing_frac.items() if f > 0},
            "rows_with_any_missing_frac": float(miss.any(axis=1).mean()) if feats else 0.0,
            "block_missing_groups": [g for g in groups.values() if len(g) > 1],
            "dropped_columns": self.dropped_columns,
        }

        kinds = pd.Series(self.feature_types)
        d["columns"] = {
            "n_continuous": int((kinds == "continuous").sum()),
            "n_categorical": int((kinds == "categorical").sum()),
            "n_ordinal": int((kinds == "ordinal").sum()),
            "types": dict(self.feature_types),
            "high_cardinality": [
                c for c, k in self.feature_types.items() if k == "categorical" and df[c].nunique() > 50
            ],
        }

        # target
        y = df[spec.label]
        if self.target_type == "classification":
            counts = y.astype(str).value_counts()
            d["target"] = {
                "type": "classification",
                "n_classes": int(len(counts)),
                "class_counts": counts.to_dict(),
                "imbalance_ratio": float(counts.max() / max(counts.min(), 1)),
                "minority_share": float(counts.min() / counts.sum()),
            }
        else:
            yn = pd.to_numeric(y, errors="coerce")
            d["target"] = {"type": "regression", "std": float(yn.std()), "skew": float(yn.skew())}

        # sensitive groups, intersectional cells, base rates
        sc = df[spec.sensitive].astype(str).value_counts()
        d["sensitive"] = {
            "column": spec.sensitive,
            "group_counts": sc.to_dict(),
            "group_shares": (sc / sc.sum()).round(4).to_dict(),
            "min_group_count": int(sc.min()),
            "imbalance_ratio": float(sc.max() / max(sc.min(), 1)),
            "groups_below_min_group_count": [g for g, n in sc.items() if n < spec.min_group_count],
        }
        if self.target_type == "classification":
            pos = resolve_positive_label(y, spec.positive_label)
            cells = (y.astype(str) + "|" + df[spec.sensitive].astype(str)).value_counts()
            rates = (y == pos).groupby(df[spec.sensitive].astype(str)).mean()
            d["sensitive"]["intersectional_cell_counts"] = cells.to_dict()
            d["sensitive"]["min_intersectional_cell"] = int(cells.min())
            d["sensitive"]["positive_label"] = str(pos)
            d["sensitive"]["base_rates"] = rates.round(4).to_dict()
            d["sensitive"]["base_rate_gap"] = float(rates.max() - rates.min()) if len(rates) > 1 else 0.0
        else:
            yn = pd.to_numeric(y, errors="coerce")
            means = yn.groupby(df[spec.sensitive].astype(str)).mean()
            sd = float(yn.std()) or 1.0
            d["sensitive"]["group_mean_gap_normalized"] = (
                float((means.max() - means.min()) / sd) if len(means) > 1 else 0.0
            )

        # rare categories
        rare = {}
        for c, k in self.feature_types.items():
            if k != "categorical":
                continue
            vc = df[c].astype(str).value_counts(normalize=False)
            n_rare = vc[vc / max(len(df), 1) < rare_freq]
            if len(n_rare):
                rare[c] = {
                    "n_rare": int(len(n_rare)),
                    "n_singletons": int((vc == 1).sum()),
                    "examples": [str(v) for v in n_rare.index[:5]],
                }
        d["rare_categories"] = {"threshold_freq": rare_freq, "columns": rare}

        # correlations + sensitive-attribute proxies
        num_cols = [c for c, k in self.feature_types.items() if k == "continuous"]
        numdf = df[num_cols].apply(pd.to_numeric, errors="coerce") if num_cols else pd.DataFrame()
        high_pairs, max_abs = [], 0.0
        if len(num_cols) > 1:
            corr = numdf.corr().abs()
            for i, a in enumerate(num_cols):
                for b in num_cols[i + 1 :]:
                    v = corr.loc[a, b]
                    if pd.notna(v):
                        max_abs = max(max_abs, float(v))
                        if v >= 0.9:
                            high_pairs.append((a, b, round(float(v), 3)))
        proxies = []
        s_codes = pd.factorize(df[spec.sensitive].astype(str))[0]
        for c in num_cols:
            x = numdf[c]
            if x.notna().sum() > 10 and x.std() > 0:
                r = abs(np.corrcoef(x.fillna(x.median()), s_codes)[0, 1]) if len(np.unique(s_codes)) == 2 else None
                if r is None:  # multi-group: eta^2-style via group means
                    gm = x.groupby(df[spec.sensitive].astype(str)).transform("mean")
                    r = float(np.sqrt(max(0.0, 1 - ((x - gm) ** 2).sum() / max(((x - x.mean()) ** 2).sum(), 1e-12))))
                if r >= 0.3:
                    proxies.append((c, round(float(r), 3)))
        for c, k in self.feature_types.items():
            if k == "categorical" and df[c].nunique() <= 50:
                v = cramers_v(df[c].fillna("__missing__"), df[spec.sensitive])
                if v >= 0.3:
                    proxies.append((c, round(v, 3)))
        d["correlations"] = {
            "max_abs_numeric": max_abs,
            "high_pairs": high_pairs,
            "sensitive_proxies": sorted(proxies, key=lambda t: -t[1]),
        }

        # outliers
        out = {}
        for c in num_cols:
            x = numdf[c].dropna()
            if len(x) < 20 or x.std() == 0:
                continue
            q1, q3 = x.quantile([0.25, 0.75])
            iqr = q3 - q1
            f_iqr = float(((x < q1 - 3 * iqr) | (x > q3 + 3 * iqr)).mean()) if iqr > 0 else 0.0
            f_z = float((((x - x.mean()) / x.std()).abs() > 4).mean())
            if f_iqr > 0.01 or f_z > 0.005:
                out[c] = {"frac_iqr3": f_iqr, "frac_z4": f_z, "skew": float(x.skew())}
        d["outliers"] = out
        d["duplicates"] = {"frac_duplicate_rows": float(df.duplicated().mean())}
        return d

    # ---- recommendations -------------------------------------------------------------------
    def recommend(self) -> list:
        """Rule-based recommendations derived from the diagnostics (heuristics, not validated predictions)."""
        d, spec, recs = self.diagnostics, self.spec, []
        if not d:
            return recs
        n = self.n_rows
        R = lambda t, s, m: recs.append(Recommendation(t, s, m))
        tier = d["size"]["tier"]
        R(
            "size",
            "info",
            f"{n} rows -> '{tier}' tier (default size tiers). Generation sampler: "
            f"{'anchor + kNN latent interpolation' if n < 3000 else 'anchor + latent jitter'}.",
        )
        if n < 200:
            R(
                "size",
                "warning",
                "Very small dataset: fairness, MIA and AIA estimates have wide uncertainty. "
                "Prefer repeated seeds / folds and treat single-run numbers cautiously.",
            )
        if d["missing"]["dropped_columns"]:
            R(
                "missingness",
                "warning",
                f"Columns above the high-missing threshold will be dropped: "
                f"{d['missing']['dropped_columns']}. Set preprocessing.keep_high_missing_columns "
                "for a sensitivity run.",
            )
        if d["missing"]["block_missing_groups"]:
            R(
                "missingness",
                "info",
                f"Columns missing together (block missingness): "
                f"{d['missing']['block_missing_groups']}. If the block is structural (e.g. a test that was not "
                "performed), consider adding an explicit indicator column to the data.",
            )
        t = d["target"]
        if t["type"] == "classification" and t["imbalance_ratio"] >= 5:
            R(
                "class_imbalance",
                "warning",
                f"Class imbalance {t['imbalance_ratio']:.1f}:1. Training uses class-weighted "
                "loss and a stratified sampler, but accuracy is a misleading utility measure; "
                "inspect macro-F1 / ROC-AUC.",
            )
        s = d["sensitive"]
        if s["groups_below_min_group_count"]:
            R(
                "sensitive_groups",
                "warning",
                f"Groups {s['groups_below_min_group_count']} have fewer than "
                f"{spec.min_group_count} rows: they are excluded from fairness gaps and "
                "their statistics are unreliable.",
            )
        if s["imbalance_ratio"] >= 4:
            R(
                "sensitive_groups",
                "info",
                f"Sensitive-group imbalance {s['imbalance_ratio']:.1f}:1; training uses a "
                "(label x group)-stratified sampler.",
            )
        if s.get("base_rate_gap", 0) >= 0.10:
            R(
                "fairness",
                "info",
                f"Real data already has a base-rate gap of {s['base_rate_gap']:.2f} across groups. "
                "A demographic-parity constraint tighter than this will cost accuracy by construction; "
                "equal opportunity / equalized odds may be a better target.",
            )
        if d["correlations"]["sensitive_proxies"]:
            R(
                "fairness",
                "warning",
                "Features associated with the sensitive attribute (proxies): "
                f"{d['correlations']['sensitive_proxies'][:5]}. The fairness losses act on the latent "
                "code, so decoded proxy features may still carry group information.",
            )
        if d["rare_categories"]["columns"]:
            R(
                "privacy",
                "warning",
                f"Rare categories in {list(d['rare_categories']['columns'])[:5]}: rare "
                "combinations raise membership/attribute-inference risk.",
            )
        if d["duplicates"]["frac_duplicate_rows"] > 0.05:
            R(
                "privacy",
                "warning",
                f"{100 * d['duplicates']['frac_duplicate_rows']:.1f}% duplicate rows: nearest-neighbour "
                "distance ratios and MIA non-member sets can be distorted by duplicates.",
            )
        if d["outliers"]:
            R(
                "outliers",
                "info",
                f"Outliers in {list(d['outliers'])[:5]}: decoded values are clipped to the fit-time "
                "range (generation.enforce_domain); the adaptive noise scale is capped at the 95th "
                "percentile of local density.",
            )
        if d["correlations"]["high_pairs"]:
            R("correlations", "info", f"Highly correlated numeric pairs: {d['correlations']['high_pairs'][:3]}.")
        return recs

    def suggested_modes(self) -> dict:
        """Which of the four modes look relevant (heuristic; the benchmark is the actual test)."""
        d = self.diagnostics
        out = {"none": "baseline - always run for comparison"}
        s = d.get("sensitive", {})
        if (
            s.get("base_rate_gap", s.get("group_mean_gap_normalized", 0)) >= 0.05
            or d["correlations"]["sensitive_proxies"]
        ):
            out["fairness"] = "group base-rate gap or sensitive-attribute proxies present"
        if self.n_rows < 5000 or d["rare_categories"]["columns"] or d["duplicates"]["frac_duplicate_rows"] > 0.05:
            out["privacy"] = "small data / rare categories / duplicates raise re-identification risk"
        if "fairness" in out and "privacy" in out:
            out["both"] = "both fairness and privacy indicators present"
        return out

    def recommended_config(self, base: SynthConfig | None = None) -> tuple:
        """Size-tiered config (copy of ``base``) plus human-readable notes. Does NOT enable
        fairness/privacy for you -- that stays an explicit user choice."""
        cfg, tier = apply_size_tier(base or SynthConfig(), self.n_rows)
        notes = [
            f"size tier {tier}: latent_dim={cfg.model.latent_dim}, hidden_dim={cfg.model.hidden_dim}, "
            f"epochs={cfg.training.epochs}, batch_size={cfg.training.batch_size}"
        ]
        return cfg, notes

    def report(self) -> dict:
        """Summary, diagnostics, recommendations and suggested modes as one dict."""
        return {
            "summary": self.summary(),
            "diagnostics": self.diagnostics,
            "recommendations": [r.__dict__ for r in self.recommend()],
            "suggested_modes": self.suggested_modes() if self.diagnostics else {},
            "note": "Recommendations are rule-based heuristics, not validated predictions.",
        }

    def to_json(self) -> str:
        """JSON string of :meth:`report`."""
        return dumps(self.report())


def profile_dataset(df: pd.DataFrame, spec: DatasetSpec, cfg: PreprocessingConfig | None = None) -> DatasetProfile:
    """Convenience wrapper: drop unusable rows, then profile."""
    profile = DatasetProfile(prepare_dataset(df, spec), spec, cfg)
    log.info("[%s] profiled %d rows x %d columns: target %s, %d recommendation(s)", spec.name, profile.n_rows,
             profile.n_cols, profile.target_type, len(profile.recommend()))  # fmt: skip
    return profile
