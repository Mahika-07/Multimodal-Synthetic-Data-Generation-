"""K-fold cross-validation of the full pipeline (first-class, dataset-agnostic).

Per fold ``k``:
  1. split the prepared data into fold-train / fold-test (stratified when feasible, see ``splitting.py``),
  2. fit a NEW synthesizer (same spec and configuration, seed ``random_state + k``) on fold-train only --
     preprocessing, size tier, early-stopping validation split, model and latent bank all come from fold-train,
  3. sample ``n_synthetic`` rows (default ``len(fold-train)``, as in the original), sample seed ``random_state + k``,
  4. evaluate against fold-test with the same metric definitions, classifiers and settings in every fold.

Aggregation: per metric mean, sample std, min, max, number of valid folds, per-fold values and a t-interval
(see ``uncertainty.fold_summary``).  An undefined metric is recorded as ``None`` with its reason and lowers the
valid-fold count; it is never replaced by 0.  Threshold checks are judged on the fold mean (``check_thresholds_cv``).

Differences from the original research implementation's ``run_kfold_experiment``:
  * the original used the TEST fold for early stopping; here early stopping uses a split of the fold-train rows;
  * the original stratified on the label only; ``stratify="target"`` reproduces that, the default ``"auto"`` uses
    the joint (label x sensitive) key when every cell is large enough.
"""

from __future__ import annotations

import copy
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import __version__
from ..config import EvaluationConfig
from ..schema import prepare_frame
from ..utils import dumps, environment_info, get_logger, to_jsonable
from .registry import FAMILY_ORDER, METRICS, REPORT_HIDDEN
from .report import figures_markdown, fmt
from .thresholds import check_thresholds_cv, overall_status
from .uncertainty import describe_fold_ci, fold_summary

log = get_logger("cv")


@dataclass
class CVReport:
    """Cross-validation results (returned by :meth:`TabularSynthesizer.evaluate_cv`).

    Attributes:
        protocol: Splitter, stratification strategy and reason, seeds, fold sizes and test indices.
        configuration: Spec, configuration and evaluation settings used for every fold.
        dataset: Row count, exclusions and target type.
        reproducibility: Package version and environment.
        folds: One entry per fold with sizes, metrics, real-data references, unavailable reasons and acceptance.
        aggregate: ``{metric: summary}`` across folds (mean, std, min, max, valid-fold count, t-interval).
        aggregate_reference: The same for the real-data reference values.
        aggregate_difference: The same for synthetic minus reference.
        aggregate_legacy: The same for the original research implementation's metric definitions (if enabled).
        unavailable: ``{metric: {fold: reason}}`` for metrics undefined in some folds.
        thresholds: Acceptance thresholds.
        acceptance: Per-threshold results judged on fold means.
        acceptance_overall: ``PASS``, ``FAIL`` or ``NOT_EVALUATED``.
        warnings: Warnings for the reader.
        pooled: Statistics pooled over folds (e.g. per-group membership-inference AUCs).
        fold_reports: Full per-fold :class:`EvaluationReport` objects (in memory).
    """

    protocol: dict = field(default_factory=dict)
    configuration: dict = field(default_factory=dict)
    dataset: dict = field(default_factory=dict)
    reproducibility: dict = field(default_factory=dict)
    folds: list = field(default_factory=list)  # per fold: {fold, sizes, metrics, reference, unavailable, acceptance}
    aggregate: dict = field(default_factory=dict)  # metric -> fold_summary (synthetic)
    aggregate_reference: dict = field(default_factory=dict)
    aggregate_difference: dict = field(default_factory=dict)
    aggregate_legacy: dict = field(default_factory=dict)
    unavailable: dict = field(default_factory=dict)  # metric -> {fold: reason}
    thresholds: dict = field(default_factory=dict)
    acceptance: list = field(default_factory=list)
    acceptance_overall: str = "NOT_EVALUATED"
    warnings: list = field(default_factory=list)
    pooled: dict = field(default_factory=dict)  # statistics pooled over all folds (e.g. per-group MIA)
    fold_reports: list = field(default_factory=list)  # full EvaluationReport objects (in memory; optional in JSON)
    figures: dict = field(default_factory=dict)  # {name: path relative to the report} written by the last save()

    # ------------------------------------------------------------------ export
    def summary_frame(self) -> pd.DataFrame:
        """DataFrame with one row per metric: mean, std, valid folds, reference mean and difference."""
        rows = []
        for k, a in self.aggregate.items():
            r = self.aggregate_reference.get(k, {})
            rows.append(
                {
                    "metric": k,
                    "mean": a["mean"],
                    "std": a["std"],
                    "n_valid": a["n_valid"],
                    "n_folds": a["n_folds"],
                    "reference_mean": r.get("mean"),
                    "difference_mean": self.aggregate_difference.get(k, {}).get("mean"),
                }
            )
        return pd.DataFrame(rows).set_index("metric") if rows else pd.DataFrame()

    def to_dict(self, include_fold_reports: bool = False) -> dict:
        """Strict-JSON-ready dict; ``include_fold_reports`` embeds every fold's full report."""
        d = {
            k: getattr(self, k)
            for k in (
                "protocol",
                "configuration",
                "dataset",
                "reproducibility",
                "folds",
                "aggregate",
                "aggregate_reference",
                "aggregate_difference",
                "aggregate_legacy",
                "pooled",
                "unavailable",
                "thresholds",
                "acceptance",
                "acceptance_overall",
                "warnings",
                "figures",
            )
        }
        d["metric_definitions"] = {k: METRICS[k] for k in self.aggregate if k in METRICS}
        d["schema_version"], d["report_type"] = "1.0", "cross_validation"
        if include_fold_reports:
            d["fold_reports"] = [r.to_dict() for r in self.fold_reports]
        return to_jsonable(d)

    def to_json(self, include_fold_reports: bool = False) -> str:
        """JSON string of :meth:`to_dict`."""
        return dumps(self.to_dict(include_fold_reports))

    def pooled_plot_data(self) -> dict | None:
        """Figure data pooled over folds: every real row once (as a held-out row) against all synthetic rows."""
        parts = [r.raw.get("plot_data") for r in self.fold_reports if r.raw.get("plot_data") is not None]
        if not parts:
            return None
        return {
            "holdout": pd.concat([p["holdout"] for p in parts], ignore_index=True),
            "synthetic": pd.concat([p["synthetic"] for p in parts], ignore_index=True),
            "train": None,  # training rows overlap across folds, so they are not pooled
            "numeric": parts[0]["numeric"],
            "categorical": parts[0]["categorical"],
            "order": parts[0].get("order"),
            # membership-attack scores are comparable within a fold; folds are concatenated, as for the pooled
            # per-group AUC in ``pooled["mia_by_group"]``
            "mia": _concat_raw([p.get("mia") for p in parts]),
            "mia_by_group": _concat_raw([p.get("mia_by_group") for p in parts]),
            "min_group_count": parts[0].get("min_group_count", 15),
            "pooled_folds": len(parts),
        }

    def save(self, path: str, include_fold_reports: bool = False, figures="auto") -> dict:
        """Write ``<path>.md``, ``<path>.json`` and, optionally, figures in ``<path>_figures/``.

        Args:
            path: Report path prefix (a ``.md`` / ``.json`` suffix is stripped).
            include_fold_reports: Embed every fold's full report in the JSON.
            figures: ``"auto"`` (default: if matplotlib is installed), ``True`` or ``False``. The distribution and
                correlation figures pool all folds: every real row appears once, as a held-out row, against the
                synthetic rows of all folds. Per-fold figures are available via ``cv.fold_reports[k].save(...)``.

        Returns:
            ``{"markdown": path, "json": path, "figures": {name: path}}``.
        """
        from ..report_figures import resolve_figures_option, write_report_figures

        base, ext = os.path.splitext(path)
        if ext.lower() not in (".md", ".json"):
            base = path
        if os.path.dirname(base):
            os.makedirs(os.path.dirname(base), exist_ok=True)
        out = {"markdown": base + ".md", "json": base + ".json", "figures": {}}
        self.figures = {}
        plot_data = self.pooled_plot_data()
        if plot_data is not None and resolve_figures_option(figures):
            written = write_report_figures(plot_data, base + "_figures")
            out["figures"] = written
            self.figures = {k: os.path.relpath(v, os.path.dirname(os.path.abspath(out["markdown"])))
                            for k, v in written.items()}  # fmt: skip
        with open(out["markdown"], "w") as fh:
            fh.write(self.to_markdown())
        with open(out["json"], "w") as fh:
            fh.write(self.to_json(include_fold_reports))
        log.info(
            "wrote cross-validation report %s and %s (%d figures)", out["markdown"], out["json"], len(out["figures"])
        )
        return out

    def to_markdown(self) -> str:
        """Human-readable Markdown report."""
        p, L = self.protocol, []
        n = p.get("n_splits")
        L += [
            f"# Cross-validation report: `{self.configuration.get('dataset')}` (mode `{self.configuration.get('mode')}`)",
            "",
            f"Protocol: **{n}-fold cross-validation**, {p.get('strategy')} ({p.get('reason')}), random_state "
            f"{p.get('random_state')}. Each fold fits an independent model on that fold's training rows only and is "
            "evaluated on that fold's held-out rows.",
            "",
        ]
        L += [
            "## 1. Executive summary",
            "",
            f"- Acceptance (judged on fold means): **{self.acceptance_overall}**",
        ]
        for k in (
            "mean_ks",
            "tstr_score",
            "tstr_roc_auc",
            "tstr_rmse",
            "demographic_parity_diff",
            "equalized_odds_diff",
            "prediction_mean_gap",
            "mia_auc",
        ):
            if k in self.aggregate:
                a, r = self.aggregate[k], self.aggregate_reference.get(k, {})
                ref = f"; real data {fmt(r.get('mean'))}" if r.get("mean") is not None else ""
                L.append(
                    f"- {METRICS[k]['label']}: synthetic {fmt(a['mean'])} +- {fmt(a['std'])} "
                    f"({a['n_valid']}/{a['n_folds']} valid folds){ref}"
                )
        acts = [f.get("fairness_activity") or {} for f in self.folds]
        if any(a.get("status") for a in acts):
            L.append(
                "- Fairness losses (adversary + MMD + HSIC) in the selected checkpoints: "
                + ", ".join(
                    f"fold {f['fold']}: {a.get('status')}"
                    + (f" ({100 * a['share']:.0f}%)" if a.get("share") is not None else "")
                    for f, a in zip(self.folds, acts)
                )
            )
        L += [
            "",
            "## 2. Folds",
            "",
            "| fold | train rows | held-out rows | model epochs run | acceptance |",
            "|---:|---:|---:|---:|---|",
        ]
        for f in self.folds:
            L.append(
                f"| {f['fold']} | {f['n_train']} | {f['n_test']} | {f.get('epochs_run')} | {f.get('acceptance_overall')} |"
            )
        L += ["", "## 3. Aggregate comparison (mean +- std across folds)", ""]
        ci_pct = int(self.protocol.get("ci_level", 0.95) * 100)
        for fam in FAMILY_ORDER:
            with_ref = fam in ("utility", "fairness")  # real-data values exist only for these families
            head = (
                "| Metric | Real data | Synthetic | Difference | Valid folds |"
                if with_ref
                else "| Metric | Synthetic | Valid folds |"
            )
            L += [
                f"### {fam.capitalize()}",
                "",
                head + f" {ci_pct}% interval (synthetic) |",
                "|---|" + ("---:|" * (4 if with_ref else 2)) + "---|",
            ]
            for k, a in self.aggregate.items():
                if METRICS.get(k, {}).get("family") != fam or k in REPORT_HIDDEN:
                    continue
                r, d = self.aggregate_reference.get(k, {}), self.aggregate_difference.get(k, {})
                ci = a.get("ci")
                ci_txt = "[" + fmt(ci[0]) + ", " + fmt(ci[1]) + "]" if ci else "N/A"
                syn = f"{fmt(a['mean'])} +- {fmt(a['std'])}"
                if with_ref:
                    L.append(
                        f"| {METRICS[k]['label']} | {fmt(r.get('mean'))} +- {fmt(r.get('std'))} | {syn} | "
                        f"{fmt(d.get('mean'))} | {a['n_valid']}/{a['n_folds']} | {ci_txt} |"
                    )
                else:
                    L.append(f"| {METRICS[k]['label']} | {syn} | {a['n_valid']}/{a['n_folds']} | {ci_txt} |")
            L.append("")
        L += [f"Interval method: {describe_fold_ci(self.protocol.get('ci_level', 0.95))}", ""]
        L += [
            "## 4. Per-fold values",
            "",
            "| metric | " + " | ".join(f"fold {f['fold']}" for f in self.folds) + " |",
            "|---|" + "---:|" * len(self.folds),
        ]
        for k, a in self.aggregate.items():
            if k in REPORT_HIDDEN:
                continue
            L.append(f"| {k} | " + " | ".join(fmt(v) for v in a["values"]) + " |")
        L.append("")
        if self.aggregate_legacy:
            L += [
                "## 5. Legacy-definition metrics (for regression comparison with the original implementation)",
                "",
                "| legacy metric | mean | std | valid folds |",
                "|---|---:|---:|---:|",
            ]
            for k, a in self.aggregate_legacy.items():
                L.append(f"| {k} | {fmt(a['mean'])} | {fmt(a['std'])} | {a['n_valid']}/{a['n_folds']} |")
            L.append("")
        pm = self.pooled.get("mia_by_group")
        if pm:
            L += [
                "## 5b. Membership-attack AUC by sensitive group (pooled over folds)",
                "",
                "Every real row is a non-member exactly once (its own held-out fold); members are pooled over folds. "
                "Scores are distances to each fold's own synthetic data.",
                "",
                "| group | members | non-members | AUC | 95% CI |",
                "|---|---:|---:|---:|---|",
            ]
            for g, r in pm["per_group"].items():
                ci = r.get("auc_ci95")
                L.append(
                    f"| {g} | {r['n_members']} | {r['n_nonmembers']} | {fmt(r.get('auc'))} | "
                    f"{'[' + fmt(ci[0]) + ', ' + fmt(ci[1]) + ']' if ci else 'N/A'} |"
                )
            L += [
                "",
                f"Gap {pm.get('gap_groups')}: {fmt(pm.get('auc_gap'))}; 95% CI of the signed difference "
                f"{pm.get('gap_ci95')} -> {'significant' if pm.get('gap_significant') else 'not significant'}.",
                "",
            ]
        L += ["## 6. Acceptance thresholds (judged on fold means)", ""]
        if self.acceptance:
            L += [
                "| constraint | mean | threshold | valid folds | folds satisfying | status | reason |",
                "|---|---:|---:|---:|---:|---|---|",
            ]
            for a in self.acceptance:
                L.append(
                    f"| {a['constraint']} | {fmt(a['value'])} | {fmt(a['threshold'])} | {a['n_valid_folds']}/{a['n_folds']} "
                    f"| {fmt(a['folds_satisfying'])} | **{a['status']}** | {a.get('reason') or ''} |"
                )
        else:
            L.append("No thresholds supplied.")
        L += [
            "",
            "## 7. Evaluation configuration",
            "",
            "```json",
            dumps({"protocol": self.protocol, "evaluation": self.configuration.get("evaluation")})[:4000],
            "```",
            "",
        ]
        L += figures_markdown(self.figures, 8)
        return "\n".join(L)


def _num(v):
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _concat_raw(raws: list) -> dict | None:
    """Concatenate per-record arrays of several folds (``None`` when any fold lacks them)."""
    if not raws or any(r is None for r in raws):
        return None
    return {k: np.concatenate([r[k] for r in raws]) for k in raws[0]}


def pool_group_mia(raws: list, min_count: int, n_bootstrap: int = 200, seed: int = 0) -> dict | None:
    """Per-group MIA AUC pooled over folds (scores within a fold are comparable; folds are concatenated).
    Also a bootstrap CI for the max-min gap between groups (resampling rows within group x membership)."""
    from sklearn.metrics import roc_auc_score

    raws = [r for r in raws if r is not None]
    if not raws:
        return None
    sc = np.concatenate([r["score"] for r in raws])
    mb = np.concatenate([r["member"] for r in raws])
    gr = np.concatenate([r["group"] for r in raws]).astype(str)
    rng = np.random.default_rng(seed + 99)
    per, idx = {}, {}
    for g in sorted(set(gr)):
        a, b = np.flatnonzero((gr == g) & (mb == 1)), np.flatnonzero((gr == g) & (mb == 0))
        row = {"n_members": int(len(a)), "n_nonmembers": int(len(b)), "auc": None, "auc_ci95": None}
        if len(a) >= min_count and len(b) >= min_count:
            y = np.r_[np.ones(len(a)), np.zeros(len(b))]
            row["auc"] = float(roc_auc_score(y, np.r_[sc[a], sc[b]]))
            idx[g] = (a, b, y)
        per[g] = row
    aucs = {g: per[g]["auc"] for g in idx}
    hi = max(aucs, key=aucs.get) if aucs else None
    lo = min(aucs, key=aucs.get) if aucs else None
    boots = {g: [] for g in idx}
    diffs = []
    for _ in range(n_bootstrap):
        vals = {}
        for g, (a, b, y) in idx.items():
            v = roc_auc_score(y, np.r_[sc[rng.choice(a, len(a))], sc[rng.choice(b, len(b))]])
            boots[g].append(v)
            vals[g] = v
        if len(vals) >= 2:
            diffs.append(vals[hi] - vals[lo])  # FIXED order (point-estimate most vs least exposed): can cross 0
    for g in idx:
        per[g]["auc_ci95"] = [float(np.percentile(boots[g], 2.5)), float(np.percentile(boots[g], 97.5))]
    ci = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))] if diffs else None
    return {
        "per_group": per,
        "auc_gap": float(aucs[hi] - aucs[lo]) if len(aucs) >= 2 else None,
        "gap_ci95": ci,
        "gap_groups": [hi, lo] if len(aucs) >= 2 else None,
        "gap_significant": bool(ci is not None and ci[0] > 0),
        "most_exposed_group": hi if len(aucs) >= 2 else None,
        "note": "pooled over folds; gap = AUC(most exposed) - AUC(least exposed); CI = percentile bootstrap of that "
        "signed difference with the group order fixed (rows resampled within group x membership), so it can include 0",
    }


def run_cross_validation(
    template,
    df: pd.DataFrame,
    n_splits: int | None = None,
    random_state: int | None = None,
    config: EvaluationConfig | None = None,
    stratify=None,
    progress: bool = False,
    keep_fold_reports: bool = True,
) -> CVReport:
    """Cross-validate the procedure configured in ``template`` (see :meth:`TabularSynthesizer.evaluate_cv`)."""
    from ..profiling import DatasetProfile
    from ..splitting import make_folds

    ec = copy.deepcopy(config or template.config.evaluation)
    if n_splits is not None:
        ec.n_splits = int(n_splits)
    if stratify is not None:
        ec.stratify = stratify
    ec.validate()
    ec.explain = False  # explanations describe one evaluation; they are not computed per fold
    seed = int(
        random_state
        if random_state is not None
        else (ec.random_state if ec.random_state is not None else template.config.seed)
    )
    rspec = template._rspec
    data, excl = prepare_frame(df, template.spec)
    ttype = (
        "none"
        if rspec.label_is_dummy
        else DatasetProfile(data, rspec, template.config.preprocessing, diagnostics=False).target_type
    )
    folds, info = make_folds(data, rspec, ttype, ec.n_splits, seed, ec.stratify)
    log.info("cross-validation: %d folds on %d rows, stratification %s (%s), seeds %d..%d", ec.n_splits, len(data),
             info["strategy"], info["reason"], seed, seed + ec.n_splits - 1)  # fmt: skip
    user_cols = [c for c in data.columns if c not in rspec.sentinel_columns()]
    rep = CVReport()
    rep.protocol = {
        "name": "cross_validation",
        **info,
        "ci_level": ec.ci_level,
        "seed_per_fold": f"model seed = sample seed = evaluation seed = {seed} + fold",
        "n_synthetic_per_fold": ec.n_synthetic or "len(fold-train)",
        "test_indices": [te.tolist() for _, te in folds]
        if len(data) <= 100_000
        else "omitted (> 100k rows): reproduce with the splitter, strategy and random_state above",
        "index_base": "row positions in the input after dropping rows with a missing label/sensitive value",
    }
    rep.configuration = {
        "dataset": rspec.name,
        "mode": template.mode,
        "spec": template.spec.to_dict(),
        "config": template.config.to_dict(),
        "evaluation": copy.deepcopy(ec).__dict__,
    }
    rep.dataset = {"n_rows": len(data), "exclusions": excl.to_dict(), "target_type": ttype}
    rep.reproducibility = {"package_version": __version__, "environment": environment_info()}
    rep.thresholds = dict(ec.thresholds or {})
    syn_vals, ref_vals, diff_vals, nb_vals = {}, {}, {}, {}
    mia_raws = []
    t0 = time.time()
    for k, (tr, te) in enumerate(folds):
        fs = seed + k
        log.info("cv fold %d/%d started: %d training rows, %d held-out rows", k + 1, ec.n_splits, len(tr), len(te))
        syn = template.clone(seed=fs)
        fold_train, fold_test = data.iloc[tr][user_cols], data.iloc[te][user_cols]
        syn.fit(fold_train)
        n_syn = ec.n_synthetic or len(fold_train)
        synthetic = syn.sample(n=n_syn, seed=fs)
        fr = syn.evaluate(
            holdout=fold_test,
            synthetic=synthetic,
            config=ec,
            seed=fs,
            _protocol={"name": f"cv_fold_{k}", "description": f"fold {k} of {ec.n_splits}-fold CV", "fold": k},
        )
        entry = {
            "fold": k,
            "seed": fs,
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "n_synthetic": int(n_syn),
            "epochs_run": syn.history.get("epochs_run"),
            "fairness_activity": syn.history.get("fairness_activity"),
            "metrics": fr.metrics,
            "reference": fr.reference,
            "unavailable": fr.unavailable,
            "acceptance": fr.acceptance,
            "acceptance_overall": fr.acceptance_overall,
            "warnings": fr.warnings,
            "legacy_metrics": fr.legacy_metrics,
        }
        rep.folds.append(entry)
        mia_raws.append(fr.raw.get("mia_by_group"))
        if keep_fold_reports:
            rep.fold_reports.append(fr)
        for key in set(fr.metrics) | set(syn_vals):
            syn_vals.setdefault(key, [None] * k).append(_num(fr.metrics.get(key)))
            ref_vals.setdefault(key, [None] * k).append(_num(fr.reference.get(key)))
            s_, r_ = _num(fr.metrics.get(key)), _num(fr.reference.get(key))
            diff_vals.setdefault(key, [None] * k).append(None if (s_ is None or r_ is None) else s_ - r_)
            if fr.metrics.get(key) is None:
                rep.unavailable.setdefault(key, {})[k] = fr.unavailable.get(key, "unavailable")
        for key, v in (fr.legacy_metrics or {}).items():
            if key != "error":
                nb_vals.setdefault(key, [None] * k).append(_num(v))
        for d in (nb_vals,):
            for key in d:
                if len(d[key]) < k + 1:
                    d[key].append(None)
        log.info(
            "cv fold %d/%d done (%.0f s): train=%d test=%d mean_ks=%s tstr=%s acceptance=%s", k + 1, ec.n_splits,
            time.time() - t0, len(tr), len(te), fmt(fr.metrics.get("mean_ks")), fmt(fr.metrics.get("tstr_score")),
            fr.acceptance_overall,
        )  # fmt: skip
        if progress:
            print(
                f"[cv] fold {k + 1}/{ec.n_splits} done ({time.time() - t0:.0f}s): "
                f"mean_ks={fmt(fr.metrics.get('mean_ks'))} tstr={fmt(fr.metrics.get('tstr_score'))}"
            )
    rep.pooled["mia_by_group"] = pool_group_mia(
        mia_raws, ec.min_group_size or rspec.min_group_count, ec.n_bootstrap or 200, seed
    )
    order = [k for k in METRICS if k in syn_vals]
    rep.aggregate = {k: fold_summary(syn_vals[k], ec.ci_level) for k in order}
    rep.aggregate_reference = {
        k: fold_summary(ref_vals[k], ec.ci_level) for k in order if any(v is not None for v in ref_vals[k])
    }
    rep.aggregate_difference = {
        k: fold_summary(diff_vals[k], ec.ci_level) for k in order if any(v is not None for v in diff_vals[k])
    }
    rep.aggregate_legacy = {k: fold_summary(v, ec.ci_level) for k, v in sorted(nb_vals.items())}
    unav = {k: sorted(set(v.values()))[0] for k, v in rep.unavailable.items()}
    rep.acceptance = check_thresholds_cv(
        rep.aggregate, rep.thresholds, ec.n_splits, ttype if ttype != "none" else None, ec.min_valid_fold_fraction, unav
    )
    rep.acceptance_overall = overall_status(rep.acceptance)
    rep.protocol["seconds"] = round(time.time() - t0, 1)
    log.info("cross-validation finished: %d folds in %.0f s, acceptance %s", ec.n_splits, rep.protocol["seconds"],
             rep.acceptance_overall)  # fmt: skip
    if len(data) < 1000:
        rep.warnings.append(
            f"only {len(data)} rows: per-fold held-out sets have ~{len(data) // ec.n_splits} rows, so "
            "fairness, utility and privacy estimates are noisy; the fold std is the honest spread"
        )
    partial = [k for k, a in rep.aggregate.items() if 0 < a["n_valid"] < a["n_folds"]]
    if partial:
        rep.warnings.append(f"metrics undefined in some folds (means use valid folds only): {partial}")
    rep.warnings.append(
        "CV evaluates the procedure, not one model: a final model fit on all data is NOT covered by "
        "this held-out evaluation"
    )
    return rep
