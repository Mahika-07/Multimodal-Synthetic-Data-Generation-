"""Structured evaluation report (Markdown + strict JSON)."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

from ..utils import dumps, get_logger, to_jsonable
from .registry import FAMILY_ORDER, METRICS, REPORT_HIDDEN, describe

SCHEMA_VERSION = "1.0"
log = get_logger("report")


def _trim(lines: list) -> list:
    """Drop leading and trailing blank lines."""
    lines = list(lines)
    while lines and lines[0] == "":
        lines.pop(0)
    while lines and lines[-1] == "":
        lines.pop()
    return lines


def figures_markdown(figures: dict, section: int, numbered: bool = False) -> list:
    """Markdown lines of the "Figures" section (empty when no figures were written)."""
    from ..report_figures import FIGURE_CAPTIONS, FIGURE_TITLES

    if not figures:
        return []
    lines = [f"## {section}. Figures", ""]
    for i, (name, rel) in enumerate(figures.items(), start=1):
        if numbered:
            lines += [f"**Figure {i}. {FIGURE_TITLES.get(name, name)}**", ""]
        lines += [f"![{name}]({rel.replace(os.sep, '/')})", "", FIGURE_CAPTIONS.get(name, ""), ""]
    return lines


def _g(d, *path, default=None):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return default
        d = d[p]
    return d


def fmt(v, nd: int = 4) -> str:
    """Format a metric value for Markdown (``N/A`` for missing or non-finite values)."""
    if v is None:
        return "N/A"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(f):
        return "N/A"
    return f"{f:.{nd}g}"


def _target_text(key: str, thresholds: dict) -> str:
    for name, thr in (thresholds or {}).items():
        from .thresholds import THRESHOLD_METRICS

        k, op, _ = THRESHOLD_METRICS.get(name, (None, None, None))
        if k == key:
            return f"{'<=' if op == 'max' else '>='} {fmt(thr)}"
    t = METRICS.get(key, {}).get("target")
    return t.split(";")[0] if t else "-"


def _status_for(key: str, acceptance: list) -> str:
    st = [a["status"] for a in acceptance if a["metric"] == key]
    if not st:
        return "no threshold"
    return "FAIL" if "FAIL" in st else ("PASS" if all(s == "PASS" for s in st) else "NOT_EVALUATED")


def _diff(a, b):
    try:
        if a is None or b is None:
            return None
        return float(b) - float(a)
    except (TypeError, ValueError):
        return None


@dataclass
class EvaluationReport:
    """Results of one evaluation (returned by :meth:`TabularSynthesizer.evaluate` and friends).

    Metric conventions: a metric that cannot be computed is ``None`` with a reason in :attr:`unavailable`, never 0.
    Privacy numbers are results of attacks on the synthetic data.

    Attributes:
        meta: Mode, dataset, seed, sample sizes, target type, positive label, classifiers, ...
        protocol: Which real rows were held out and how, plus what each sample is.
        dataset: Schema summary, exclusions and profile.
        configuration: User and effective configuration and the training history summary.
        reproducibility: Seeds, package version, environment and determinism note.
        fidelity: Distributional similarity (per column and overall).
        utility: TSTR / TRTR / TRTS results per downstream model.
        fairness: Model-level and data-level fairness results.
        privacy: ``{"empirical": ...}``: attack results and the latent-noise audit.
        validity: Schema and domain checks of the synthetic rows.
        metrics: Flat headline values for the synthetic data.
        reference: Flat real-data reference values (utility and fairness metrics only).
        confidence_intervals: Bootstrap intervals.
        unavailable: ``{metric: reason}`` for undefined metrics.
        thresholds: Acceptance thresholds.
        acceptance: Per-threshold results (``PASS`` / ``FAIL`` / ``NOT_EVALUATED``).
        acceptance_overall: Overall verdict.
        warnings: Warnings for the reader.
        figures: ``{name: path}`` of the figures written by the last :meth:`save` (paths relative to the report).
    """

    meta: dict = field(default_factory=dict)
    protocol: dict = field(default_factory=dict)
    dataset: dict = field(default_factory=dict)  # profile summary, schema, exclusions
    configuration: dict = field(default_factory=dict)  # user + effective config, training history summary
    reproducibility: dict = field(default_factory=dict)  # seeds, split, versions, hardware
    fidelity: dict = field(default_factory=dict)
    utility: dict = field(default_factory=dict)
    fairness: dict = field(default_factory=dict)
    privacy: dict = field(default_factory=dict)
    validity: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)  # flat headline values (synthetic)
    reference: dict = field(default_factory=dict)  # flat original-reference values
    reference_details: dict = field(default_factory=dict)
    confidence_intervals: dict = field(default_factory=dict)
    unavailable: dict = field(default_factory=dict)  # metric -> reason
    thresholds: dict = field(default_factory=dict)
    acceptance: list = field(default_factory=list)
    acceptance_overall: str = "NOT_EVALUATED"
    legacy_metrics: dict | None = None
    robustness: dict | None = None
    warnings: list = field(default_factory=list)
    figures: dict = field(default_factory=dict)
    noise_tradeoff: dict | None = None  # privacy-noise sweep (evaluate(noise_levels=...)), see evaluation.tradeoff
    explanations: dict | None = None  # evaluation.explain=True (SHAP etc.), see evaluation.explain
    raw: dict = field(default_factory=dict, repr=False)  # per-record arrays for pooling across folds (never serialised)

    # ------------------------------------------------------------------ data access
    def headline(self) -> dict:
        """Flat dict of headline scalars (None when unavailable). Kept for the optimizer / benchmark tables."""
        h = dict(self.metrics)
        h["trtr_score"] = self.reference.get("tstr_score")
        h["utility_metric"] = _g(self.utility, "metric")
        h["synthetic_label_parity_diff"] = _g(self.fairness, "synthetic_data_level", "demographic_parity_diff")
        return h

    def comparison_rows(self) -> list:
        """One row per headline metric: reference, synthetic, difference, direction, target and status."""
        rows = []
        for fam in FAMILY_ORDER:
            for key, d in METRICS.items():
                if d["family"] != fam or (key not in self.metrics and key not in self.reference):
                    continue
                o, s = self.reference.get(key), self.metrics.get(key)
                rows.append(
                    {
                        "family": fam,
                        "metric": key,
                        "label": d["label"],
                        "original_reference": o,
                        "synthetic": s,
                        "difference": _diff(o, s),
                        "direction": d["direction"],
                        "target": _target_text(key, self.thresholds),
                        "status": _status_for(key, self.acceptance),
                        "unavailable_reason": self.unavailable.get(key) if s is None else None,
                        "reference_semantics": d.get("reference"),
                    }
                )
        return rows

    def report_rows(self) -> list:
        """:meth:`comparison_rows` without the metrics that the Markdown reports leave out (``REPORT_HIDDEN``)."""
        return [r for r in self.comparison_rows() if r["metric"] not in REPORT_HIDDEN]

    def metric_definitions(self) -> dict:
        """Definitions of every reported headline metric."""
        keys = set(self.metrics) | set(self.reference)
        return {k: describe(k) for k in sorted(keys)}

    def to_dict(self) -> dict:
        """Strict-JSON-ready dict of the whole report (NaN/inf become ``None``)."""
        d = {
            k: getattr(self, k)
            for k in (
                "meta",
                "protocol",
                "dataset",
                "configuration",
                "reproducibility",
                "fidelity",
                "utility",
                "fairness",
                "privacy",
                "validity",
                "metrics",
                "reference",
                "confidence_intervals",
                "unavailable",
                "thresholds",
                "acceptance",
                "acceptance_overall",
                "legacy_metrics",
                "robustness",
                "warnings",
                "figures",
                "noise_tradeoff",
                "explanations",
            )
        }
        d["comparison"] = self.comparison_rows()
        d["metric_definitions"] = self.metric_definitions()
        d["reference_details"] = self.reference_details
        d["schema_version"] = SCHEMA_VERSION
        d["report_type"] = "single_evaluation"
        return to_jsonable(d)

    def to_json(self) -> str:
        """JSON string of :meth:`to_dict`."""
        return dumps(self.to_dict())

    def save_json(self, path: str) -> None:
        """Write the JSON report to ``path``."""
        with open(path, "w") as fh:
            fh.write(self.to_json())

    def save_markdown(self, path: str) -> None:
        """Write the Markdown report to ``path``."""
        with open(path, "w") as fh:
            fh.write(self.to_markdown())

    def save(self, path: str, figures="auto") -> dict:
        """Write ``<path>.md``, ``<path>.json`` and, optionally, figures in ``<path>_figures/``.

        A ``.md`` / ``.json`` suffix on ``path`` is stripped first.

        Args:
            path: Report path prefix.
            figures: ``"auto"`` (default) writes the figures when matplotlib is installed, ``True`` requires them,
                ``False`` skips them. Figures: real vs synthetic distribution of every column, correlation matrices,
                per-group fairness of the downstream models, membership-attack ROC curves overall and per group,
                and the privacy-noise trade-off when it was computed (see :mod:`fairprivsynth.report_figures`). They are
                linked from a "Figures" section of the Markdown report.

        Returns:
            ``{"markdown": path, "json": path, "figures": {name: path}}``.

        Raises:
            ImportError: With ``figures=True`` when matplotlib is not installed.
        """
        from ..report_figures import resolve_figures_option, write_report_figures

        base, ext = os.path.splitext(path)
        if ext.lower() not in (".md", ".json"):
            base = path
        d = os.path.dirname(base)
        if d:
            os.makedirs(d, exist_ok=True)
        out = {"markdown": base + ".md", "json": base + ".json", "figures": {}}
        self.figures = {}
        plot_data = self.raw.get("plot_data")
        if plot_data is not None and resolve_figures_option(figures):
            written = write_report_figures(plot_data, base + "_figures", self.fidelity, self.fairness,
                                           noise_tradeoff=self.noise_tradeoff,
                                           explanations=self.explanations)  # fmt: skip
            out["figures"] = written
            self.figures = {k: os.path.relpath(v, os.path.dirname(os.path.abspath(out["markdown"])))
                            for k, v in written.items()}  # fmt: skip
        elif plot_data is None and figures is True:
            log.warning("no figure data in this report (e.g. rebuilt from JSON), so it is saved without figures; "
                        "save the report returned by evaluate() to get them")  # fmt: skip
        self.save_markdown(out["markdown"])
        self.save_json(out["json"])
        log.info("wrote report %s and %s (%d figures)", out["markdown"], out["json"], len(out["figures"]))
        return out

    # ------------------------------------------------------------------ markdown
    def to_markdown(self) -> str:
        """Human-readable Markdown report (numbered sections; see :meth:`markdown_sections`)."""
        m = self.meta
        L = [
            f"# Synthetic data evaluation report: `{m.get('dataset')}` (mode `{m.get('mode')}`)",
            "",
            f"Protocol: **{self.protocol.get('name')}**. {self.protocol.get('description', '')}",
            "",
        ]
        for i, (_, title, body) in enumerate(self.markdown_sections(), start=1):
            L += [f"## {i}. {title}", ""] + body + [""]
        return "\n".join(L).rstrip("\n") + "\n"

    def markdown_sections(self, figure_numbers: bool = False) -> list:
        """The report as ``[(key, title, lines)]``, in order, without section numbers.

        Shared by :meth:`to_markdown` and the technical report of :mod:`fairprivsynth.reporting`, so both show the
        same content. Keys: ``summary``, ``dataset``, ``splits``, ``configuration``, ``real_data``,
        ``synthetic_metrics``, ``fidelity``, ``utility``, ``fairness``, ``privacy``, ``per_column``, ``acceptance``,
        ``intervals``, ``conclusion``, ``explanations`` (with ``evaluation.explain``), ``noise_tradeoff`` (when
        computed) and ``figures`` (when written).
        """
        S = [
            ("summary", "Executive summary", self._md_summary()),
            ("dataset", "Dataset profile and inferred schema", self._md_dataset()),
            ("splits", "Data splits and preprocessing", self._md_splits()),
            ("configuration", "Model configuration and reproducibility", self._md_configuration()),
            ("real_data", "Real-data utility and fairness", self._md_real_data()),
            ("synthetic_metrics", "Synthetic-data metrics", self._md_synthetic_metrics()),
        ]
        titles = {
            "fidelity": "Fidelity comparison",
            "utility": "Utility comparison",
            "fairness": "Fairness comparison",
            "privacy": "Privacy evaluation",
        }
        S += [(fam, titles[fam], self._md_family(fam)) for fam in FAMILY_ORDER]
        if self.explanations:
            from .explain import explanations_markdown

            S.append(("explanations", "Explanations of the results", explanations_markdown(self.explanations)))
        S += [
            ("per_column", "Per-column results", self._md_per_column()),
            ("acceptance", "Acceptance threshold checks", self._md_acceptance()),
            ("intervals", "Confidence intervals and variability", self._md_intervals()),
            ("conclusion", "Final conclusion", [self._conclusion()]),
        ]
        if self.noise_tradeoff:
            from .tradeoff import tradeoff_markdown

            lines = tradeoff_markdown(self.noise_tradeoff, 0)
            S.append(("noise_tradeoff", "Privacy-noise trade-off", lines[2:]))
        if self.figures:
            S.append(("figures", "Figures", figures_markdown(self.figures, 0, numbered=figure_numbers)[2:]))
        return [(k, title, _trim(lines)) for k, title, lines in S]

    def _md_summary(self) -> list:
        m, L = self.meta, []
        L += [
            f"- Real training rows: {fmt(m.get('n_train'))}; held-out real rows: {fmt(m.get('n_holdout'))}; "
            f"synthetic rows: {fmt(m.get('n_synthetic'))}; target type: {m.get('target_type')}.",
            f"- Acceptance: **{self.acceptance_overall}**"
            + (
                f" ({sum(a['status'] == 'PASS' for a in self.acceptance)} pass, "
                f"{sum(a['status'] == 'FAIL' for a in self.acceptance)} fail, "
                f"{sum(a['status'] == 'NOT_EVALUATED' for a in self.acceptance)} not evaluated)"
                if self.acceptance
                else " (no thresholds were given)"
            ),
        ]
        for key in (
            "mean_ks",
            "tstr_score",
            "tstr_roc_auc",
            "tstr_rmse",
            "demographic_parity_diff",
            "equalized_odds_diff",
            "prediction_mean_gap",
            "mia_auc",
        ):
            if key in self.metrics:
                ref = f" vs real data {fmt(self.reference.get(key))}" if key in self.reference else ""
                L.append(f"- {METRICS[key]['label']}: synthetic {fmt(self.metrics.get(key))}{ref}")
        L += ["", "Single-split numbers are noisy on small data; one run does not establish reliable performance.", ""]
        return L

    def _md_dataset(self) -> list:
        L = []
        sch = self.dataset.get("schema", {})
        if sch:
            L += ["| column | role | kind | missing (train) | notes |", "|---|---|---|---:|---|"]
            for c, info in sch.items():
                L.append(
                    f"| {c} | {info.get('role')} | {info.get('kind') or '-'} | {fmt(info.get('missing_frac'))} | "
                    f"{info.get('note') or ''} |"
                )
        ex = self.dataset.get("exclusions", {})
        if ex:
            L += [
                "",
                f"Rows in: {ex.get('n_rows_in')}, used: {ex.get('n_rows_used')}. Rows dropped: "
                f"{ex.get('rows_dropped') or 'none'}. Columns dropped: {ex.get('columns_dropped') or 'none'}. "
                f"Constant columns: {ex.get('constant_columns') or 'none'}.",
            ]
        return L

    def _md_splits(self) -> list:
        L = []
        for k, v in (self.protocol.get("samples") or {}).items():
            L.append(f"- **{k}**: {v}")
        sp = self.protocol.get("split")
        if sp:
            L.append(f"- split: `{json.dumps(to_jsonable(sp))[:600]}`")
        L += [
            "- Preprocessing (imputer, scalers, category maps, ranges) is fit on the training rows only; held-out rows "
            "are only transformed.",
            "",
        ]
        return L

    def _md_configuration(self) -> list:
        m, L = self.meta, []
        eff = self.configuration.get("effective", {})
        if eff:
            mo, tr = eff.get("model", {}), eff.get("training", {})
            L += [
                f"- mode `{eff.get('mode')}`, seed {eff.get('seed')}, size tier `{m.get('tier')}`",
                (
                    f"- generator: factor Gaussian copula, k={mo.get('copula_factors')} factors"
                    if mo.get("backend") == "copula"
                    else f"- generator: FairVAE, latent_dim={mo.get('latent_dim')}, hidden_dim={mo.get('hidden_dim')}, "
                    f"dropout={mo.get('dropout')}"
                ),
                f"- training: epochs={tr.get('epochs')}, batch_size={tr.get('batch_size')}, lr={tr.get('lr')}, "
                f"patience={tr.get('patience')}, val_fraction={tr.get('val_fraction')}",
                f"- fairness: {eff.get('fairness')}",
                f"- privacy: {eff.get('privacy')}",
                f"- generation: {eff.get('generation')}",
            ]
        hist = self.configuration.get("training_history", {})
        if hist:
            L.append(
                f"- training: {hist.get('epochs_run')} epochs run, early stop at {hist.get('early_stopped_at')}, "
                f"best validation loss {fmt(hist.get('best_val_loss'))}"
            )
            act = hist.get("fairness_activity") or {}
            if act:
                L.append(
                    f"- fairness losses (adversary + MMD + HSIC) in the selected checkpoint: **{act.get('status')}**"
                    + (
                        f" ({100 * act['share']:.0f}% of full strength at epoch {act.get('best_epoch')})"
                        if act.get("share") is not None
                        else ""
                    )
                )
        rp = self.reproducibility
        if rp:
            L.append(
                f"- package {rp.get('package_version')}; python {_g(rp, 'environment', 'python')}; "
                f"torch {_g(rp, 'environment', 'torch')}; device {_g(rp, 'environment', 'device')}"
            )
        return L

    def _md_real_data(self) -> list:
        L = []
        L += [
            "The same utility and fairness metrics computed on REAL data: the TRTR model (same learner, trained on "
            "the real training rows, scored on the held-out rows) for model-level metrics, and the real held-out "
            "table for data-level fairness. Fidelity and privacy metrics are properties of the synthetic data and "
            "have no real-data value.",
            "",
        ]
        L += ["| metric | real data | what the real-data value is |", "|---|---:|---|"]
        for r in self.report_rows():
            if r["original_reference"] is not None:
                L.append(f"| {r['label']} | {fmt(r['original_reference'])} | {r['reference_semantics'] or ''} |")
        return L

    def _md_synthetic_metrics(self) -> list:
        L = []
        L += ["| metric | synthetic | samples compared |", "|---|---:|---|"]
        for r in self.report_rows():
            L.append(f"| {r['label']} | {fmt(r['synthetic'])} | {METRICS[r['metric']].get('samples', '')} |")
        return L

    def _md_family(self, fam: str) -> list:
        L = []
        with_ref = fam in ("utility", "fairness")  # real-data values exist only for these families
        if with_ref:
            L += [
                "| Metric | Real data | Synthetic | Difference | Target | Status |",
                "|---|---:|---:|---:|---|---|",
            ]
        else:
            L += ["| Metric | Synthetic | Target | Status |", "|---|---:|---|---|"]
        for r in self.report_rows():
            if r["family"] != fam:
                continue
            if with_ref:
                L.append(
                    f"| {r['label']} | {fmt(r['original_reference'])} | {fmt(r['synthetic'])} | "
                    f"{fmt(r['difference'])} | {r['target']} | {r['status']} |"
                )
            else:
                L.append(f"| {r['label']} | {fmt(r['synthetic'])} | {r['target']} | {r['status']} |")
        L.append("")
        if fam == "utility":
            inc = (self.utility.get("protocol") or {}).get("sensitive_attribute_as_feature")
            if inc is not None:
                L += [
                    f"Sensitive attribute used as a model input: **{'yes' if inc else 'no'}** "
                    "(EvaluationConfig.utility_includes_sensitive; same setting for TSTR and TRTR).",
                    "",
                ]
            st = self.utility.get("status")
            if st == "not_applicable":
                L += [f"Predictive utility not applicable: {self.utility.get('reason')}", ""]
            cd = self.utility.get("class_distribution")
            if cd:
                L += [f"Class distribution: {json.dumps(to_jsonable(cd))}", ""]
        if fam == "fairness":
            if self.fairness.get("status") == "not_applicable":
                L += [f"Fairness metrics not applicable: {self.fairness.get('reason')}", ""]
            for k, c in (self.fairness.get("comparison") or {}).items():
                if k in REPORT_HIDDEN:
                    continue
                L.append(f"- {c.get('statement') or (k + ': unavailable')}")
            prim = _g(self.utility, "primary", "classifier")
            cl = _g(self.fairness, "classifier_level", prim) or {}
            for which, title in (("tstr", "trained on synthetic data"), ("trtr_reference", "trained on real data")):
                sg = _g(cl, which, "per_group") or {}
                if sg:
                    L += [
                        "",
                        f"Per-group, classifier {title} (scored on held-out real data):",
                        "",
                        "| group | n | positives | selection rate | TPR | FPR | accuracy |",
                        "|---|---:|---:|---:|---:|---:|---:|",
                    ]
                    for g, s in sg.items():
                        L.append(
                            f"| {g} | {s['n']} | {s['n_positive']} | {fmt(s['selection_rate'])} | "
                            f"{fmt(s['tpr'])} | {fmt(s['fpr'])} | {fmt(s['accuracy'])} |"
                        )
            rl = _g(self.fairness, "regressor_level", prim) or {}
            for which, title in (("tstr", "trained on synthetic data"), ("trtr_reference", "trained on real data")):
                sg = _g(rl, which, "per_group") or {}
                if sg:
                    L += [
                        "",
                        f"Per-group, regressor {title} (scored on held-out real data; standardised target):",
                        "",
                        "| group | n | mean prediction | mean target | MAE |",
                        "|---|---:|---:|---:|---:|",
                    ]
                    for g, s in sg.items():
                        L.append(
                            f"| {g} | {s['n']} | {fmt(s['mean_prediction'])} | {fmt(s['mean_target'])} | "
                            f"{fmt(s['mae'])} |"
                        )
            L += [
                "",
                "A smaller synthetic gap does not by itself mean the data are better: check utility and "
                "fidelity alongside it.",
                "",
            ]
        if fam == "privacy":
            tm = _g(self.privacy, "empirical", "threat_model") or {}
            if tm:
                L += ["Threat model and attack definitions:", ""] + [
                    f"- **{k}**: {v if not isinstance(v, list) else '; '.join(v)}" for k, v in tm.items()
                ]
            L += [""]
        return L

    def _md_per_column(self) -> list:
        L = []
        L += [
            "| column | KS (synthetic vs held-out) | TVD (synthetic vs held-out) |",
            "|---|---:|---:|",
        ]
        for c, v in (self.fidelity.get("ks_statistics") or {}).items():
            L.append(f"| {c} | {fmt(v)} | |")
        for c, v in (self.fidelity.get("categorical") or {}).items():
            L.append(f"| {c} | | {fmt(v.get('tvd'))} |")
        L.append("")
        return L

    def _md_acceptance(self) -> list:
        L = []
        if self.acceptance:
            L += [
                "| constraint | metric | value | threshold | margin | status | reason |",
                "|---|---|---:|---:|---:|---|---|",
            ]
            for a in self.acceptance:
                L.append(
                    f"| {a['constraint']} | {a['metric']} | {fmt(a['value'])} | {fmt(a['threshold'])} | "
                    f"{fmt(a['margin'])} | **{a['status']}** | {a.get('reason') or ''} |"
                )
            L += [
                "",
                f"Overall: **{self.acceptance_overall}**. A metric that is unavailable is NOT_EVALUATED, never PASS.",
            ]
        else:
            L.append("No thresholds were supplied (EvaluationConfig.thresholds).")
        L.append("")
        return L

    def _md_intervals(self) -> list:
        L = []
        for k, v in self.confidence_intervals.items():
            if isinstance(v, dict) and "interval" in v:
                L.append(f"- {k}: [{fmt(v['interval'][0])}, {fmt(v['interval'][1])}] ({v.get('method')})")
            elif isinstance(v, dict):
                parts = [
                    f"{kk} [{fmt(iv[0])}, {fmt(iv[1])}]"
                    for kk, iv in v.items()
                    if isinstance(iv, list) and len(iv) == 2
                ]
                L.append(f"- {k.upper()}: " + "; ".join(parts) + f" ({v.get('method')}; {v.get('captures')})")
        if not self.confidence_intervals:
            L.append("- none computed (n_bootstrap=0 or no predictions)")
        L += [
            "- Variation from retraining the generator is not captured by these intervals: use `evaluate_cv` and "
            "repeated seeds.",
            "",
        ]
        return L

    def _conclusion(self) -> str:
        parts = []
        if self.acceptance:
            parts.append(f"Against the supplied thresholds the synthetic data are **{self.acceptance_overall}**.")
        else:
            parts.append("No acceptance thresholds were supplied, so no pass/fail verdict is made.")
        better, worse = [], []
        for r in self.report_rows():
            if r["difference"] is None or r["direction"] not in ("lower_is_better", "higher_is_better"):
                continue
            if r["family"] == "privacy":
                continue
            good = (r["difference"] <= 0) if r["direction"] == "lower_is_better" else (r["difference"] >= 0)
            (better if good else worse).append(r["label"])
        if worse:
            parts.append(
                "Relative to the original-data reference the synthetic data are worse on: " + ", ".join(worse) + "."
            )
        if better:
            parts.append("At least as good as the reference on: " + ", ".join(better) + ".")
        parts.append("Privacy numbers are attack results. These conclusions hold for this split and seed only.")
        return " ".join(parts)
