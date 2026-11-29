"""The technical report (``technical_report.md``): every number of the evaluation, for researchers and developers.

Built from :meth:`fairprivsynth.EvaluationReport.markdown_sections`, the same content as the existing evaluation
report, with lettered sections, an added "Training information" section and numbered figures with technical
explanations. No metric is computed here.
"""

from __future__ import annotations

import json
import string

from ..evaluation.registry import METRICS, REPORT_HIDDEN
from ..utils import to_jsonable
from .explanations import FIGURES, explain, fmt_num


def _f(v) -> str:
    return fmt_num(v, 4)


def training_section(info: dict, warnings: list) -> list:
    """Lines of the "Training information" section from the synthesizer's training history."""
    h = info.get("history") or {}
    if not h:
        return ["No training history is available."]
    configured = (info.get("effective") or {}).get("training", {}).get("epochs")
    stop = f"stopped at epoch {h['early_stopped_at']}" if h.get("early_stopped_at") is not None else "did not trigger"
    L = [
        f"- epochs run: {h.get('epochs_run')} (configured: {configured})",
        f"- selected checkpoint (best validation loss): epoch {h.get('best_epoch')}",
        f"- best validation loss: {_f(h.get('best_val_loss'))}",
        f"- early stopping: {stop}; "
        f"checkpoints eligible from epoch {h.get('early_stopping_start_epoch')}",
        f"- training time: {_f(h.get('seconds'))} s",
        f"- validation rows: {(info.get('fit_info') or {}).get('n_validation')} "
        f"({(info.get('fit_info') or {}).get('validation_source')})",
    ]  # fmt: skip
    act = h.get("fairness_activity") or {}
    if act:
        L.append(
            f"- fairness activity in the selected checkpoint: **{act.get('status')}**"
            + (f", share {_f(act.get('share'))} of full strength" if act.get("share") is not None else "")
        )
        if act.get("weights_at_best"):
            L.append(f"- fairness weights at the selected epoch: {act.get('weights_at_best')}; full weights: "
                     f"{act.get('full_weights')}")  # fmt: skip
    if h.get("fairness_terms_computed") is not None:
        L.append(f"- fairness loss terms computed during training: {h['fairness_terms_computed']}")
    tl, vl = info.get("train_loss") or [], info.get("val_loss") or []
    if tl:
        step = max(1, len(tl) // 10)
        idx = sorted(set(list(range(0, len(tl), step)) + [len(tl) - 1]))
        L += [
            "",
            "Loss history (sampled epochs):",
            "",
            "| epoch | training loss | validation loss |",
            "|---:|---:|---:|",
        ]
        L += [f"| {i + 1} | {_f(tl[i])} | {_f(vl[i]) if i < len(vl) else 'N/A'} |" for i in idx]
    tw = [w for w in warnings if "fairness losses" in w or "epoch" in w]
    L += ["", "Training warnings:", ""] + ([f"- {w}" for w in tw] or ["- none"])
    return L


def figures_section(figures: dict, report) -> list:
    """Numbered figures with technical explanations and the metrics they relate to."""
    L = []
    for i, (name, rel) in enumerate(figures.items(), start=1):
        f = FIGURES.get(name, {"title": name, "technical": "", "metrics": ()})
        L += [f"**Figure {i}. {f['title']}**", "", f"![{f['title']}]({rel})", "", f["technical"], ""]
        if report is not None:
            refs = [f"{explain(k).display_name} = {_f(report.metrics.get(k))}" for k in f["metrics"]
                    if k in report.metrics]  # fmt: skip
            if refs:
                L += ["Related metrics: " + "; ".join(refs) + ".", ""]
    return L


def cv_section(cv) -> list:
    """Aggregate cross-validation table (full per-fold results are in ``cv_report.md``)."""
    L = [
        f"Protocol: {cv.protocol.get('name')}, {len(cv.folds)} folds, stratification "
        f"`{(cv.protocol.get('split') or {}).get('strategy', cv.protocol.get('stratify'))}`; one independent model per "
        "fold (seed + fold). Full per-fold results: `cv_report.md` / `cv_report.json`.",
        "",
        "| metric | mean | std | valid folds | real-data mean | mean difference |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, a in cv.aggregate.items():
        if k in REPORT_HIDDEN:
            continue
        lab = METRICS[k]["label"] if k in METRICS else k
        r, d = cv.aggregate_reference.get(k, {}), cv.aggregate_difference.get(k, {})
        L.append(f"| {lab} | {_f(a.get('mean'))} | {_f(a.get('std'))} | {a.get('n_valid')}/{a.get('n_folds')} | "
                 f"{_f(r.get('mean'))} | {_f(d.get('mean'))} |")  # fmt: skip
    if cv.acceptance:
        L += ["", f"Acceptance on fold means: **{cv.acceptance_overall}**."]
    return L


def _provenance(context) -> list:
    s = context.synth_info
    return [
        f"- model directory: `{context.model_dir}` (loaded; not retrained)",
        f"- model saved with fairprivsynth {s.get('saved_version')}; loaded with {s.get('package_version')}",
        f"- training data: {s['dataset']}, {(s.get('fit_info') or {}).get('n_train')} training rows, "
        f"{(s.get('fit_info') or {}).get('n_holdout')} held-out rows at training time",
        f"- sampling: n={context.n_synthetic}, seed={context.sample_seed}",
    ]


def _sampling_only_sections(context) -> list:
    """Sections of a sampling run without real data: provenance, schema, configuration, training, checks."""
    s = context.synth_info
    sch = s["schema"]
    rows = ["| column | role | kind | missing (train) | notes |", "|---|---|---|---:|---|"]
    rows += [f"| {c} | {i.get('role')} | {i.get('kind') or '-'} | {_f(i.get('missing_frac'))} | {i.get('note') or ''} |"
             for c, i in sch.items()]  # fmt: skip
    eff = s.get("effective") or {}
    cfg = [f"- {k}: `{json.dumps(to_jsonable(v))}`" for k, v in eff.items()]
    v = context.synthetic_checks or {}
    checks = []
    for col, shares in (v.get("distributions") or {}).items():
        checks.append(f"- `{col}` shares: {json.dumps(to_jsonable(shares))}")
    checks += ["", "Fidelity, utility, fairness and privacy metrics need real rows and are NOT_EVALUATED in this run."]
    return [
        ("provenance", "Model provenance", _provenance(context)),
        ("dataset", "Inferred schema (from the saved model)", rows),
        (
            "configuration",
            "Effective configuration and reproducibility",
            cfg + [f"- environment: `{json.dumps(to_jsonable(s.get('environment') or {}))}`"],
        ),  # fmt: skip
        ("training", "Training information", training_section(s, [])),
        ("checks", "Synthetic-only checks", checks),
    ]


# Section titles of technical_report.md (the shared evaluation_report.md keeps its own titles).
SPEC_TITLES = {
    "synthetic_metrics": "Complete synthetic-data metrics",
    "conclusion": "Final technical conclusion",
    "intervals": "Confidence intervals and variability",
}


def build_technical_report(report, context) -> str:
    """Markdown text of ``technical_report.md``.

    Args:
        report: The run's :class:`~fairprivsynth.EvaluationReport` (``None`` for a sampling run without real data).
        context: :class:`~fairprivsynth.reporting.outputs.RunContext`.
    """
    s = context.synth_info
    kind = "Technical report" if context.kind == "training" else "Technical sampling report"
    L = [f"# {kind}: {context.name}", "", f"Generated {context.created} by fairprivsynth {s.get('package_version')}.",
         ""]  # fmt: skip
    if report is None:
        sections = _sampling_only_sections(context)
    else:
        L += [f"Protocol: **{report.protocol.get('name')}**. {report.protocol.get('description', '')}", ""]
        base = [x for x in report.markdown_sections() if x[0] != "figures"]
        extra = {k: lines for k, _, lines in base if k == "noise_tradeoff"}
        sections = []
        for key, title, lines in base:
            if key in extra:
                continue
            lines = list(lines)
            if key == "configuration" and context.kind == "sampling":
                lines += ["", "### Model provenance", ""] + list(_provenance(context))
            if key == "privacy" and "noise_tradeoff" in extra:
                lines += ["", "### Privacy-noise trade-off", ""] + list(extra["noise_tradeoff"])
            if key == "intervals" and context.cv_report is not None:
                lines += ["", "### Cross-validation summary", ""] + list(cv_section(context.cv_report))
            sections.append((key, SPEC_TITLES.get(key, title), lines))
            if key == "configuration":
                sections.append(("training", "Training information", training_section(s, report.warnings)))
    sections.append(("figures", "Figures", figures_section(context.figures, report) if context.figures
                     else ["No figures were written for this run."]))  # fmt: skip
    letters = string.ascii_uppercase
    for i, (_, title, lines) in enumerate(sections):
        L += [f"## {letters[i]}. {title}", ""] + list(lines) + [""]
    L += ["## Generated files", ""] + [f"- `{n}`: {p}" for n, p in context.files.items()] + [""]
    return "\n".join(L).rstrip() + "\n"
