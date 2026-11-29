"""The short summary printed at the end of a run (all wording derived from the run's results)."""

from __future__ import annotations

import os

from .experiment_report import BACKEND_TEXT, MODE_TEXT
from .explanations import fmt_num

AREA_LABELS = {
    "similarity": "Data similarity",
    "usefulness": "Predictive usefulness",
    "fairness": "Fairness",
    "privacy": "Privacy",
}


def format_summary(ctx, report, verdicts: dict, run_dir: str) -> str:
    """Terminal summary of a run folder."""
    s = ctx.synth_info
    n_orig = (s.get("exclusions") or {}).get("n_rows_in", (s.get("fit_info") or {}).get("n_input"))
    head = "EXPERIMENT COMPLETE" if ctx.kind == "training" else "SAMPLING RUN COMPLETE"
    L = [
        "",
        f"FAIRPRIVSYNTH — {head}",
        "",
        "Synthetic data generation: " + ("SUCCESS" if ctx.n_synthetic else "FAILED"),
        "",
    ]
    if ctx.kind == "sampling":
        L.append(f"Model: {ctx.model_dir} (loaded, not retrained)")
    L += [
        f"Original records: {fmt_num(n_orig, 0)}",
        f"Synthetic records generated: {ctx.n_synthetic:,}",
        f"Backend: {BACKEND_TEXT.get(s['backend'], s['backend'])}",
        f"Mode: {MODE_TEXT.get(s['mode'], s['mode'])}",
        "",
        "RESULT SUMMARY",
        "",
    ]
    if verdicts:
        width = max(len(v) for v in AREA_LABELS.values()) + 1
        L += [f"{(AREA_LABELS[a] + ':').ljust(width)} {v.verdict}" for a, v in verdicts.items()]
        overall = report.acceptance_overall if report.acceptance else "no thresholds set"
        L += ["", f"Overall acceptance: {overall}"]
    else:
        L.append("Similarity, usefulness, fairness, privacy: not evaluated (no real records supplied)")
    L += ["", "OUTPUTS GENERATED", ""]
    for f in ctx.files:
        if not f.startswith("("):
            L.append(f"✓ {f}")
    L += ["", f"Full reports saved to: {run_dir}{os.sep}", ""]
    return "\n".join(L)
