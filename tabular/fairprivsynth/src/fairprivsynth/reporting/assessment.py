"""Short verdicts per area (similarity, usefulness, fairness, privacy) for the summary lines of both reports and the
terminal output.

Every verdict is derived from the experiment's own numbers with one of three rules, and nothing else:

* a threshold the user configured (``EvaluationConfig.thresholds``): PASS / FAIL / NOT_EVALUATED;
* the real-data reference measured in the same run, and its bootstrap confidence interval when available;
* for the membership attack, whether its bootstrap interval excludes random guessing (0.5).

No universal "good" or "bad" cut-off is used. When none of the rules applies, the verdict says the area was measured
without a threshold.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..evaluation.registry import HIGHER, LOWER, METRICS, REPORT_HIDDEN
from .explanations import fmt_num


@dataclass(frozen=True)
class AreaVerdict:
    """Verdict for one area of the evaluation.

    Attributes:
        area: ``"similarity"``, ``"usefulness"``, ``"fairness"`` or ``"privacy"``.
        verdict: Short phrase for summaries and the terminal.
        detail: One or two plain-English sentences with the numbers behind the verdict.
        basis: Which rule produced the verdict (``"threshold"``, ``"reference"``, ``"chance"``, ``"measured"`` or
            ``"not_evaluated"``).
        concern: True when the verdict points to a problem (a failed threshold, a result worse than the real-data
            reference beyond its uncertainty, or an attack better than chance).
    """

    area: str
    verdict: str
    detail: str
    basis: str
    concern: bool = False


def _threshold_status(report, family: str) -> tuple:
    """(n_pass, n_fail, n_not_evaluated, failed labels) of the configured thresholds on one metric family."""
    rows = [a for a in report.acceptance if METRICS.get(a["metric"], {}).get("family") == family]
    failed = [METRICS[a["metric"]]["label"] for a in rows if a["status"] == "FAIL"]
    return (
        sum(a["status"] == "PASS" for a in rows),
        len(failed),
        sum(a["status"] == "NOT_EVALUATED" for a in rows),
        failed,
    )


def _from_thresholds(report, family: str, area: str, noun: str):
    n_pass, n_fail, n_ne, failed = _threshold_status(report, family)
    if n_fail:
        return AreaVerdict(area, f"Does not meet your {noun} thresholds",
                           f"Failed threshold(s): {', '.join(failed)}.", "threshold", True)  # fmt: skip
    if n_ne:
        return AreaVerdict(area, f"Could not check all {noun} thresholds",
                           f"{n_ne} threshold(s) could not be evaluated (metric unavailable).", "threshold", True)  # fmt: skip
    if n_pass:
        return AreaVerdict(area, f"Meets your {noun} thresholds", f"{n_pass} threshold(s) passed.", "threshold")
    return None


def assess_similarity(report) -> AreaVerdict:
    """Data similarity (fidelity)."""
    m = report.metrics
    nums = ", ".join(
        f"{METRICS[k]['label']} {fmt_num(m[k])}" for k in ("mean_ks", "mean_tvd")
        if m.get(k) is not None
    )  # fmt: skip
    v = _from_thresholds(report, "fidelity", "similarity", "similarity")
    if v is not None:
        return AreaVerdict(v.area, v.verdict, f"{v.detail} {nums}.", v.basis, v.concern)
    if not nums:
        return AreaVerdict("similarity", "Not evaluated", "No similarity metric could be computed.", "not_evaluated")
    return AreaVerdict("similarity", "Measured (no similarity threshold set)", nums + ".", "measured")


def assess_usefulness(report) -> AreaVerdict:
    """Predictive usefulness (utility) against the real-data model."""
    if report.utility.get("status") == "not_applicable" or not any(
        report.metrics.get(k) is not None for k in ("tstr_score", "tstr_rmse")
    ):
        return AreaVerdict("usefulness", "Not evaluated", report.utility.get("reason") or
                           "No target column, so no prediction model was trained.", "not_evaluated")  # fmt: skip
    v = _from_thresholds(report, "utility", "usefulness", "usefulness")
    if v is not None and v.concern:
        return v
    if report.metrics.get("tstr_score") is not None:
        key, ci_key = "tstr_score", "accuracy"
    else:
        key, ci_key = "tstr_rmse", None
    syn, ref = report.metrics.get(key), report.reference.get(key)
    label = METRICS[key]["label"]
    if ref is None:
        return v or AreaVerdict("usefulness", "Measured (no real-data reference)", f"{label} {fmt_num(syn)}.",
                                "measured")  # fmt: skip
    better = syn >= ref if METRICS[key]["direction"] == HIGHER else syn <= ref
    detail = f"{label}: synthetic-trained model {fmt_num(syn)}, real-trained model {fmt_num(ref)}."
    if better:
        return AreaVerdict("usefulness", "At least as good as the real-data reference", detail, "reference")
    ci = (report.confidence_intervals.get("tstr") or {}).get(ci_key) if ci_key else None
    if ci and ci[0] <= ref <= ci[1]:
        return AreaVerdict("usefulness", "Close to the real-data reference",
                           detail + " The real-data value lies inside the synthetic result's confidence interval.",
                           "reference")  # fmt: skip
    return AreaVerdict("usefulness", "Below the real-data reference", detail + (
        " The real-data value lies outside the synthetic result's confidence interval." if ci else ""),
        "reference", True)  # fmt: skip


def fairness_changes(report) -> list:
    """``[(label, synthetic, reference, "smaller"|"larger"|"equal")]`` for fairness metrics with a reference."""
    out = []
    for r in report.comparison_rows():
        if r["family"] != "fairness" or r["difference"] is None or r["metric"] in REPORT_HIDDEN:
            continue
        d = r["direction"]
        if d == LOWER:
            change = "smaller" if r["difference"] < 0 else "larger" if r["difference"] > 0 else "equal"
        elif d == HIGHER:  # e.g. sensitive BER: higher = groups harder to tell apart
            change = "smaller" if r["difference"] > 0 else "larger" if r["difference"] < 0 else "equal"
        elif d is not None and r["metric"] in ("disparate_impact_ratio", "equalized_odds_ratio"):
            a, b = abs(r["synthetic"] - 1), abs(r["original_reference"] - 1)
            change = "smaller" if a < b else "larger" if a > b else "equal"
        else:
            continue
        out.append((r["label"], r["synthetic"], r["original_reference"], change))
    return out


def assess_fairness(report) -> AreaVerdict:
    """Fairness: disparities of the synthetic-trained model and the synthetic table vs the real-data references."""
    if report.fairness.get("status") == "not_applicable" or not report.meta.get("sensitive"):
        return AreaVerdict("fairness", "Not evaluated", report.fairness.get("reason") or
                           "No sensitive attribute, so no fairness metric was computed.", "not_evaluated")  # fmt: skip
    v = _from_thresholds(report, "fairness", "fairness", "fairness")
    if v is not None and v.concern:
        return v
    ch = fairness_changes(report)
    if not ch:
        return v or AreaVerdict("fairness", "Measured (no real-data reference)", "No reference values.", "measured")
    smaller = [c[0] for c in ch if c[3] == "smaller"]
    larger = [c[0] for c in ch if c[3] == "larger"]
    detail = (f"Compared with the real-data reference, disparity is smaller on {len(smaller)} and larger on "
              f"{len(larger)} of {len(ch)} fairness measures.")  # fmt: skip
    if larger and smaller:
        return AreaVerdict("fairness", "Mixed results", detail, "reference", True)
    if larger:
        return AreaVerdict("fairness", "Larger disparities than with real data", detail, "reference", True)
    if smaller:
        return AreaVerdict("fairness", "Smaller disparities than with real data", detail, "reference")
    return AreaVerdict("fairness", "Same disparities as with real data", detail, "reference")


def assess_privacy(report) -> AreaVerdict:
    """Privacy: configured thresholds, then whether the membership attack beat random guessing."""
    mia = (report.privacy.get("empirical") or {}).get("membership_inference") or {}
    if report.metrics.get("mia_auc") is None:
        return AreaVerdict("privacy", "Not evaluated", report.unavailable.get("mia_auc") or
                           "The privacy attacks need the real training rows.", "not_evaluated")  # fmt: skip
    v = _from_thresholds(report, "privacy", "privacy", "privacy")
    auc, ci = report.metrics["mia_auc"], mia.get("auc_ci95")
    ci_txt = f" (95% interval {fmt_num(ci[0])} to {fmt_num(ci[1])})" if ci else ""
    detail = f"Membership-attack AUC {fmt_num(auc)}{ci_txt}; 0.5 is random guessing."
    if v is not None and v.concern:
        return AreaVerdict("privacy", v.verdict, f"{v.detail} {detail}", v.basis, True)
    if mia.get("significant_above_chance"):
        return AreaVerdict("privacy", "Potential risk detected", detail +
                           " The attack did better than random guessing in this evaluation.", "chance", True)  # fmt: skip
    return AreaVerdict("privacy", "Attack not distinguishable from random guessing", detail +
                       " This holds for this attack on this split only.", "chance")  # fmt: skip


def assess(report) -> dict:
    """``{area: AreaVerdict}`` for similarity, usefulness, fairness and privacy."""
    return {
        "similarity": assess_similarity(report),
        "usefulness": assess_usefulness(report),
        "fairness": assess_fairness(report),
        "privacy": assess_privacy(report),
    }
