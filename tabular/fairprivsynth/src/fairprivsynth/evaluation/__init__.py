"""Evaluation of synthetic data: fidelity, utility, fairness, privacy (attack-based diagnostics), validity,
confidence intervals, acceptance thresholds and reports.

Most users call :meth:`fairprivsynth.TabularSynthesizer.evaluate` / ``evaluate_holdout`` / ``evaluate_cv`` and work
with the returned :class:`EvaluationReport` / :class:`CVReport`. The functions exported here are the building blocks.
"""

from .cv import CVReport, run_cross_validation
from .fairness import group_stats
from .fidelity import fidelity_report
from .privacy import attribute_inference, membership_inference, nn_disclosure
from .report import EvaluationReport
from .robustness import seed_robustness, summarize_runs
from .runner import evaluate_synthetic
from .thresholds import FAIL, NOT_EVALUATED, PASS, THRESHOLD_METRICS, check_thresholds
from .utility import utility_report
from .validity import validity_report

__all__ = [
    "EvaluationReport",
    "CVReport",
    "run_cross_validation",
    "evaluate_synthetic",
    "fidelity_report",
    "utility_report",
    "group_stats",
    "membership_inference",
    "attribute_inference",
    "nn_disclosure",
    "validity_report",
    "seed_robustness",
    "summarize_runs",
    "check_thresholds",
    "THRESHOLD_METRICS",
    "PASS",
    "FAIL",
    "NOT_EVALUATED",
]
