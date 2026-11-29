"""Experiment outputs and reports for two audiences.

Every run folder contains ``synthetic.csv``, ``model/`` (training runs), ``experiment_report.md`` (plain English),
``technical_report.md`` (every number), ``visualizations/`` and ``evaluation_report.json``.

* :func:`run_experiment` -- fit, generate, evaluate and write a run folder in one call.
* :func:`save_experiment` -- write a run folder for a synthesizer you fitted and evaluated yourself.
* :func:`sample_from_saved_model` -- generate more records from a saved model without retraining.
* :func:`explain` -- the central plain-English explanation of a metric (used by both reports).
"""

from .assessment import AreaVerdict, assess
from .explanations import CONCEPTS, FIGURES, MetricExplanation, documented_metrics, explain
from .outputs import ExperimentResult, prepare_run_dir, run_experiment, sample_from_saved_model, save_experiment

__all__ = [
    "AreaVerdict",
    "CONCEPTS",
    "ExperimentResult",
    "FIGURES",
    "MetricExplanation",
    "assess",
    "documented_metrics",
    "explain",
    "prepare_run_dir",
    "run_experiment",
    "sample_from_saved_model",
    "save_experiment",
]
