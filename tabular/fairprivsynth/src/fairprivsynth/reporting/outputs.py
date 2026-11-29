"""Experiment output folders: synthetic data, saved model, both reports, figures and the JSON report.

* :func:`run_experiment` fits, samples, evaluates and writes everything in one call.
* :func:`save_experiment` writes the outputs for a synthesizer you fitted and evaluated yourself.
* :func:`sample_from_saved_model` generates more records from a saved model without retraining and writes a
  separate sampling folder.

Every run gets its own folder. An existing non-empty folder is never overwritten unless ``overwrite=True``: a
numbered sibling (``<name>_2``, ``<name>_3``, ...) is used instead and reported.
"""

from __future__ import annotations

import copy
import os
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from .. import __version__
from ..utils import environment_info, get_logger
from .assessment import assess
from .console import format_summary
from .experiment_report import build_experiment_report
from .technical_report import build_technical_report

log = get_logger("reporting")

SYNTHETIC_CSV = "synthetic.csv"
MODEL_DIR = "model"
EXPERIMENT_REPORT = "experiment_report.md"
TECHNICAL_REPORT = "technical_report.md"
VISUALIZATIONS = "visualizations"
JSON_REPORT = "evaluation_report.json"


@dataclass
class RunContext:
    """Everything the report builders need besides the :class:`~fairprivsynth.EvaluationReport`."""

    name: str
    kind: str  # "training" or "sampling"
    created: str
    n_synthetic: int
    synth_info: dict
    files: dict
    figures: dict = field(default_factory=dict)  # {name: path relative to the run folder}
    status: str = "Completed"
    model_dir: str | None = None
    sample_seed: int | None = None
    cv_report: object = None
    column_descriptions: dict | None = None
    missing_counts: dict | None = None
    synthetic_checks: dict | None = None
    extra_warnings: list = field(default_factory=list)


@dataclass
class ExperimentResult:
    """Result of :func:`run_experiment`, :func:`save_experiment` or :func:`sample_from_saved_model`.

    Attributes:
        out_dir: The run folder actually written (may differ from the requested one; see the module docstring).
        synthesizer: The fitted (or loaded) :class:`~fairprivsynth.TabularSynthesizer`.
        synthetic: The synthetic records.
        report: The :class:`~fairprivsynth.EvaluationReport`, or ``None`` for a sampling run without real data.
        cv_report: The :class:`~fairprivsynth.evaluation.cv.CVReport` when cross-validation was run.
        paths: ``{output name: path}``.
        verdicts: ``{area: AreaVerdict}`` (empty without an evaluation).
        summary: The terminal summary text.
    """

    out_dir: str
    synthesizer: object
    synthetic: pd.DataFrame
    report: object
    cv_report: object
    paths: dict
    verdicts: dict
    summary: str


# ---------------------------------------------------------------------------------------------- folders
def prepare_run_dir(path: str, overwrite: bool = False) -> str:
    """Create a fresh run folder and return its path.

    An existing non-empty ``path`` is kept: the first free ``<path>_2``, ``<path>_3``, ... is used instead, unless
    ``overwrite=True``, which deletes it first.
    """
    path = os.path.normpath(path)
    if os.path.isdir(path) and os.listdir(path):
        if overwrite:
            log.warning("overwriting existing run folder %s", path)
            shutil.rmtree(path)
        else:
            i = 2
            while os.path.exists(f"{path}_{i}"):
                i += 1
            log.info("%s already contains results; writing this run to %s_%d instead", path, path, i)
            path = f"{path}_{i}"
    os.makedirs(path, exist_ok=True)
    return path


def _now() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S (UTC%z)")


# ---------------------------------------------------------------------------------------------- facts
def synthesizer_info(syn, report=None, saved_meta: dict | None = None) -> dict:
    """Facts about a fitted or loaded synthesizer used by both reports (no metric is computed)."""
    eff = syn.effective_config
    bank = syn.bank
    hist = dict(syn.history or {})
    return {
        "dataset": syn._rspec.name,
        "backend": eff.model.backend,
        "mode": syn.mode,
        "fairness_enabled": bool(eff.fairness.enabled),
        "privacy_enabled": bool(eff.privacy.enabled),
        "label": syn.spec.label,
        "sensitive": syn.spec.sensitive,
        "positive_label": (report.meta.get("positive_label") if report is not None else None),
        "target_type": syn.prep.target_type if syn.prep is not None else None,
        "label_categories": (
            [c for c in syn.prep.label_categories if c != "__missing__"]
            if syn.prep is not None and syn.prep.target_type == "classification" and syn.spec.label
            else None
        ),
        "schema": syn.schema_summary(),
        "exclusions": syn.exclusions.to_dict() if syn.exclusions else {},
        "profile": syn.profile.diagnostics if syn.profile is not None else {},
        "history": {k: v for k, v in hist.items() if k not in ("train_loss", "val_loss")},
        "train_loss": hist.get("train_loss"),
        "val_loss": hist.get("val_loss"),
        "effective": eff.to_dict(),
        "resolved_generation": (report.configuration.get("resolved_generation") if report is not None else None),
        "fit_info": dict(syn.fit_info or {}),
        "noise_params": bank.noise_params if (bank is not None and bank.privatized) else None,
        "label_repair_fitted": syn.label_repair is not None,
        "environment": environment_info(getattr(syn, "_device", None)),
        "package_version": __version__,
        "saved_version": (saved_meta or {}).get("version"),
    }


def _missing_counts(data: pd.DataFrame | None, schema: dict) -> dict | None:
    if data is None:
        return None
    return {c: int(data[c].isna().sum()) for c in schema if c in data.columns}


def synthetic_only_checks(syn, synthetic: pd.DataFrame) -> dict:
    """Checks that need only the synthetic rows and the fitted schema: validity, duplicates, label/group shares."""
    from ..evaluation.fidelity import duplicate_rate
    from ..evaluation.validity import validity_report

    rspec = syn._rspec
    empty = synthetic.iloc[:0]
    val = validity_report(empty, synthetic, syn.prep, rspec)
    val.pop("missingness", None)  # compares with real rows, which this run does not have
    dist = {}
    for col in (syn.spec.label, syn.spec.sensitive):
        if col and col in synthetic.columns and (col != syn.spec.label or syn.prep.target_type == "classification"):
            dist[col] = synthetic[col].astype(str).value_counts(normalize=True).sort_index().to_dict()
    return {
        "valid_row_fraction": val.get("valid_row_fraction"),
        "synthetic_duplicate_rate": duplicate_rate(synthetic),
        "validity": val,
        "distributions": dist,
    }


# ---------------------------------------------------------------------------------------------- writing
def _write_figures(report, vis_dir: str, run_dir: str, figures) -> dict:
    from ..report_figures import resolve_figures_option, write_report_figures

    plot_data = report.raw.get("plot_data") if report is not None else None
    if plot_data is None or not resolve_figures_option(figures):
        return {}
    written = write_report_figures(plot_data, vis_dir, report.fidelity, report.fairness,
                                   noise_tradeoff=report.noise_tradeoff,
                                   explanations=report.explanations)  # fmt: skip
    return {k: os.path.relpath(v, run_dir).replace(os.sep, "/") for k, v in written.items()}


def _write_outputs(run_dir, report, ctx, synthetic, figures, cv_report=None, verbose=True) -> ExperimentResult:
    """Write CSV, figures, JSON, both reports (figures first, so the reports embed them)."""
    t0 = time.time()
    log.info("writing the run folder %s (synthetic data, figures, reports)", run_dir)
    paths = {"synthetic": os.path.join(run_dir, SYNTHETIC_CSV)}
    synthetic.to_csv(paths["synthetic"], index=False)
    ctx.figures = _write_figures(report, os.path.join(run_dir, VISUALIZATIONS), run_dir, figures)
    if ctx.figures:
        paths["visualizations"] = os.path.join(run_dir, VISUALIZATIONS)
        ctx.files[f"{VISUALIZATIONS}/"] = "the figures embedded in both reports (" + ", ".join(
            f"`{os.path.basename(p)}`" for p in ctx.figures.values()) + ")"  # fmt: skip
    if report is not None:
        report.figures = dict(ctx.figures)  # the JSON report lists the same files
        paths["json"] = os.path.join(run_dir, JSON_REPORT)
        report.save_json(paths["json"])
    if cv_report is not None:
        p = cv_report.save(os.path.join(run_dir, "cv_report"), figures=False)
        paths["cv_markdown"], paths["cv_json"] = p["markdown"], p["json"]
    paths["experiment_report"] = os.path.join(run_dir, EXPERIMENT_REPORT)
    paths["technical_report"] = os.path.join(run_dir, TECHNICAL_REPORT)
    with open(paths["experiment_report"], "w", encoding="utf-8") as fh:
        fh.write(build_experiment_report(report, ctx))
    with open(paths["technical_report"], "w", encoding="utf-8") as fh:
        fh.write(build_technical_report(report, ctx))
    verdicts = assess(report) if report is not None else {}
    summary = format_summary(ctx, report, verdicts, run_dir)
    if verbose:
        print(summary)
    log.info("wrote run folder %s in %.1f s", run_dir, time.time() - t0)
    return ExperimentResult(run_dir, None, synthetic, report, cv_report, paths, verdicts, summary)


def _files(kind: str, has_report: bool, cv: bool, model_dir: str | None = None) -> dict:
    f = {SYNTHETIC_CSV: "the generated synthetic records (one row per record, same columns as the input)"}
    if kind == "training":
        f[f"{MODEL_DIR}/"] = ("the trained model and everything needed to generate more records later without the "
                              "original data: `TabularSynthesizer.load(...)`")  # fmt: skip
    else:
        f["(model used)"] = f"`{model_dir}`, loaded without retraining and left unchanged"
    f[EXPERIMENT_REPORT] = "the plain-English report of this run"
    f[TECHNICAL_REPORT] = "the technical report: every number, setting and definition"
    if has_report:
        f[JSON_REPORT] = "the same results in machine-readable JSON"
    if cv:
        f["cv_report.md / cv_report.json"] = "per-fold cross-validation results"
    return f


def save_experiment(
    synthesizer,
    synthetic: pd.DataFrame,
    report,
    out_dir: str,
    *,
    name: str | None = None,
    data: pd.DataFrame | None = None,
    cv_report=None,
    column_descriptions: dict | None = None,
    figures="auto",
    overwrite: bool = False,
    verbose: bool = True,
) -> ExperimentResult:
    """Write a complete run folder for a fitted synthesizer, its synthetic records and its evaluation.

    Writes ``synthetic.csv``, ``model/``, ``visualizations/`` (when matplotlib is installed and the evaluation has
    the data for them), ``evaluation_report.json``, ``technical_report.md`` and ``experiment_report.md``, and prints
    a short summary.

    Args:
        synthesizer: The fitted :class:`~fairprivsynth.TabularSynthesizer`.
        synthetic: The synthetic records that were evaluated.
        report: Its :class:`~fairprivsynth.EvaluationReport` (from ``synthesizer.evaluate(synthetic=...)``).
        out_dir: Run folder. An existing non-empty folder is not overwritten (see :func:`prepare_run_dir`).
        name: Experiment name (default: the folder name).
        data: The original input table, used only to count missing values per column for the reports.
        cv_report: Optional cross-validation report to summarise in both reports and save as ``cv_report.*``.
        column_descriptions: Optional ``{column: description}`` shown in the reports' column table.
        figures: ``"auto"`` (figures when matplotlib is installed), ``True`` (required) or ``False``.
        overwrite: Replace an existing folder instead of creating a numbered one.
        verbose: Print the summary.

    Returns:
        :class:`ExperimentResult` (its ``out_dir`` is the folder actually written).
    """
    run_dir = prepare_run_dir(out_dir, overwrite)
    info = synthesizer_info(synthesizer, report)
    model_path = os.path.join(run_dir, MODEL_DIR)
    synthesizer.save(model_path)
    ctx = RunContext(
        name=name or os.path.basename(run_dir),
        kind="training",
        created=_now(),
        n_synthetic=len(synthetic),
        synth_info=info,
        files=_files("training", report is not None, cv_report is not None),
        status=f"Completed: model trained, {len(synthetic):,} records generated, evaluation "
        + ("completed" if report is not None else "not run"),
        model_dir=model_path,
        cv_report=cv_report,
        column_descriptions=column_descriptions,
        missing_counts=_missing_counts(data, info["schema"]),
    )
    res = _write_outputs(run_dir, report, ctx, synthetic, figures, cv_report, verbose)
    res.paths["model"] = model_path
    res.synthesizer = synthesizer
    return res


def run_experiment(
    data: pd.DataFrame,
    spec,
    config=None,
    *,
    out_dir: str = "outputs/experiment",
    name: str | None = None,
    n_synthetic: int | None = None,
    holdout_size: float = 0.2,
    sample_seed: int | None = None,
    thresholds: dict | None = None,
    evaluation_config=None,
    noise_levels=None,
    cv_folds: int | None = None,
    explain: bool | None = None,
    column_descriptions: dict | None = None,
    figures="auto",
    overwrite: bool = False,
    verbose: bool = True,
) -> ExperimentResult:
    """Fit, generate, evaluate and write a complete run folder.

    Steps: fit on ``data`` with ``holdout_size`` of the rows reserved for evaluation → sample ``n_synthetic``
    records → evaluate against the reserved rows (and, with ``cv_folds``, cross-validate) → write the outputs of
    :func:`save_experiment`.

    Args:
        data: The real table.
        spec: :class:`~fairprivsynth.DatasetSpec` (label, sensitive attribute, column types).
        config: :class:`~fairprivsynth.SynthConfig` (default: ``SynthConfig()``, mode ``none``).
        out_dir: Run folder (never overwritten unless ``overwrite=True``).
        name: Experiment name (default: the folder name).
        n_synthetic: Records to generate (default: as many as the rows the generator was trained on, including its
            validation rows).
        holdout_size: Share of rows reserved for evaluation and never used for fitting.
        sample_seed: Seed of the sampling call (default: the configuration seed).
        thresholds: Acceptance thresholds (``EvaluationConfig.thresholds``), e.g. ``{"max_mean_ks": 0.3}``.
        evaluation_config: :class:`~fairprivsynth.EvaluationConfig` (default: ``config.evaluation``); ``thresholds``
            overrides its thresholds.
        noise_levels: Also run the privacy-noise trade-off (see :meth:`TabularSynthesizer.evaluate`).
        cv_folds: Also run ``cv_folds``-fold cross-validation on ``data`` (one model per fold).
        explain: Also explain the results (SHAP; ``EvaluationConfig.explain``): a report section and figures.
            ``None`` keeps the configuration's setting. Needs ``pip install "fairprivsynth[explain]"``.
        column_descriptions: ``{column: description}`` for the reports' column table.
        figures: ``"auto"``, ``True`` or ``False``.
        overwrite: Replace an existing run folder.
        verbose: Print the summary.

    Returns:
        :class:`ExperimentResult`.
    """
    from ..config import SynthConfig
    from ..synthesizer import TabularSynthesizer

    config = config or SynthConfig()
    syn = TabularSynthesizer(spec, config).fit(data, holdout_size=holdout_size)
    fi = syn.fit_info
    n = n_synthetic or int((fi.get("n_train") or 0) + (fi.get("n_validation") or 0)) or len(data)
    seed = config.seed if sample_seed is None else sample_seed
    synthetic = syn.sample(n, seed=seed)
    ec = copy.deepcopy(evaluation_config or config.evaluation)
    if thresholds is not None:
        ec.thresholds = dict(thresholds)
    if explain is not None:
        ec.explain = bool(explain)
    report = syn.evaluate(synthetic=synthetic, config=ec, noise_levels=noise_levels)
    cv = syn.evaluate_cv(data, n_splits=cv_folds, config=ec, progress=False) if cv_folds else None
    return save_experiment(syn, synthetic, report, out_dir, name=name, data=data, cv_report=cv,
                           column_descriptions=column_descriptions, figures=figures, overwrite=overwrite,
                           verbose=verbose)  # fmt: skip


def sample_from_saved_model(
    model_dir: str,
    n: int,
    *,
    seed: int | None = None,
    out_dir: str | None = None,
    name: str | None = None,
    real_data: pd.DataFrame | None = None,
    train_data: pd.DataFrame | None = None,
    thresholds: dict | None = None,
    evaluation_config=None,
    column_descriptions: dict | None = None,
    figures="auto",
    overwrite: bool = False,
    verbose: bool = True,
) -> ExperimentResult:
    """Generate more records from a saved model, without retraining, and write a separate sampling folder.

    The model folder is only read. The sampling folder contains ``synthetic.csv``, ``experiment_report.md`` and
    ``technical_report.md`` (and, with ``real_data``, ``evaluation_report.json`` and ``visualizations/``). Without
    ``real_data`` the reports contain only what the synthetic records and the saved model allow: model provenance,
    schema, configuration, training information, validity and duplicate checks, label/group shares.

    Args:
        model_dir: Folder written by :meth:`TabularSynthesizer.save` (e.g. ``outputs/basic_usage/model``).
        n: Number of records to generate.
        seed: Sampling seed (a different seed gives different records).
        out_dir: Sampling folder (default: ``<training run folder>_sampling`` next to the training run, e.g.
            ``outputs/basic_usage_sampling`` for ``outputs/basic_usage/model``; never overwritten unless
            ``overwrite=True``, numbered ``_2``, ``_3``, ... instead).
        name: Run name (default: the folder name).
        real_data: Real records NOT used for training. With them, fidelity, utility and fairness are evaluated (the
            library cannot check that they were not used for training).
        train_data: The original training records, if still available; enables the privacy attacks.
        thresholds: Acceptance thresholds for the evaluation with ``real_data``.
        evaluation_config: :class:`~fairprivsynth.EvaluationConfig` for that evaluation.
        column_descriptions: ``{column: description}`` for the column table.
        figures: ``"auto"``, ``True`` or ``False`` (figures need ``real_data``).
        overwrite: Replace an existing sampling folder.
        verbose: Print the summary.

    Returns:
        :class:`ExperimentResult` (``report`` is ``None`` without ``real_data``).
    """
    import json

    from ..synthesizer import TabularSynthesizer

    model_dir = os.path.normpath(model_dir)
    syn = TabularSynthesizer.load(model_dir)  # loading never trains
    with open(os.path.join(model_dir, "meta.json")) as fh:
        meta = json.load(fh)
    seed = syn.config.seed if seed is None else seed
    synthetic = syn.sample(n, seed=seed)
    report = None
    if real_data is not None:
        ec = copy.deepcopy(evaluation_config or syn.config.evaluation)
        if thresholds is not None:
            ec.thresholds = dict(thresholds)
        report = syn.evaluate(synthetic=synthetic, holdout=real_data, train=train_data, config=ec)
    if out_dir is None:  # next to the training run folder, never inside it: <run>_sampling
        parent = os.path.dirname(model_dir) or os.path.abspath(".")
        out_dir = parent + "_sampling"
    run_dir = prepare_run_dir(out_dir, overwrite)
    info = synthesizer_info(syn, report, meta)
    extra = [] if real_data is not None else [
        "No real records were supplied: similarity, usefulness, fairness and privacy were not evaluated."]  # fmt: skip
    ctx = RunContext(
        name=name or os.path.basename(run_dir),
        kind="sampling",
        created=_now(),
        n_synthetic=len(synthetic),
        synth_info=info,
        files=_files("sampling", report is not None, False, model_dir),
        status=f"Completed: {len(synthetic):,} records generated from a saved model (no retraining); evaluation "
        + ("completed" if report is not None else "not run (no real records supplied)"),
        model_dir=model_dir,
        sample_seed=seed,
        column_descriptions=column_descriptions,
        missing_counts=None,
        synthetic_checks=synthetic_only_checks(syn, synthetic),
        extra_warnings=extra,
    )
    res = _write_outputs(run_dir, report, ctx, synthetic, figures, None, verbose)
    res.synthesizer = syn
    res.paths["model"] = model_dir
    return res
