"""Command-line interface: ``fairprivsynth {profile,generate,sample,evaluate,holdout,cv,optimize,benchmark}``.

Every command that reads data takes a CSV file (``--data``) and the column roles (``--label``, ``--sensitive``).
Configuration comes from an optional JSON file (``--config``, a :meth:`SynthConfig.to_dict` dict), a named variant
(``--variant``), ``--mode`` / ``--backend`` and any number of ``--set SECTION.OPTION=JSON`` overrides, applied in
that order.

Exit codes:

* ``0`` success;
* ``1`` an acceptance threshold FAILED (``evaluate``, ``holdout``, ``cv``);
* ``2`` invalid command-line usage, or ``optimize`` found no configuration satisfying all constraints;
* ``3`` invalid input or configuration (missing file, bad JSON, unsupported data, invalid option);
* ``4`` unexpected internal error (a traceback is printed).

Run ``fairprivsynth <command> --help`` for the options of each command; ``docs/cli.md`` has worked examples.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from typing import Any

import pandas as pd

from . import __version__
from .config import MODES, SynthConfig
from .exceptions import ConfigError, FairPrivSynthError
from .spec import DatasetSpec
from .splitting import STRATIFY_OPTIONS
from .utils import setup_logging
from .variants import VARIANTS

EXIT_THRESHOLD_FAILED = 1
EXIT_INFEASIBLE = 2
EXIT_INPUT_ERROR = 3
EXIT_INTERNAL_ERROR = 4

LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
SELECTIONS = ("max_utility", "min_fairness_gap", "min_privacy_risk", "weighted")


class CLIInputError(FairPrivSynthError):
    """A file or value given on the command line cannot be used."""


def _load_json(path: str, what: str) -> Any:
    """Read a JSON file named on the command line, with an actionable error message."""
    try:
        with open(path) as fh:
            return json.load(fh)
    except FileNotFoundError as e:
        raise CLIInputError(f"{what} file not found: {path}") from e
    except json.JSONDecodeError as e:
        raise CLIInputError(f"{what} file {path} is not valid JSON: {e}") from e


def _read_csv(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except FileNotFoundError as e:
        raise CLIInputError(f"data file not found: {path}") from e


def _add_logging(p: argparse.ArgumentParser) -> None:
    p.add_argument("--log-level", default="INFO", type=str.upper, choices=LOG_LEVELS, help="logging verbosity")


def _add_figures(p: argparse.ArgumentParser) -> None:
    p.add_argument("--no-figures", action="store_true",
                   help="skip report figures (default: <out>_figures/ when matplotlib is installed)")  # fmt: skip


def _common(p: argparse.ArgumentParser, need_data: bool = True) -> None:
    """Arguments shared by every command that fits a model on a CSV file."""
    if need_data:
        p.add_argument("--data", required=True, help="input CSV file")
        p.add_argument("--label", default=None, help="target column (omit for target-free generation)")
        p.add_argument("--sensitive", default=None, help="sensitive attribute column (omit if there is none)")
        p.add_argument("--name", default="dataset", help="dataset name used in reports (and noise presets)")
        p.add_argument("--ordinal", nargs="*", default=[], help="ordinal columns, level order inferred from the data")
        p.add_argument("--ordinal-levels", default=None, help='ordinal levels as JSON, e.g. {"edu": ["low", "high"]}')
        p.add_argument("--categorical", nargs="*", default=[], help="columns forced to categorical (integer codes)")
        p.add_argument("--numerical", nargs="*", default=[], help="columns forced to continuous numeric")
        p.add_argument("--positive-label", default=None, help="favourable class for fairness metrics")
        p.add_argument("--min-group-count", type=int, default=15, help="minimum group size for fairness gaps")
    p.add_argument("--config", help="JSON file with a SynthConfig dict (as written by SynthConfig.save_json)")
    p.add_argument("--mode", choices=MODES, help="sets fairness.enabled / privacy.enabled")
    p.add_argument("--backend", choices=["vae", "copula"], help="generator: FairVAE (default) or Gaussian copula")
    p.add_argument(
        "--variant",
        default=None,
        choices=sorted(VARIANTS),
        help="named configuration preset (list them with `fairprivsynth variants`)",
    )
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.OPTION=JSON",
        help="config override, repeatable, e.g. --set training.epochs=50 --set privacy.target_sigma=0.2",
    )
    p.add_argument("--seed", type=int, default=None, help="random seed (default: from the config, else 42)")
    _add_logging(p)
    p.add_argument("--out", help="output path")


def _spec(a: argparse.Namespace) -> DatasetSpec:
    levels = {}
    if a.ordinal_levels:
        try:
            levels = json.loads(a.ordinal_levels)
        except json.JSONDecodeError as e:
            raise CLIInputError(f"--ordinal-levels is not valid JSON: {e}") from e
    return DatasetSpec(
        name=a.name,
        label=a.label,
        sensitive=a.sensitive,
        ordinal_columns=a.ordinal,
        ordinal=levels,
        categorical=a.categorical,
        numerical=a.numerical,
        min_group_count=a.min_group_count,
        positive_label=a.positive_label,
    )


def _eval_config(a: argparse.Namespace, cfg: SynthConfig):
    ec = cfg.evaluation
    if getattr(a, "thresholds", None):
        ec.thresholds = _load_json(a.thresholds, "thresholds")
    if getattr(a, "explain", False):
        ec.explain = True
    return ec.validate()


def _config(a: argparse.Namespace) -> SynthConfig:
    cfg = SynthConfig.load_json(a.config) if a.config else SynthConfig()
    if getattr(a, "variant", None):
        from .variants import variant_config

        cfg = variant_config(a.variant, a.mode or cfg.mode, seed=cfg.seed, base=cfg)
    if a.mode:
        cfg = cfg.with_overrides(mode=a.mode)
    if getattr(a, "backend", None):
        cfg = cfg.with_overrides(model={"backend": a.backend})
    for item in a.set:
        key, sep, val = item.partition("=")
        if not sep:
            raise CLIInputError(f"--set expects SECTION.OPTION=VALUE, got {item!r}")
        sec, _, opt = key.partition(".")
        try:
            v = json.loads(val)
        except json.JSONDecodeError:
            v = val  # plain strings may be given without JSON quotes
        cfg = cfg.with_overrides(**({sec: {opt: v}} if opt else {sec: v}))
    if a.seed is not None:
        cfg = cfg.with_overrides(seed=a.seed)
    return cfg.validate()


def _write(a: argparse.Namespace, text: str) -> None:
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(text)
    else:
        print(text)


def _save_report(a: argparse.Namespace, rep) -> int:
    if a.out:
        paths = rep.save(a.out, figures=False if getattr(a, "no_figures", False) else "auto")
        extra = f" and {len(paths['figures'])} figure(s)" if paths.get("figures") else ""
        print(f"wrote {paths['markdown']} and {paths['json']}{extra}")
    else:
        print(rep.to_markdown())
    print(f"acceptance: {rep.acceptance_overall}", file=sys.stderr)
    return EXIT_THRESHOLD_FAILED if rep.acceptance_overall == "FAIL" else 0


# ------------------------------------------------------------------------------------------------- commands
def cmd_run(a: argparse.Namespace) -> int:
    """``fairprivsynth run``: fit, generate, evaluate and write a complete run folder."""
    from .reporting import run_experiment

    cfg = _config(a)
    res = run_experiment(
        _read_csv(a.data),
        _spec(a),
        cfg,
        out_dir=a.out or os.path.join("outputs", a.name),
        name=a.experiment_name,
        n_synthetic=a.n,
        holdout_size=a.test_size,
        sample_seed=a.sample_seed,
        thresholds=_load_json(a.thresholds, "thresholds") if a.thresholds else None,
        evaluation_config=cfg.evaluation,
        noise_levels=_noise_levels(a.noise_levels),
        cv_folds=a.cv_folds,
        explain=True if a.explain else None,
        column_descriptions=_load_json(a.descriptions, "descriptions") if a.descriptions else None,
        figures=False if a.no_figures else "auto",
        overwrite=a.overwrite,
    )
    return EXIT_THRESHOLD_FAILED if res.report.acceptance_overall == "FAIL" else 0


def cmd_resample(a: argparse.Namespace) -> int:
    """``fairprivsynth resample``: generate more records from a saved model (no retraining) into a new folder."""
    from .reporting import sample_from_saved_model

    res = sample_from_saved_model(
        a.model,
        a.n,
        seed=a.seed,
        out_dir=a.out,
        real_data=_read_csv(a.real_data) if a.real_data else None,
        train_data=_read_csv(a.train_data) if a.train_data else None,
        thresholds=_load_json(a.thresholds, "thresholds") if a.thresholds else None,
        figures=False if a.no_figures else "auto",
        overwrite=a.overwrite,
    )
    return EXIT_THRESHOLD_FAILED if res.report is not None and res.report.acceptance_overall == "FAIL" else 0


def cmd_profile(a: argparse.Namespace) -> int:
    """``fairprivsynth profile``: write the dataset profile as JSON."""
    from .profiling import profile_dataset

    _write(a, profile_dataset(_read_csv(a.data), _spec(a)).to_json())
    return 0


def cmd_generate(a: argparse.Namespace) -> int:
    """``fairprivsynth generate``: fit on ``--data`` and write synthetic rows (optionally save the model)."""
    from .synthesizer import TabularSynthesizer

    syn = TabularSynthesizer(_spec(a), _config(a)).fit(_read_csv(a.data))
    out = syn.sample(a.n)
    out.to_csv(a.out or "synthetic.csv", index=False)
    if a.save_model:
        syn.save(a.save_model)
    print(f"mode={syn.mode}: wrote {len(out)} rows to {a.out or 'synthetic.csv'}")
    return 0


def cmd_sample(a: argparse.Namespace) -> int:
    """``fairprivsynth sample``: sample rows from a saved model directory."""
    from .synthesizer import TabularSynthesizer

    syn = TabularSynthesizer.load(a.model)
    syn.sample(a.n, seed=a.seed).to_csv(a.out or "synthetic.csv", index=False)
    return 0


def cmd_evaluate(a: argparse.Namespace) -> int:
    """``fairprivsynth evaluate``: evaluate a saved model against held-out rows."""
    from .synthesizer import TabularSynthesizer

    syn = TabularSynthesizer.load(a.model)
    ec = syn.config.evaluation
    if a.thresholds:
        ec.thresholds = _load_json(a.thresholds, "thresholds")
    rep = syn.evaluate(
        holdout=_read_csv(a.test),
        train=_read_csv(a.train) if a.train else None,
        n_samples=a.n,
        seed=a.seed,
        config=ec,
    )
    return _save_report(a, rep)


def cmd_holdout(a: argparse.Namespace) -> int:
    """``fairprivsynth holdout``: fit on a stratified split and evaluate on the held-out part."""
    from .synthesizer import TabularSynthesizer

    cfg = _config(a)
    syn = TabularSynthesizer(_spec(a), cfg)
    rep = syn.evaluate_holdout(
        _read_csv(a.data), config=_eval_config(a, cfg), test_size=a.test_size, random_state=a.seed,
        noise_levels=_noise_levels(a.noise_levels),
    )  # fmt: skip
    return _save_report(a, rep)


def _noise_levels(text: str | None):
    """Parse ``--noise-levels``: ``default`` or comma-separated non-negative numbers; ``None`` when not given."""
    if text is None:
        return None
    if text.strip().lower() == "default":
        return True
    try:
        levels = [float(v) for v in text.split(",") if v.strip()]
    except ValueError as e:
        raise ConfigError(f"--noise-levels: expected 'default' or numbers like 0,0.1,0.5,1, got {text!r}") from e
    if not levels or min(levels) < 0:
        raise ConfigError(f"--noise-levels: expected non-negative numbers, got {text!r}")
    return levels


def cmd_cv(a: argparse.Namespace) -> int:
    """``fairprivsynth cv``: k-fold cross-validation."""
    from .synthesizer import TabularSynthesizer

    cfg = _config(a)
    syn = TabularSynthesizer(_spec(a), cfg)
    rep = syn.evaluate_cv(
        _read_csv(a.data),
        n_splits=a.n_splits,
        random_state=a.seed,
        config=_eval_config(a, cfg),
        stratify=a.stratify,
        progress=True,
    )
    return _save_report(a, rep)


def cmd_optimize(a: argparse.Namespace) -> int:
    """``fairprivsynth optimize``: constraint-driven search; exit code 2 when infeasible."""
    from .optimization import Constraints, SearchSpace, optimize

    cons = Constraints.from_dict(_load_json(a.constraints, "constraints"))
    space = None
    if a.space:
        raw = _load_json(a.space, "search space")
        space = SearchSpace(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in raw.items()})
    seed = a.seed if a.seed is not None else 42  # explicit check: --seed 0 is a valid seed
    res = optimize(_read_csv(a.data), _spec(a), cons, _config(a), space, selection=a.selection, seed=seed)
    _write(a, res.to_markdown() if (a.out or "").endswith(".md") else res.to_json())
    print(res.message, file=sys.stderr)
    return 0 if res.feasible else EXIT_INFEASIBLE


def cmd_variants(a: argparse.Namespace) -> int:
    """Print the named configuration presets with a one-line description each."""
    from .variants import VARIANT_DESCRIPTIONS

    for name, text in VARIANT_DESCRIPTIONS.items():
        print(f"{name}\n    {text}")
    return 0


def cmd_benchmark(a: argparse.Namespace) -> int:
    """``fairprivsynth benchmark``: compare modes over seeded splits."""
    from .benchmark import compare_modes

    res = compare_modes(
        _read_csv(a.data),
        _spec(a),
        _config(a),
        modes=tuple(a.modes),
        seeds=tuple(range(a.n_seeds)),
        test_size=a.test_size,
    )
    _write(a, res.to_markdown() if (a.out or "").endswith(".md") else res.to_json())
    return 0


# ------------------------------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    """Build the ``fairprivsynth`` argument parser."""
    ap = argparse.ArgumentParser(
        prog="fairprivsynth",
        description="Fairness- and privacy-aware synthetic tabular data generation.",
        epilog="Exit codes: 0 ok, 1 threshold FAILED, 2 usage error / optimize infeasible, 3 input or config "
        "error, 4 internal error.",
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    p = sub.add_parser("run", help="fit, generate, evaluate and write a run folder with both reports (recommended)")
    _common(p)
    p.add_argument("--n", type=int, help="synthetic records to generate (default: number of training rows)")
    p.add_argument("--test-size", type=float, default=0.2, help="share of rows reserved for evaluation (default 0.2)")
    p.add_argument("--sample-seed", type=int, default=None, help="sampling seed (default: the configuration seed)")
    p.add_argument("--thresholds", help="JSON file with acceptance thresholds")
    p.add_argument("--noise-levels", default=None, metavar="LEVELS",
                   help="also run the privacy-noise trade-off, e.g. 0,0.1,0.5,1 (or 'default')")  # fmt: skip
    p.add_argument("--cv-folds", type=int, default=None, help="also run k-fold cross-validation")
    p.add_argument("--explain", action="store_true",
                   help='also explain the results with SHAP (needs pip install "fairprivsynth[explain]")')  # fmt: skip
    p.add_argument("--descriptions", help="JSON file {column: description} for the reports' column table")
    p.add_argument("--experiment-name", default=None, help="name shown in the reports (default: the folder name)")
    p.add_argument("--overwrite", action="store_true", help="replace an existing run folder")
    p.add_argument("--no-figures", action="store_true", help="skip the visualizations")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("resample", help="generate more records from a saved model without retraining (new folder)")
    p.add_argument("--model", required=True, help="model directory, e.g. outputs/my_run/model")
    p.add_argument("--n", type=int, required=True, help="records to generate")
    p.add_argument("--seed", type=int, help="sampling seed")
    p.add_argument("--out", help="sampling folder (default: <run folder>_sampling)")
    p.add_argument("--real-data", help="CSV of real records NOT used for training (enables the evaluation)")
    p.add_argument("--train-data", help="CSV of the original training records (enables the privacy attacks)")
    p.add_argument("--thresholds", help="JSON file with acceptance thresholds")
    p.add_argument("--overwrite", action="store_true", help="replace an existing sampling folder")
    p.add_argument("--no-figures", action="store_true", help="skip the visualizations")
    _add_logging(p)
    p.set_defaults(fn=cmd_resample)

    p = sub.add_parser("profile", help="profile a CSV: inferred types, missingness, imbalance, proxies (JSON)")
    _common(p)
    p.set_defaults(fn=cmd_profile)

    p = sub.add_parser("generate", help="fit a model on a CSV and write synthetic rows")
    _common(p)
    p.add_argument("--n", type=int, help="rows to generate (default: number of training rows)")
    p.add_argument("--save-model", help="also save the fitted model to this directory")
    p.set_defaults(fn=cmd_generate)

    p = sub.add_parser("sample", help="sample rows from a saved model directory")
    p.add_argument("--model", required=True, help="directory written by generate --save-model")
    p.add_argument("--n", type=int, required=True, help="rows to generate")
    p.add_argument("--seed", type=int, help="sampling seed")
    p.add_argument("--out", help="output CSV (default synthetic.csv)")
    _add_logging(p)
    p.set_defaults(fn=cmd_sample)

    p = sub.add_parser("evaluate", help="evaluate a saved model against held-out real rows")
    p.add_argument("--model", required=True, help="directory written by generate --save-model")
    p.add_argument("--test", required=True, help="CSV of held-out real rows never used for fitting")
    p.add_argument("--train", help="CSV of the training rows (enables privacy attacks and real-data references)")
    p.add_argument("--n", type=int, help="synthetic rows to sample for the evaluation")
    p.add_argument("--seed", type=int, help="evaluation seed")
    p.add_argument("--out", help="report path prefix (writes .md and .json)")
    p.add_argument("--thresholds", help="JSON file with acceptance thresholds")
    _add_logging(p)
    _add_figures(p)
    p.set_defaults(fn=cmd_evaluate)

    p = sub.add_parser("holdout", help="fit on a stratified split of --data and evaluate on the held-out part")
    _common(p)
    p.add_argument("--test-size", type=float, default=0.2, help="held-out share (default 0.2)")
    p.add_argument("--thresholds", help="JSON file with acceptance thresholds")
    p.add_argument("--noise-levels", default=None, metavar="LEVELS",
                   help="also run the privacy-noise trade-off at these latent-noise levels, e.g. 0,0.1,0.5,1 "
                        "(or 'default'); one extra evaluation per level")  # fmt: skip
    p.add_argument("--explain", action="store_true",
                   help='also explain the results with SHAP (needs pip install "fairprivsynth[explain]")')  # fmt: skip
    _add_figures(p)
    p.set_defaults(fn=cmd_holdout)

    p = sub.add_parser("cv", help="k-fold cross-validation (independent model per fold)")
    _common(p)
    p.add_argument("--n-splits", type=int, default=5, help="number of folds (default 5)")
    p.add_argument("--stratify", default="auto", choices=STRATIFY_OPTIONS, help="fold stratification")
    p.add_argument("--thresholds", help="JSON file with acceptance thresholds")
    _add_figures(p)
    p.set_defaults(fn=cmd_cv)

    p = sub.add_parser("optimize", help="constraint-driven search over mechanisms and strengths")
    _common(p)
    p.add_argument("--constraints", required=True, help="JSON file: Constraints dict or flat thresholds")
    p.add_argument("--space", help="JSON file with SearchSpace overrides")
    p.add_argument("--selection", default="max_utility", choices=SELECTIONS, help="how to pick among feasible")
    p.set_defaults(fn=cmd_optimize)

    p = sub.add_parser("variants", help="list the named configuration presets for --variant")
    p.add_argument("--log-level", type=str.upper, default="INFO", choices=LOG_LEVELS,
                   help=argparse.SUPPRESS)  # fmt: skip
    p.set_defaults(fn=cmd_variants)

    p = sub.add_parser("benchmark", help="compare operating modes over repeated seeded splits")
    _common(p)
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES, help="modes to compare")
    p.add_argument("--n-seeds", type=int, default=3, help="number of seeds / splits (default 3)")
    p.add_argument("--test-size", type=float, default=0.25, help="held-out share per split (default 0.25)")
    p.set_defaults(fn=cmd_benchmark)
    return ap


def main(argv: list[str] | None = None) -> None:
    """Entry point of the ``fairprivsynth`` command. Exits with the codes listed in the module docstring."""
    ap = build_parser()
    a = ap.parse_args(argv)
    setup_logging(a.log_level)
    try:
        code = a.fn(a)
    except (
        FairPrivSynthError,
        FileNotFoundError,
        NotADirectoryError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
    ) as e:
        print(f"fairprivsynth: error: {e}", file=sys.stderr)
        sys.exit(EXIT_INPUT_ERROR)
    except Exception:  # anything else is a bug: show the traceback, distinct exit code
        traceback.print_exc()
        sys.exit(EXIT_INTERNAL_ERROR)
    if code:
        sys.exit(code)


if __name__ == "__main__":
    main()
