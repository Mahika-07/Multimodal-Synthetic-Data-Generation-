"""FairPrivSynth: fairness- and privacy-aware synthetic tabular data generation.

The everyday workflow needs only a handful of names from the package root::

    from fairprivsynth import DatasetSpec, SynthConfig, TabularSynthesizer

    spec = DatasetSpec(label="approved", sensitive="sex")
    synthesizer = TabularSynthesizer(spec, SynthConfig(mode="both", random_state=0))
    synthesizer.fit(df, holdout_size=0.2)
    synthetic = synthesizer.sample(n=1000)
    report = synthesizer.evaluate()

Or, to get a complete run folder (synthetic.csv, model/, experiment_report.md, technical_report.md,
visualizations/) in one call::

    from fairprivsynth import run_experiment

    result = run_experiment(df, spec, SynthConfig(mode="both"), out_dir="outputs/my_experiment")

Main entry points:

* :class:`TabularSynthesizer` -- fit, sample, evaluate (single holdout or cross-validation), save and load.
* :class:`DatasetSpec` -- which columns are the label and the sensitive attribute, plus optional type overrides.
* :class:`SynthConfig` and its sections -- every model, training, fairness, privacy, generation and evaluation setting.
* :class:`EvaluationReport` / :class:`CVReport` -- structured results with Markdown and JSON export.
* :func:`run_experiment`, :func:`save_experiment`, :func:`sample_from_saved_model` -- run folders with a
  plain-English and a technical report (:mod:`fairprivsynth.reporting`).

Specialised functionality lives in submodules (``fairprivsynth.optimization``, ``fairprivsynth.benchmark``,
``fairprivsynth.variants``, ``fairprivsynth.datasets``, ``fairprivsynth.loaders``, ``fairprivsynth.privacy``, ...).

Backward-compatible aliases: ``FairPrivSynthesizer`` (= :class:`TabularSynthesizer`) and ``EvalConfig``
(= :class:`EvaluationConfig`).

Importing the package does not download data, train models, create files or start experiments.
"""

__version__ = "0.6.0"

from .config import (
    EvalConfig,
    EvaluationConfig,
    FairnessConfig,
    GenerationConfig,
    ModelConfig,
    PreprocessingConfig,
    PrivacyConfig,
    SynthConfig,
    TrainingConfig,
    apply_size_tier,
)
from .evaluation import CVReport, EvaluationReport
from .exceptions import ConfigError, FairPrivSynthError, LeakageError, NotFittedError, SpecError, UnsupportedDataError
from .profiling import DatasetProfile, profile_dataset
from .reporting import ExperimentResult, run_experiment, sample_from_saved_model, save_experiment
from .spec import DatasetSpec
from .splits import DataSplit, split_data
from .synthesizer import FairPrivSynthesizer, TabularSynthesizer

__all__ = [
    "__version__",
    # synthesizer
    "TabularSynthesizer",
    "FairPrivSynthesizer",
    # data description and splitting
    "DatasetSpec",
    "DataSplit",
    "split_data",
    "DatasetProfile",
    "profile_dataset",
    # configuration
    "SynthConfig",
    "PreprocessingConfig",
    "ModelConfig",
    "TrainingConfig",
    "FairnessConfig",
    "PrivacyConfig",
    "GenerationConfig",
    "EvaluationConfig",
    "EvalConfig",
    "apply_size_tier",
    # reports
    "EvaluationReport",
    "CVReport",
    # run folders and reports
    "run_experiment",
    "save_experiment",
    "sample_from_saved_model",
    "ExperimentResult",
    # exceptions
    "FairPrivSynthError",
    "ConfigError",
    "SpecError",
    "UnsupportedDataError",
    "NotFittedError",
    "LeakageError",
]
