"""fair_synthetic_images: dataset-agnostic synthetic image generation with explicitly selected protections.

    FairSyntheticGenerator(mode="none" | "privacy" | "fairness" | "privacy_fairness", dataset=DatasetConfig(...), ...)

* privacy  = latent identity anonymisation of the CelebA / ISIC privacy notebooks (empirical; NOT differential privacy)
* fairness = Variant D of the fairness notebook (conditional MMD + soft Equalized-Odds encoder, composition control, quality gates)
* privacy_fairness = privacy at the data boundary, then the unchanged fairness pipeline on anonymised data (docs/ARCHITECTURE.md)
Importing the package downloads nothing and does not import transformers / diffusers. See README.md for scope and limitations.
"""
__version__ = "0.2.4"

from .composition import composition_quota, integer_quota, make_plan
from .config import (DatasetConfig, FairnessConfig, GenerationConfig, IntegrationConfig, LatentConfig, MODES, PrivacyConfig)
from .data import DatasetReport, ImageDataset, assert_disjoint, split_dataset
from .encoders import (ConditionalDecoder, FeatureExtractor, HFDinoEncoder, HFDualStreamExtractor, ImageEncoder, KandinskyDecoder,
                       TorchvisionResNetEmbedder)
from .evaluation import EvaluationReport, evaluate
from .evaluation.fairness import audit_composition, bootstrap_ci, evaluate_predictions, fairness_metrics, paired_bootstrap
from .evaluation.privacy import FeatureAttacker, IdentityAttacker, MetricHeadAttacker
from .evaluation.quality import fidelity_report
from .generation import GenerationReport
from .pipeline import DecoderGenerationReport, FairSyntheticGenerator, FitReport
from .utils import CheckpointError, ConfigError, DataValidationError, FairSynthError, setup_logging

__all__ = ["FairSyntheticGenerator", "DatasetConfig", "LatentConfig", "FairnessConfig", "PrivacyConfig", "IntegrationConfig", "GenerationConfig",
           "MODES", "ImageDataset", "DatasetReport", "split_dataset", "assert_disjoint", "FeatureExtractor", "HFDualStreamExtractor",
           "ImageEncoder", "HFDinoEncoder", "ConditionalDecoder", "KandinskyDecoder", "TorchvisionResNetEmbedder", "evaluate",
           "EvaluationReport", "IdentityAttacker", "FeatureAttacker", "MetricHeadAttacker", "fairness_metrics", "evaluate_predictions",
           "bootstrap_ci", "paired_bootstrap", "fidelity_report", "audit_composition", "composition_quota", "integer_quota", "make_plan",
           "GenerationReport", "DecoderGenerationReport", "FitReport", "setup_logging", "FairSynthError", "ConfigError",
           "DataValidationError", "CheckpointError", "__version__"]
