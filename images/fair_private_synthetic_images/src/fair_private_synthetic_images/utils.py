"""Small shared helpers: seeding, device selection, errors, logging."""
from __future__ import annotations

import logging
import random

import numpy as np
import torch

logger = logging.getLogger("fair_synthetic_images")


class FairSynthError(Exception):
    """Base class for all errors raised on purpose by this library."""


class ConfigError(FairSynthError, ValueError):
    """An invalid or unsupported configuration value."""


class DataValidationError(FairSynthError, ValueError):
    """The supplied dataset / metadata cannot be used (missing labels, missing files, empty groups, ...)."""


class CheckpointError(FairSynthError, RuntimeError):
    """A checkpoint is missing, malformed, or incompatible with the supplied extractor / configuration."""


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def setup_logging(level: str = "INFO") -> None:
    """Opt-in console logging (the library never configures logging on import)."""
    logging.basicConfig(level=getattr(logging, level.upper()), format="%(asctime)s %(name)s %(levelname)s: %(message)s")
    logger.setLevel(getattr(logging, level.upper()))


def autocast(device: torch.device, enabled: bool):
    """fp16 autocast on CUDA only (as in the reference notebook); a no-op elsewhere."""
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled and device.type == "cuda")
