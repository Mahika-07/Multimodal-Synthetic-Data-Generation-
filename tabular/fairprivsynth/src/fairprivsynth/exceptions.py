"""Exception hierarchy. All library errors derive from :class:`FairPrivSynthError`."""

from __future__ import annotations


class FairPrivSynthError(Exception):
    """Base class for all errors raised deliberately by this library."""


class ConfigError(FairPrivSynthError, ValueError):
    """Invalid or unsupported configuration (or configuration combination)."""


class SpecError(FairPrivSynthError, ValueError):
    """Invalid :class:`DatasetSpec` (e.g. a column that does not exist, overlapping type overrides)."""


class UnsupportedDataError(FairPrivSynthError, ValueError):
    """The input table contains something this library does not support (and says what to do about it)."""


class NotFittedError(FairPrivSynthError, RuntimeError):
    """A method that needs a fitted synthesizer was called before ``fit``."""


class LeakageError(FairPrivSynthError, RuntimeError):
    """Train / validation / test partitions overlap, or held-out data would be used for fitting."""
