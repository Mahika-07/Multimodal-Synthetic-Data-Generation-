"""Shared helpers: seeding, device selection, logging, JSON serialisation."""

from __future__ import annotations

import json
import logging
import math
import random
from dataclasses import asdict, is_dataclass
from typing import Any

import numpy as np

LOGGER_NAME = "fairprivsynth"


def get_logger(name: str | None = None) -> logging.Logger:
    """Logger under the ``fairprivsynth`` namespace (the library never configures handlers on import)."""
    return logging.getLogger(f"{LOGGER_NAME}.{name}" if name else LOGGER_NAME)


def setup_logging(level: str | int = "INFO") -> None:
    """Show the library's log messages on the console (stderr).

    Adds one handler to the ``fairprivsynth`` logger and sets its level. Calling it again only changes the level.
    The library never calls this itself: without it, Python shows only warnings and errors.

    Args:
        level: ``"DEBUG"``, ``"INFO"`` (default), ``"WARNING"`` or ``"ERROR"`` (any case), or a ``logging`` level
            number such as ``logging.WARNING``.

    Raises:
        ValueError: If ``level`` is not a known level name.
    """
    if isinstance(level, str):
        name = level.strip().upper()
        if not isinstance(logging.getLevelName(name), int):
            raise ValueError(f"unknown logging level {level!r}; use DEBUG, INFO, WARNING or ERROR")
        level = name
    logger = logging.getLogger(LOGGER_NAME)
    if not any(getattr(h, "_fps_handler", False) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))
        handler._fps_handler = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    logger.setLevel(level)


def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch. CPU runs are reproducible; GPU runs are
    seeded but not guaranteed bit-identical (non-deterministic CUDA kernels)."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(pref: str = "auto"):
    """``torch.device`` for ``"auto"`` (CUDA if available, else CPU) or an explicit device string."""
    import torch

    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy / dataclass / NaN values into strict-JSON-safe objects."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return to_jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def dumps(obj: Any, **kw) -> str:
    """Strict JSON (NaN/inf -> null, numpy types converted), indented by default."""
    return json.dumps(to_jsonable(obj), indent=kw.pop("indent", 2), **kw)


# --------------------------------------------------------------------------- small stats helpers
def cramers_v(a, b) -> float:
    """Bias-corrected Cramér's V between two categorical series (0..1)."""
    import pandas as pd
    from scipy.stats import chi2_contingency

    ct = pd.crosstab(pd.Series(a).astype(str).to_numpy(), pd.Series(b).astype(str).to_numpy())
    r, k = ct.shape
    n = ct.to_numpy().sum()
    if r < 2 or k < 2 or n < 2:
        return 0.0
    chi2 = chi2_contingency(ct.to_numpy(), correction=False)[0]
    phi2 = chi2 / n
    phi2c = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    d = min(kc - 1, rc - 1)
    return float(np.sqrt(phi2c / d)) if d > 0 else 0.0


def resolve_positive_label(values, preferred=None):
    """Pick the 'positive' class used by one-vs-rest fairness metrics.

    ``preferred`` wins if present (matched by string equality). Otherwise the largest
    value (numeric order if all values parse as numbers, else lexicographic), e.g.
    '>50K' for Adult, 1 for COMPAS two_year_recid, 2 for German credit.
    """
    import pandas as pd

    uniq = pd.Series(values).dropna().unique().tolist()
    if not uniq:
        return None
    if preferred is not None:
        for u in uniq:
            if str(u) == str(preferred):
                return u
    try:
        return sorted(uniq, key=lambda v: float(v))[-1]
    except (TypeError, ValueError):
        return sorted(uniq, key=str)[-1]


def environment_info(device=None) -> dict:
    """Package / hardware versions recorded in every report (reproducibility)."""
    import os
    import platform
    import sys

    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
    }
    for mod in ("numpy", "pandas", "sklearn", "scipy", "torch", "joblib"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # pragma: no cover
            info[mod] = None
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        info["torch_deterministic_algorithms"] = bool(torch.are_deterministic_algorithms_enabled())
    except Exception:  # pragma: no cover
        pass
    info["device"] = None if device is None else str(device)
    return info


def row_keys(df, cols=None):
    """Hash of each row (floats rounded to 6 decimals, NaN-safe); used for exact-match / overlap bookkeeping."""
    import pandas as pd

    d = (df[cols] if cols is not None else df).copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(6)
    return pd.util.hash_pandas_object(d.astype(str), index=False)
