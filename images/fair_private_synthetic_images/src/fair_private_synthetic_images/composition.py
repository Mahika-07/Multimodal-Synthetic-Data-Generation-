"""Demographic composition control: which (target, sensitive) mix the generated set should have, as exact integer quotas.

Cell order everywhere: g = 2 * target + sensitive  ->  (t0,s0), (t0,s1), (t1,s0), (t1,s1).

Modes (reference: notebook "Experiment 1", where ``sensitive_balanced`` was called ``gender_balanced``):
  natural             q(t, s) = observed training composition P_train(t, s)
  sensitive_balanced  q(t, s) = P_train(t) / 2   -> the two sensitive groups are equal inside each target class; target prevalence preserved
  group_balanced      q(t, s) = 1/4               -> all four cells equal (default of the library)
  custom              q(t, s) = user-given shares (normalised)

Targets are integer quotas by largest-remainder allocation (they sum exactly to the requested total and are within one image of the ideal
share). A target that the pipeline cannot meet is never silently re-targeted: see ``GenerationReport``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from .utils import ConfigError


def integer_quota(weights: Sequence[float], total: int) -> np.ndarray:
    """Largest-remainder allocation of ``total`` items proportionally to ``weights``. Sums exactly to ``total``; every entry is within 1 of
    its exact share; ties between equal remainders are broken by index (deterministic)."""
    w = np.asarray(weights, dtype=float)
    if (w < 0).any() or not np.isfinite(w).all() or w.sum() <= 0 or total < 0:
        raise ConfigError(f"invalid quota request: weights={w.tolist()}, total={total}")
    exact = np.round(total * w / w.sum(), 9)
    q = np.floor(exact).astype(int)
    order = np.lexsort((np.arange(len(w)), -(exact - q)))
    q[order[: total - int(q.sum())]] += 1
    assert q.sum() == total and np.abs(q - exact).max() < 1.0 + 1e-9
    return q


def parse_custom(spec) -> np.ndarray:
    """Custom proportions -> 4 non-negative weights in cell order. Accepts {(t, s): share}, {"t_s": share} / {"t,s": share}, or a length-4 sequence.
    Cells that are not mentioned get 0."""
    w = np.zeros(4)
    if isinstance(spec, dict):
        for k, v in spec.items():
            if isinstance(k, str):
                parts = k.replace(",", "_").split("_")
                if len(parts) != 2 or not all(p in ("0", "1") for p in parts):
                    raise ConfigError(f"custom_proportions key {k!r} must look like '1_0' (target_sensitive)")
                k = (int(parts[0]), int(parts[1]))
            if not (isinstance(k, tuple) and len(k) == 2 and k[0] in (0, 1) and k[1] in (0, 1)):
                raise ConfigError(f"custom_proportions key {k!r} must be a (target, sensitive) tuple of 0/1")
            w[2 * k[0] + k[1]] = float(v)
    else:
        w = np.asarray(spec, dtype=float)
        if w.shape != (4,):
            raise ConfigError("custom_proportions given as a sequence must have length 4 (cell order t0s0, t0s1, t1s0, t1s1)")
    if (w < 0).any() or not np.isfinite(w).all() or w.sum() <= 0:
        raise ConfigError(f"custom_proportions must be non-negative with a positive sum, got {w.tolist()}")
    return w


def composition_shares(mode: str, train_counts: Sequence[int], custom=None) -> np.ndarray:
    """The ideal (non-integer) share of each cell for a composition mode."""
    c = np.asarray(train_counts, dtype=float)
    if c.shape != (4,) or c.sum() <= 0:
        raise ConfigError("train_counts must be 4 cell counts with a positive sum")
    if mode == "natural":
        return c / c.sum()
    if mode == "group_balanced":
        return np.full(4, 0.25)
    if mode == "sensitive_balanced":
        p_t = np.array([c[0] + c[1], c[2] + c[3]]) / c.sum()
        return np.array([p_t[0] / 2, p_t[0] / 2, p_t[1] / 2, p_t[1] / 2])
    if mode == "custom":
        w = parse_custom(custom)
        return w / w.sum()
    raise ConfigError(f"unknown composition mode {mode!r}")


def composition_quota(mode: str, total: int, train_counts: Sequence[int], custom=None) -> np.ndarray:
    """Integer per-cell targets for ``total`` images."""
    c = np.asarray(train_counts, dtype=int)
    if mode in ("natural", "group_balanced", "custom"):
        return integer_quota(composition_shares(mode, c, custom), total)
    if mode == "sensitive_balanced":
        # step 1: target prevalence of the training set as integers; step 2: split each class between the sensitive groups as evenly as possible
        n_t = integer_quota([c[0] + c[1], c[2] + c[3]], total)
        q = np.zeros(4, dtype=int)
        for t in (0, 1):
            half, odd = divmod(int(n_t[t]), 2)
            q[2 * t], q[2 * t + 1] = half, half
            if odd:  # the extra image goes to s=0 for t=0 and to s=1 for t=1, so the two odd cases cancel
                q[2 * t + (1 if t == 1 else 0)] += 1
        assert q.sum() == total
        return q
    raise ConfigError(f"unknown composition mode {mode!r}")


@dataclass
class CompositionPlan:
    mode: str
    total: int
    train_counts: np.ndarray
    shares: np.ndarray
    quota: np.ndarray
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"mode": self.mode, "total": int(self.total), "train_counts": self.train_counts.tolist(),
                "ideal_shares": self.shares.round(6).tolist(), "quota": self.quota.tolist(), "notes": list(self.notes)}


def make_plan(mode: str, total: int, train_counts: Sequence[int], custom=None) -> CompositionPlan:
    """Quotas + feasibility checks against the training pool (the conditioning vectors come from real training images, so a cell with a
    positive quota needs at least one training image; a quota larger than the pool means sources are re-used with fresh noise)."""
    c = np.asarray(train_counts, dtype=int)
    q = composition_quota(mode, total, c, custom)
    plan = CompositionPlan(mode, int(total), c, composition_shares(mode, c, custom), q)
    names = ["(t0,s0)", "(t0,s1)", "(t1,s0)", "(t1,s1)"]
    for g in range(4):
        if q[g] > 0 and c[g] == 0:
            raise ConfigError(f"composition {mode!r} asks for {q[g]} images of cell {names[g]} but the training data has none. "
                              "The generator is conditioned on real training images, so an empty cell cannot be generated.")
        if q[g] > c[g]:
            plan.notes.append(f"cell {names[g]}: quota {q[g]} exceeds the {c[g]} training images; conditioning sources will be re-used with new noise")
    return plan


def shrink_to_feasible(mode: str, total: int, train_counts, passed: np.ndarray, custom=None) -> np.ndarray:
    """Largest total <= ``total`` whose quota fits inside ``passed`` per cell, keeping the SAME proportions and at least one image of every
    requested cell. Returns that quota (all zeros if no such total exists)."""
    passed = np.asarray(passed, dtype=int)
    n = int(total)
    shares = composition_shares(mode, train_counts, custom)
    pos = shares > 0
    if pos.any():
        n = min(n, int(np.floor(np.min(passed[pos] / shares[pos]))) + len(shares))  # largest-remainder can add < 1 per cell
    while n > 0:
        q = composition_quota(mode, n, train_counts, custom)
        # every group the request asks for must still be present: a "proportion-preserving" set that silently lacks a whole group is not acceptable
        if (q <= passed).all() and (q[pos] > 0).all():
            return q
        n -= 1
    return np.zeros(4, dtype=int)


def composition_row(target, sensitive, name: str = "dataset", target_name: str = "Y", sensitive_name: str = "S") -> dict:
    """Class balance P(Y), group share P(S), conditional shares P(S|Y) and P(Y|S) and the label gap, for any labelled set (generic names)."""
    y, s = np.asarray(target), np.asarray(sensitive)

    def m(a):
        return float(a.mean()) if len(a) else float("nan")
    return {"dataset": name, "n": int(len(y)), f"P({target_name}=1)": m(y), f"P({sensitive_name}=1)": m(s),
            f"P({sensitive_name}=1|{target_name}=1)": m(s[y == 1]), f"P({sensitive_name}=1|{target_name}=0)": m(s[y == 0]),
            f"P({target_name}=1|{sensitive_name}=1)": m(y[s == 1]), f"P({target_name}=1|{sensitive_name}=0)": m(y[s == 0]),
            "label_gap": abs(m(y[s == 1]) - m(y[s == 0])) if (s == 1).any() and (s == 0).any() else float("nan")}


def composition_table(rows: Sequence[dict]) -> pd.DataFrame:
    return pd.DataFrame(list(rows)).set_index("dataset").round(3)
