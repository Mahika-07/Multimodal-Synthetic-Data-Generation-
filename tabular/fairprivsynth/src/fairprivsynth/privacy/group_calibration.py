"""Group-calibrated adaptive latent noise.

The original mechanism adds Gaussian noise to every training latent with scale sigma * min(d_i, P95(d)), where d_i
is the latent's local density. On German and Heart, properly trained models expose the minority group's records
more to membership inference. This module scales the noise per sensitive group,
``z~_i = z_i + eps_i * scale_i * m_{g(i)}``, and can choose the factors ``m_g`` automatically so that every group's
estimated exposure is no higher than that of the least exposed group, adding noise only where it is needed.

Calibration uses TRAINING data only (``nn_ratio``) or training rows plus the internal early-stopping validation rows
(``val_auc``); the evaluation hold-out is never touched. Common random numbers (the same eps, anchors and sampling
seed for every candidate) make the search deterministic and approximately monotone.

Exposure measures (higher = more exposed), computed in the same encoded record space as the evaluation attack:
  * ``nn_ratio``: median over the group's training records of log(d_real / d_synth), where d_synth is the distance
    to the nearest synthetic record and d_real the distance to the nearest OTHER training record.
  * ``val_auc``: AUC of the distance-to-closest-synthetic-record attack within the group, members = training rows,
    non-members = internal validation rows.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from ..evaluation.privacy import record_matrix


def nn_ratio_exposure(prep, synth_df, members_df, groups_members: np.ndarray) -> dict:
    """Per-group median of log(distance to nearest other training record / distance to nearest synthetic record)."""
    Rm, Rs = record_matrix(prep, members_df), record_matrix(prep, synth_df)
    d_syn = NearestNeighbors(n_neighbors=1).fit(Rs).kneighbors(Rm)[0][:, 0]
    d_real = NearestNeighbors(n_neighbors=2).fit(Rm).kneighbors(Rm)[0][:, 1]
    pos = d_real[d_real > 0]
    eps = 1e-3 * (np.median(pos) if len(pos) else 1.0)
    lr = np.log(np.maximum(d_real, eps) / np.maximum(d_syn, eps))
    return {g: float(np.median(lr[groups_members == g])) for g in np.unique(groups_members)}


def val_auc_exposure(
    prep, synth_df, members_df, nonmembers_df, groups_members, groups_non, min_count: int = 10
) -> dict:
    """Per-group AUC of the distance-to-closest-synthetic-record attack (members = training, non-members = validation)."""
    nn = NearestNeighbors(n_neighbors=1).fit(record_matrix(prep, synth_df))
    s_m = -nn.kneighbors(record_matrix(prep, members_df))[0][:, 0]
    s_n = -nn.kneighbors(record_matrix(prep, nonmembers_df))[0][:, 0]
    out = {}
    for g in np.unique(groups_members):
        a, b = s_m[groups_members == g], s_n[groups_non == g]
        out[g] = (
            float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]))
            if (len(a) >= min_count and len(b) >= min_count)
            else None
        )
    return out


def calibrate_group_multipliers(
    groups: np.ndarray, exposure_fn: Callable[[np.ndarray], dict], grid, group_names: list | None = None
) -> dict:
    """Search per-group multipliers. ``exposure_fn(row_multipliers) -> {group: exposure}``.

    Reference = the least exposed group at m = 1 (kept at 1). Every other group g gets the smallest grid value with
    exposure_g <= exposure_ref, both measured in the SAME trial (noise on one group also moves the others' exposure
    because the synthetic set changes). Searched with the other groups at 1; >2 groups are calibrated independently
    and then checked jointly. If no grid value reaches the target, the largest is used and ``reached[g] = False``."""
    uniq = list(np.unique(groups))
    ones = {g: 1.0 for g in uniq}
    name = (lambda g: group_names[int(g)]) if group_names is not None else (lambda g: g)
    rows = lambda m: np.array([m[g] for g in groups], dtype=float)
    base = exposure_fn(rows(ones))
    valid = {g: v for g, v in base.items() if v is not None}
    trace = [{"multipliers": dict(ones), "exposure": base}]
    if len(valid) < 2:
        named = {str(name(g)): v for g, v in base.items()}
        return {
            "multipliers": {str(name(g)): 1.0 for g in uniq},
            "reference_group": None,
            "exposure_before": named,
            "exposure_after": named,
            "reached": {},
            "trace": [],
            "note": "fewer than 2 groups with a defined exposure: no calibration",
        }
    ref = min(valid, key=valid.get)
    target = valid[ref]
    chosen, reached = dict(ones), {}
    for g in uniq:
        if g == ref or g not in valid:
            continue
        if valid[g] <= target:
            reached[g] = True
            continue
        reached[g] = False
        for m in [v for v in grid if v > 1.0]:
            trial = {**ones, g: float(m)}
            e = exposure_fn(rows(trial))
            trace.append({"multipliers": trial, "exposure": e})
            chosen[g] = float(m)
            if e.get(g) is not None and e.get(ref) is not None and e[g] <= e[ref]:
                reached[g] = True
                break
    after = exposure_fn(rows(chosen)) if chosen != ones else base
    trace.append({"multipliers": dict(chosen), "exposure": after, "final": True})
    return {
        "multipliers": {str(name(g)): v for g, v in chosen.items()},
        "reference_group": str(name(ref)),
        "target_exposure": target,
        "exposure_before": {str(name(g)): v for g, v in base.items()},
        "exposure_after": {str(name(g)): v for g, v in after.items()},
        "reached": {str(name(g)): v for g, v in reached.items()},
        "trace": [
            {
                "multipliers": {str(name(g)): v for g, v in t["multipliers"].items()},
                "exposure": {str(name(g)): v for g, v in t["exposure"].items()},
            }
            for t in trace
        ],
    }
