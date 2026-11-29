"""Constraint-driven multi-objective search over mechanisms and their strengths.

Honest-by-construction rules implemented here:
  * Data are split once into train / validation / test (``splits.split_data``, disjointness asserted).
    Generators are fit on train only; every candidate is scored on VALIDATION; the TEST split is touched
    exactly once, to report the selected candidate.
  * Constraints are never relaxed. If no candidate satisfies all of them the result says so
    (``feasible=False``) and lists, per constraint, the best value any candidate reached. The
    'closest' candidate is returned for information only and is flagged as infeasible.
"""

from __future__ import annotations

import copy
import itertools
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .config import ConfigError, SynthConfig
from .evaluation.report import EvaluationReport
from .evaluation.thresholds import FAIL, NOT_EVALUATED, PASS, check_thresholds, validate_thresholds
from .spec import DatasetSpec
from .splits import DataSplit, split_data
from .synthesizer import TabularSynthesizer
from .utils import dumps, get_logger, to_jsonable

log = get_logger("optimization")


# ------------------------------------------------------------------------------ constraints
@dataclass
class FairnessConstraints:
    """Upper bounds on model-level fairness gaps (``None`` = unconstrained)."""

    max_demographic_parity_diff: float | None = None
    max_equal_opportunity_diff: float | None = None
    max_equalized_odds_diff: float | None = None
    max_group_mean_gap: float | None = None  # regression targets


@dataclass
class PrivacyConstraints:
    """Bounds on privacy attack results."""

    max_mia_advantage: float | None = None  # empirical (DCR attack), advantage = max(0, 2*AUC-1)
    max_aia_member_gap: float | None = None  # empirical attribute-inference member gap
    min_dcr_ratio: float | None = None  # empirical nearest-neighbour diagnostic (synth/holdout distance)


@dataclass
class UtilityConstraints:
    """Bounds on downstream utility (``metric`` selects accuracy, macro-F1 or ROC-AUC for ``min_tstr_score``)."""

    metric: str = "accuracy"  # accuracy | f1_macro | roc_auc (classification)
    min_tstr_score: float | None = None
    max_tstr_rmse: float | None = None  # regression
    max_drop_vs_real: float | None = None  # TRTR - TSTR (classification)


@dataclass
class FidelityConstraints:
    """Upper bounds on fidelity distances."""

    max_mean_ks: float | None = None
    max_correlation_difference: float | None = None
    max_mean_tvd: float | None = None


@dataclass
class Constraints:
    """All constraints of an optimisation run (structured, plus ``extra`` flat threshold names)."""

    fairness: FairnessConstraints = field(default_factory=FairnessConstraints)
    privacy: PrivacyConstraints = field(default_factory=PrivacyConstraints)
    utility: UtilityConstraints = field(default_factory=UtilityConstraints)
    fidelity: FidelityConstraints = field(default_factory=FidelityConstraints)
    extra: dict = field(default_factory=dict)  # further flat thresholds (THRESHOLD_METRICS names)

    @classmethod
    def from_dict(cls, d: dict) -> Constraints:
        """Build from a nested dict (``{"fairness": {...}, ...}``) or a flat threshold dict."""
        if d and all(isinstance(v, (int, float)) for v in d.values()):  # flat {"max_mean_ks": 0.25, ...}
            return cls.from_thresholds(d)
        return cls(
            FairnessConstraints(**d.get("fairness", {})),
            PrivacyConstraints(**d.get("privacy", {})),
            UtilityConstraints(**d.get("utility", {})),
            FidelityConstraints(**d.get("fidelity", {})),
        )

    def as_thresholds(self) -> dict:
        """Flat threshold dict (names as in ``evaluation.thresholds.THRESHOLD_METRICS``)."""
        f, p, u, d = self.fairness, self.privacy, self.utility, self.fidelity
        ukey = {"accuracy": "min_tstr_accuracy", "f1_macro": "min_tstr_f1_macro", "roc_auc": "min_tstr_roc_auc"}[
            u.metric
        ]
        pairs = [
            ("max_demographic_parity_diff", f.max_demographic_parity_diff),
            ("max_equal_opportunity_diff", f.max_equal_opportunity_diff),
            ("max_equalized_odds_diff", f.max_equalized_odds_diff),
            ("max_group_mean_gap", f.max_group_mean_gap),
            ("max_mia_advantage", p.max_mia_advantage),
            ("max_aia_member_gap", p.max_aia_member_gap),
            ("min_dcr_ratio", p.min_dcr_ratio),
            (ukey, u.min_tstr_score),
            ("max_tstr_rmse", u.max_tstr_rmse),
            ("max_tstr_drop", u.max_drop_vs_real),
            ("max_mean_ks", d.max_mean_ks),
            ("max_correlation_difference", d.max_correlation_difference),
            ("max_mean_tvd", d.max_mean_tvd),
        ]
        out = {k: v for k, v in pairs if v is not None}
        out.update(self.extra)
        return out

    @classmethod
    def from_thresholds(cls, thresholds: dict) -> Constraints:
        """Build from a flat dict such as ``{"max_mean_ks": 0.25, "min_tstr_score": 0.6}``. Names without a
        structured field are kept in ``extra`` and are still enforced."""
        validate_thresholds(thresholds)
        c = cls()
        field_map = {
            "max_demographic_parity_diff": (c.fairness, "max_demographic_parity_diff"),
            "max_equal_opportunity_diff": (c.fairness, "max_equal_opportunity_diff"),
            "max_equalized_odds_diff": (c.fairness, "max_equalized_odds_diff"),
            "max_group_mean_gap": (c.fairness, "max_group_mean_gap"),
            "max_mia_advantage": (c.privacy, "max_mia_advantage"),
            "max_aia_member_gap": (c.privacy, "max_aia_member_gap"),
            "min_dcr_ratio": (c.privacy, "min_dcr_ratio"),
            "max_tstr_rmse": (c.utility, "max_tstr_rmse"),
            "max_tstr_drop": (c.utility, "max_drop_vs_real"),
            "max_mean_ks": (c.fidelity, "max_mean_ks"),
            "max_correlation_difference": (c.fidelity, "max_correlation_difference"),
            "max_mean_tvd": (c.fidelity, "max_mean_tvd"),
        }
        util_names = {
            "min_tstr_score": "accuracy",
            "min_tstr_accuracy": "accuracy",
            "min_tstr_f1_macro": "f1_macro",
            "min_tstr_roc_auc": "roc_auc",
        }
        used_util = [k for k in thresholds if k in util_names]
        for name, thr in thresholds.items():
            if name in field_map:
                obj, attr = field_map[name]
                setattr(obj, attr, float(thr))
            elif name in util_names and name == used_util[0]:
                c.utility.metric, c.utility.min_tstr_score = util_names[name], float(thr)
            else:
                c.extra[name] = float(thr)
        return c

    def checks(self) -> list:
        """[(name, headline_key, 'max'|'min', threshold)]"""
        f, p, u, d = self.fairness, self.privacy, self.utility, self.fidelity
        ukey = {"accuracy": "tstr_score", "f1_macro": "tstr_f1_macro", "roc_auc": "tstr_roc_auc"}[u.metric]
        rows = [
            ("max_demographic_parity_diff", "demographic_parity_diff", "max", f.max_demographic_parity_diff),
            ("max_equal_opportunity_diff", "equal_opportunity_diff", "max", f.max_equal_opportunity_diff),
            ("max_equalized_odds_diff", "equalized_odds_diff", "max", f.max_equalized_odds_diff),
            ("max_group_mean_gap", "group_mean_gap", "max", f.max_group_mean_gap),
            ("max_mia_advantage", "mia_advantage", "max", p.max_mia_advantage),
            ("max_aia_member_gap", "aia_member_gap", "max", p.max_aia_member_gap),
            ("min_dcr_ratio", "dcr_ratio_vs_holdout", "min", p.min_dcr_ratio),
            (f"min_tstr_{u.metric}", ukey, "min", u.min_tstr_score),
            ("max_tstr_rmse", "tstr_score", "max", u.max_tstr_rmse),
            ("max_drop_vs_real", "_drop", "max", u.max_drop_vs_real),
            ("max_mean_ks", "mean_ks", "max", d.max_mean_ks),
            ("max_correlation_difference", "correlation_difference", "max", d.max_correlation_difference),
            ("max_mean_tvd", "mean_tvd", "max", d.max_mean_tvd),
        ]
        return [r for r in rows if r[3] is not None]


def evaluate_constraints(constraints, metrics: dict, target_type: str | None = None) -> tuple:
    """Returns ``(checks, feasible, violation)`` using the three-state threshold checker.

    A candidate is feasible only if EVERY constraint is ``PASS``; ``NOT_EVALUATED`` (metric unavailable) counts as
    not satisfied and adds 1 to the violation score (never silently skipped)."""
    thresholds = constraints.as_thresholds() if isinstance(constraints, Constraints) else dict(constraints)
    rows = check_thresholds(metrics, thresholds, target_type)
    viol = 0.0
    for r in rows:
        r["satisfied"] = r["status"] == PASS
        r["note"] = r.get("reason") or ""
        if r["status"] == NOT_EVALUATED:
            r["note"] = (r.get("reason") or "metric unavailable") + " (treated as violated)"
            viol += 1.0
        elif r["status"] == FAIL:
            viol += abs(r["margin"]) / max(abs(r["threshold"]), 1e-3)
    return rows, all(r["satisfied"] for r in rows), float(viol)


# ------------------------------------------------------------------------------ search space
@dataclass
class SearchSpace:
    """Candidate grid for :func:`optimize`.

    Attributes:
        modes: Modes to try.
        fairness_strengths: ``fairness.strength`` values for modes with fairness.
        noise_sigmas: Adaptive latent-noise levels for modes with privacy.
        model_sizes: ``(latent_dim, hidden_dim)`` pairs; ``(None, None)`` = size-tier default.
        max_trials: Random subsample of candidates beyond this number (the ``none`` baseline is always kept).
        seed: Seed of that subsample.
    """

    modes: tuple = ("none", "fairness", "privacy", "both")
    fairness_strengths: tuple = (0.5, 1.0, 2.0, 4.0)
    noise_sigmas: tuple = (0.05, 0.1, 0.2, 0.4, 0.8)  # adaptive latent noise
    model_sizes: tuple = ((None, None),)  # (latent_dim, hidden_dim); None = size-tier default
    max_trials: int = 60
    seed: int = 0


@dataclass
class CandidateResult:
    """One evaluated (or pruned / failed) candidate of :func:`optimize`."""

    id: int
    description: str
    mode: str
    params: dict
    status: str  # evaluated | failed
    metrics: dict = field(default_factory=dict)
    checks: list = field(default_factory=list)
    feasible: bool = False
    violation: float = float("inf")
    seconds: float = 0.0
    note: str = ""


def _fairness_gap(m: dict):
    v = [m.get(k) for k in ("demographic_parity_diff", "equal_opportunity_diff", "equalized_odds_diff")]
    v = [x for x in v if x is not None]
    if v:
        return max(v)
    return m.get("group_mean_gap")


def pareto_front(cands: list, minimize_fns: list) -> list:
    """Ids of candidates not dominated on all ``minimize_fns`` (candidates with a missing value are skipped)."""
    pts = [[fn(c.metrics) for fn in minimize_fns] for c in cands]
    keep = [i for i in range(len(cands)) if all(p is not None for p in pts[i])]
    front = []
    for i in keep:
        dominated = any(
            all(pts[j][k] <= pts[i][k] for k in range(len(pts[i])))
            and any(pts[j][k] < pts[i][k] for k in range(len(pts[i])))
            for j in keep
            if j != i
        )
        if not dominated:
            front.append(cands[i].id)
    return front


@dataclass
class OptimizationResult:
    """Result of :func:`optimize`.

    Attributes:
        feasible: Whether any candidate satisfied every constraint on the validation split.
        constraints: The constraints as a dict.
        candidates: Every :class:`CandidateResult`.
        best: Selected candidate (the closest infeasible one, flagged, when nothing is feasible).
        pareto_ids: Candidates on the utility / fidelity / fairness / privacy Pareto front.
        infeasibility: Best value reached per constraint when nothing was feasible.
        final_report: Test-split evaluation of the selected candidate (the only use of the test split).
        final_checks: Constraint checks on the test split.
        holds_on_test: Whether the constraints also hold on the test split.
        split_sizes: Train / validation / test sizes.
        selection: Selection rule.
        message: Human-readable summary.
        best_synthesizer: The fitted synthesizer of the selected candidate.
    """

    feasible: bool
    constraints: dict
    candidates: list
    best: CandidateResult | None
    pareto_ids: list
    infeasibility: dict
    final_report: EvaluationReport | None
    final_checks: list
    holds_on_test: bool | None
    split_sizes: dict
    selection: str
    message: str
    best_synthesizer: TabularSynthesizer | None = None

    def to_dict(self) -> dict:
        """Strict-JSON-ready dict."""
        return to_jsonable(
            {
                "feasible": self.feasible,
                "message": self.message,
                "selection": self.selection,
                "split_sizes": self.split_sizes,
                "constraints": self.constraints,
                "selection_protocol": "candidates scored on VALIDATION; constraints evaluated with the "
                "three-state checker (NOT_EVALUATED never passes); the TEST split is "
                "used exactly once, for the selected candidate",
                "best": self.best.__dict__ if self.best else None,
                "pareto_ids": self.pareto_ids,
                "infeasibility": self.infeasibility,
                "holds_on_test": self.holds_on_test,
                "final_checks": self.final_checks,
                "final_report": self.final_report.to_dict() if self.final_report else None,
                "candidates": [c.__dict__ for c in self.candidates],
            }
        )

    def to_json(self) -> str:
        """JSON string of :meth:`to_dict`."""
        return dumps(self.to_dict())

    def to_markdown(self) -> str:
        """Human-readable Markdown summary."""
        L = [
            "# Optimization result",
            "",
            f"**{self.message}**",
            "",
            f"splits: {self.split_sizes}; candidates are scored on VALIDATION, the selected one is re-scored once on TEST.",
            "",
        ]
        cols = [
            "tstr_score",
            "mean_ks",
            "demographic_parity_diff",
            "equal_opportunity_diff",
            "mia_advantage",
        ]
        L += [
            "| id | status | feasible | pareto | description | " + " | ".join(cols) + " |",
            "|" + "---|" * (5 + len(cols)),
        ]
        f = lambda v: "" if v is None else f"{v:.3g}"
        for c in self.candidates:
            L.append(
                f"| {c.id} | {c.status} | {c.feasible} | {'*' if c.id in self.pareto_ids else ''} | {c.description} | "
                + " | ".join(f(c.metrics.get(k)) for k in cols)
                + " |"
            )
        if not self.feasible:
            L += ["", "## Infeasible: best value reached per constraint (constraints were NOT relaxed)", ""]
            for k, v in self.infeasibility.get("per_constraint", {}).items():
                L.append(
                    f"- {k}: threshold {v['threshold']}, best achieved {v['best_value']} (candidate {v['candidate_id']})"
                )
        if self.final_report is not None:
            L += ["", f"## Selected candidate on TEST split (holds_on_test={self.holds_on_test})", ""]
            L += [f"- {c['constraint']}: {c['value']} vs {c['threshold']} -> {c['status']}" for c in self.final_checks]
        return "\n".join(L)


# ------------------------------------------------------------------------------ optimizer
def _enumerate(space: SearchSpace, constraints: Constraints, n_fit: int, cfg: SynthConfig) -> list:
    out = []
    sizes = list(space.model_sizes)
    strengths = list(space.fairness_strengths)
    for mode in space.modes:
        fair = [None] if mode in ("none", "privacy") else strengths
        priv = [None] if mode in ("none", "fairness") else list(space.noise_sigmas)
        for sz, fs, ps in itertools.product(sizes, fair, priv):
            out.append({"kind": "empirical", "mode": mode, "size": sz, "fairness": fs, "sigma": ps})
    return out


def _describe(c: dict) -> str:
    size = "" if c["size"] == (None, None) else f" size={c['size']}"
    parts = [c["mode"]]
    if c["fairness"] is not None:
        parts.append(f"fair_strength={c['fairness']}")
    if c["sigma"] is not None:
        parts.append(f"latent_noise={c['sigma']}")
    return " ".join(parts) + size


def _score(m: dict, selection: str, weights: dict | None) -> float:
    """Higher is better."""
    util = (
        m.get("tstr_score")
        if m.get("utility_metric") != "rmse"
        else (None if m.get("tstr_rmse") is None else -m["tstr_rmse"])
    )
    util = -1e9 if util is None else util
    gap = _fairness_gap(m)
    gap = 0.0 if gap is None else gap
    risk = m.get("mia_advantage") or 0.0
    ks = m.get("mean_ks") or 0.0
    if selection == "max_utility":
        return util
    if selection == "min_fairness_gap":
        return -gap + 1e-3 * util
    if selection == "min_privacy_risk":
        return -risk + 1e-3 * util
    w = {"utility": 1.0, "fairness": 1.0, "privacy": 1.0, "fidelity": 1.0, **(weights or {})}
    return w["utility"] * util - w["fairness"] * gap - w["privacy"] * risk - w["fidelity"] * ks


def optimize(
    df: pd.DataFrame,
    spec: DatasetSpec,
    constraints,
    base_config: SynthConfig | None = None,
    space: SearchSpace | None = None,
    split: DataSplit | None = None,
    val_size: float = 0.2,
    test_size: float = 0.2,
    selection: str = "max_utility",
    weights: dict | None = None,
    seed: int = 42,
) -> OptimizationResult:
    """Search mechanisms and strengths for a configuration that satisfies every constraint.

    The data are split once into train / validation / test (disjointness asserted). Every candidate is fit on train
    and scored on validation; the test split is used exactly once, for the selected candidate. Constraints are never
    relaxed: if nothing qualifies, ``feasible`` is False and the best value reached per constraint is reported.

    Args:
        df: Full table.
        spec: Dataset spec.
        constraints: :class:`Constraints` or a flat threshold dict (e.g. ``{"max_mean_ks": 0.25}``).
        base_config: Configuration the candidates are derived from.
        space: Candidate grid (default :class:`SearchSpace`).
        split: A precomputed :class:`~fairprivsynth.DataSplit` with a validation part.
        val_size: Validation share when ``split`` is not given.
        test_size: Test share when ``split`` is not given.
        selection: ``max_utility``, ``min_fairness_gap``, ``min_privacy_risk`` or ``weighted``.
        weights: Weights of the ``weighted`` score (``utility``, ``fairness``, ``privacy``, ``fidelity``).
        seed: Seed for the split, the models and the evaluation.

    Returns:
        An :class:`OptimizationResult`.

    Raises:
        ConfigError: For an unknown selection rule, no constraints, unknown threshold names or no validation split.
    """
    if selection not in ("max_utility", "min_fairness_gap", "min_privacy_risk", "weighted"):
        raise ConfigError("selection must be max_utility|min_fairness_gap|min_privacy_risk|weighted")
    if isinstance(constraints, dict):
        constraints = Constraints.from_thresholds(constraints)
    if not constraints.as_thresholds():
        raise ConfigError("no constraints given")
    from .evaluation.thresholds import validate_thresholds as _vt

    _vt(constraints.as_thresholds())
    space = space or SearchSpace()
    cfg0 = (base_config or SynthConfig()).with_overrides(seed=seed, evaluation={"n_bootstrap": 50})
    split = split or split_data(df, spec, val_size, test_size, seed)
    log.info("optimisation: split sizes %s; candidates scored on validation, test used once", split.sizes())
    split.assert_disjoint()
    if split.val is None or len(split.val) == 0:
        raise ConfigError("optimization needs a validation split (val_size > 0)")
    n_fit = len(split.train)
    # identical sampler / label strategy for all candidates so differences come from the mechanisms
    if cfg0.generation.sampler == "auto":
        cfg0 = cfg0.with_overrides(
            generation={"sampler": "interpolation" if n_fit < 3000 else "jitter", "label_strategy": "hybrid"}
        )

    cands_spec = _enumerate(space, constraints, n_fit, cfg0)
    rng = np.random.default_rng(space.seed)
    if len(cands_spec) > space.max_trials:
        keep = set(rng.choice(len(cands_spec), space.max_trials, replace=False).tolist())
        keep |= {i for i, c in enumerate(cands_spec) if c["mode"] == "none"}  # always keep the baseline
        cands_spec = [c for i, c in enumerate(cands_spec) if i in keep]

    log.info("optimisation: %d candidate configurations to evaluate (selection rule '%s')", len(cands_spec), selection)
    results: list = []
    syn_cache: dict = {}
    best_syn: dict = {"score": -np.inf, "viol": np.inf, "syn": None, "id": None}

    def cfg_for(c):
        o: dict = {}
        if c["size"] != (None, None):
            o["model"] = {k: v for k, v in zip(("latent_dim", "hidden_dim"), c["size"]) if v is not None}
            o["training"] = {"auto_size": False}
        cfg = cfg0.with_overrides(**o) if o else cfg0
        if c["mode"] in ("fairness", "both"):
            return cfg.with_overrides(fairness={"enabled": True, "strength": c["fairness"]})
        return cfg.with_overrides(fairness={"enabled": False}, privacy={"enabled": False})

    for i, c in enumerate(cands_spec):
        res = CandidateResult(i, _describe(c), c["mode"], dict(c), "evaluated")
        t0 = time.time()
        try:
            cfg = cfg_for(c)
            key = (c["size"], c["fairness"], c["mode"] in ("fairness", "both"))
            if key not in syn_cache:
                syn_cache.clear()  # keep memory bounded: sigma sweeps are adjacent
                syn_cache[key] = TabularSynthesizer(spec, cfg.with_overrides(privacy={"enabled": False})).fit(
                    split.train
                )
            base = syn_cache[key]
            syn = base if c["sigma"] is None else base.with_privacy_noise(c["sigma"])
            rep = syn.evaluate(holdout=split.val, seed=seed)
            res.metrics = rep.headline()
            res.checks, res.feasible, res.violation = evaluate_constraints(
                constraints, res.metrics, rep.meta.get("target_type")
            )
        except Exception as e:  # a failing candidate must not abort the search
            res.status, res.note = "failed", f"{type(e).__name__}: {e}"
            log.warning("candidate %d/%d (%s) failed: %s; it is skipped and the search continues", i + 1,
                        len(cands_spec), res.description, res.note)  # fmt: skip
            results.append(res)
            continue
        res.seconds = time.time() - t0
        results.append(res)
        log.info("candidate %d/%d %s: %s on validation (violation %.3g, %.0f s)", i + 1, len(cands_spec),
                 res.description, "feasible" if res.feasible else "infeasible", res.violation, res.seconds)  # fmt: skip
        sc = _score(res.metrics, selection, weights)
        better = (res.feasible and (not best_syn["syn"] or best_syn["viol"] > 0 or sc > best_syn["score"])) or (
            not res.feasible
            and (best_syn["syn"] is None or (best_syn["viol"] > 0 and res.violation < best_syn["viol"]))
        )
        if better:
            best_syn.update(score=sc, viol=0.0 if res.feasible else res.violation, syn=syn, id=res.id)

    evaluated = [r for r in results if r.status == "evaluated"]
    feas = [r for r in evaluated if r.feasible]
    util_fn = lambda m: (
        (None if m.get("tstr_score") is None else -m["tstr_score"])
        if m.get("utility_metric") != "rmse"
        else m.get("tstr_rmse")
    )
    pareto = pareto_front(
        evaluated, [util_fn, lambda m: m.get("mean_ks"), _fairness_gap, lambda m: m.get("mia_advantage")]
    )
    best = next((r for r in results if r.id == best_syn["id"]), None)

    infeas: dict = {}
    if not feas:
        per = {}
        from .evaluation.thresholds import THRESHOLD_METRICS

        for name, thr in constraints.as_thresholds().items():
            key, op, _ = THRESHOLD_METRICS[name]
            vals = [(r.metrics.get(key), r.id) for r in evaluated]
            vals = [(v, i) for v, i in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
            if vals:
                v, i = min(vals) if op == "max" else max(vals)
                per[name] = {"threshold": thr, "best_value": v, "candidate_id": i}
            else:
                per[name] = {
                    "threshold": thr,
                    "best_value": None,
                    "candidate_id": None,
                    "note": "no candidate could produce this metric",
                }
        infeas = {
            "per_constraint": per,
            "closest_candidate_id": best.id if best else None,
            "n_failed": sum(r.status == "failed" for r in results),
        }

    final_report = final_checks = holds = None
    final_checks = []
    if best_syn["syn"] is not None:
        ec = copy.deepcopy(cfg0.evaluation)
        ec.thresholds = constraints.as_thresholds()
        final_report = best_syn["syn"].evaluate(
            holdout=split.test, seed=seed, config=ec
        )  # the ONLY use of the test split
        final_checks, _, _ = evaluate_constraints(
            constraints, final_report.headline(), final_report.meta.get("target_type")
        )
        holds = all(c["satisfied"] for c in final_checks) and bool(feas)

    if feas:
        msg = (
            f"{len(feas)}/{len(evaluated)} evaluated candidates satisfy all constraints on validation; selected "
            f"#{best.id} ({best.description}) by '{selection}'. Constraints hold on the held-out test split: {holds}."
        )
    else:
        msg = (
            f"NO candidate satisfies all constraints ({len(evaluated)} evaluated, "
            f"{infeas.get('n_failed', 0)} failed). Constraints were not relaxed; the 'closest' "
            "candidate is reported for information only and is INFEASIBLE."
        )
    log.info("optimisation finished: %s", msg)
    return OptimizationResult(
        bool(feas),
        to_jsonable(asdict(constraints)),
        results,
        best,
        pareto,
        infeas,
        final_report,
        final_checks,
        holds,
        split.sizes(),
        selection,
        msg,
        best_syn["syn"],
    )
