import math

import pytest

from fairprivsynth import ConfigError, EvaluationConfig
from fairprivsynth.evaluation.thresholds import (
    FAIL,
    NOT_EVALUATED,
    PASS,
    check_thresholds,
    check_thresholds_cv,
    overall_status,
)
from fairprivsynth.optimization import Constraints, evaluate_constraints


def test_three_states_and_margins():
    m = {"mean_ks": 0.2, "tstr_score": 0.55, "mia_advantage": None, "demographic_parity_diff": float("nan")}
    rows = {
        r["constraint"]: r
        for r in check_thresholds(
            m,
            {"max_mean_ks": 0.25, "min_tstr_score": 0.6, "max_mia_advantage": 0.1, "max_demographic_parity_diff": 0.1},
        )
    }
    assert rows["max_mean_ks"]["status"] == PASS and rows["max_mean_ks"]["margin"] == pytest.approx(0.05)
    assert rows["min_tstr_score"]["status"] == FAIL and rows["min_tstr_score"]["margin"] == pytest.approx(-0.05)
    assert rows["max_mia_advantage"]["status"] == NOT_EVALUATED  # missing never passes
    assert rows["max_demographic_parity_diff"]["status"] == NOT_EVALUATED  # NaN never passes
    assert overall_status(list(rows.values())) == FAIL


def test_boundary_is_pass_and_all_pass_overall():
    rows = check_thresholds({"mean_ks": 0.25}, {"max_mean_ks": 0.25})
    assert rows[0]["status"] == PASS and overall_status(rows) == PASS
    assert overall_status([]) == NOT_EVALUATED
    assert overall_status(check_thresholds({}, {"max_mean_ks": 0.1})) == NOT_EVALUATED


def test_not_applicable_for_target_type():
    rows = check_thresholds({"tstr_score": 0.9}, {"min_tstr_score": 0.5, "max_tstr_rmse": 1.0}, "classification")
    st = {r["constraint"]: r for r in rows}
    assert st["min_tstr_score"]["status"] == PASS
    assert st["max_tstr_rmse"]["status"] == NOT_EVALUATED and "not applicable" in st["max_tstr_rmse"]["reason"]


@pytest.mark.parametrize("bad", [{"max_mean_kss": 0.2}, {"max_mean_ks": "0.2"}, {"max_mean_ks": math.inf}, [1]])
def test_invalid_thresholds_rejected(bad):
    with pytest.raises(ConfigError):
        check_thresholds({}, bad)


def test_evaluation_config_validates_thresholds():
    with pytest.raises(ConfigError, match="did you mean"):
        EvaluationConfig(thresholds={"max_mean_k": 0.2}).validate()


def test_cv_thresholds_use_mean_and_valid_fraction():
    agg = {
        "mean_ks": {"mean": 0.2, "values": [0.1, 0.3, 0.2]},
        "demographic_parity_diff": {"mean": 0.05, "values": [0.05, None, None]},
    }
    rows = {
        r["constraint"]: r
        for r in check_thresholds_cv(agg, {"max_mean_ks": 0.25, "max_demographic_parity_diff": 0.1}, 3)
    }
    assert rows["max_mean_ks"]["status"] == PASS and rows["max_mean_ks"]["folds_satisfying"] == 2
    assert rows["max_demographic_parity_diff"]["status"] == NOT_EVALUATED
    rows2 = check_thresholds_cv(agg, {"max_demographic_parity_diff": 0.1}, 3, min_valid_fraction=0.3)
    assert rows2[0]["status"] == PASS and rows2[0]["n_valid_folds"] == 1


def test_optimizer_constraints_from_flat_dict_never_pass_missing():
    c = Constraints.from_thresholds(
        {"max_mean_ks": 0.25, "min_tstr_score": 0.6, "max_mia_advantage": 0.1, "max_cramers_v_difference": 0.2}
    )
    assert (
        c.fidelity.max_mean_ks == 0.25
        and c.utility.min_tstr_score == 0.6
        and c.extra == {"max_cramers_v_difference": 0.2}
    )
    rows, feasible, viol = evaluate_constraints(
        c, {"mean_ks": 0.1, "tstr_score": 0.7, "mia_advantage": None, "cramers_v_difference": 0.1}
    )
    assert not feasible and viol >= 1 and any(r["status"] == NOT_EVALUATED for r in rows)
