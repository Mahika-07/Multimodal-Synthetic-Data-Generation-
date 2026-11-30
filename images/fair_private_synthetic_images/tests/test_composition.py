import numpy as np
import pytest

from fair_private_synthetic_images import ConfigError, composition_quota, integer_quota, make_plan
from fair_private_synthetic_images.composition import composition_row, composition_shares, parse_custom, shrink_to_feasible

COUNTS = np.array([2400, 1100, 800, 500])  # (t0s0, t0s1, t1s0, t1s1): deliberately unbalanced in both target and sensitive attribute
MODES = ["natural", "sensitive_balanced", "group_balanced"]


@pytest.mark.parametrize("total", [0, 1, 4, 7, 99, 1000, 2399, 2400, 2401, 2402, 2403, 10007])
@pytest.mark.parametrize("mode", MODES)
def test_quota_sums_exactly_and_within_one_of_ideal(mode, total):
    q = composition_quota(mode, total, COUNTS)
    assert q.sum() == total and (q >= 0).all()
    assert np.abs(q - total * composition_shares(mode, COUNTS)).max() <= 1.0 + 1e-9


def test_natural_matches_training_proportions():
    q = composition_quota("natural", 4800, COUNTS)
    assert np.abs(q / q.sum() - COUNTS / COUNTS.sum()).max() < 1e-3


def test_group_balanced_equal_cells():
    for n in (1000, 1001, 1002, 1003):
        q = composition_quota("group_balanced", n, COUNTS)
        assert q.max() - q.min() <= 1


def test_sensitive_balanced_preserves_target_prevalence_and_equalises_groups():
    for n in (1000, 1001, 2399, 2401, 5000):
        q = composition_quota("sensitive_balanced", n, COUNTS)
        assert abs(q[0] - q[1]) <= 1 and abs(q[2] - q[3]) <= 1
        n_t = np.array([q[0] + q[1], q[2] + q[3]])
        ideal = n * np.array([COUNTS[:2].sum(), COUNTS[2:].sum()]) / COUNTS.sum()
        assert np.abs(n_t - ideal).max() <= 1.0 + 1e-9


def test_custom_proportions_all_spellings_and_normalisation():
    a = composition_quota("custom", 1000, COUNTS, {(0, 0): 0.1, (0, 1): 0.2, (1, 0): 0.3, (1, 1): 0.4})
    b = composition_quota("custom", 1000, COUNTS, {"0_0": 1, "0_1": 2, "1_0": 3, "1_1": 4})  # un-normalised
    c = composition_quota("custom", 1000, COUNTS, [1, 2, 3, 4])
    assert a.tolist() == b.tolist() == c.tolist() == [100, 200, 300, 400]
    assert composition_quota("custom", 10, COUNTS, {(1, 1): 1}).tolist() == [0, 0, 0, 10]  # unmentioned cells = 0


@pytest.mark.parametrize("bad", [{(2, 0): 1}, {"x": 1}, {(0, 0): -1, (1, 1): 2}, {(0, 0): 0}, [1, 2, 3], {"0_0_1": 1}])
def test_custom_rejects_invalid(bad):
    with pytest.raises(ConfigError):
        parse_custom(bad)


def test_unknown_mode_and_invalid_totals():
    with pytest.raises(ConfigError):
        composition_quota("balanced", 10, COUNTS)
    with pytest.raises(ConfigError):
        integer_quota([1, 1], -1)
    with pytest.raises(ConfigError):
        integer_quota([0, 0], 5)


def test_plan_errors_for_empty_training_cell_and_notes_for_reuse():
    with pytest.raises(ConfigError, match="training data has none"):
        make_plan("group_balanced", 100, [10, 10, 10, 0])
    # natural composition never asks for an empty cell
    assert make_plan("natural", 100, [50, 50, 0, 0]).quota.tolist() == [50, 50, 0, 0]
    plan = make_plan("group_balanced", 400, [1000, 1000, 1000, 20])
    assert any("re-used" in n for n in plan.notes) and plan.quota.tolist() == [100] * 4


def test_shrink_keeps_proportions():
    passed = np.array([90, 100, 100, 40])
    q = shrink_to_feasible("group_balanced", 400, COUNTS, passed)
    assert (q <= passed).all() and q.max() - q.min() <= 1
    n = int(q.sum())
    assert n == 163  # maximal: the quota for n + 1 images no longer fits inside `passed`
    assert not (composition_quota("group_balanced", n + 1, COUNTS) <= passed).all()
    q = shrink_to_feasible("natural", 1000, COUNTS, np.array([500, 500, 500, 10]))
    assert (q <= [500, 500, 500, 10]).all()
    assert np.abs(q / q.sum() - COUNTS / COUNTS.sum()).max() < 0.05
    assert shrink_to_feasible("group_balanced", 100, COUNTS, np.zeros(4, int)).sum() == 0
    # a requested group may not silently vanish: with cell 3 empty no group-balanced set with all 4 groups exists
    assert shrink_to_feasible("group_balanced", 100, COUNTS, np.array([50, 50, 50, 0])).sum() == 0
    # ... but a custom mix that does not ask for that cell can still be shrunk
    q = shrink_to_feasible("custom", 100, COUNTS, np.array([50, 50, 50, 0]), {(0, 0): 1, (0, 1): 1, (1, 0): 1})
    assert q.sum() == 100 and q[3] == 0


def test_composition_row_generic_names():
    y = np.array([1, 1, 0, 0, 1, 0]); s = np.array([1, 0, 1, 0, 1, 1])
    r = composition_row(y, s, "d", "Smile", "Male")
    assert abs(r["P(Smile=1)"] - 0.5) < 1e-12 and abs(r["P(Male=1|Smile=1)"] - 2 / 3) < 1e-12
    assert abs(r["label_gap"] - abs(2 / 4 - 1 / 2)) < 1e-12
