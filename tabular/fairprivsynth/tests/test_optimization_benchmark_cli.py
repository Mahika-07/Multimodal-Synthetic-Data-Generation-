import json
from pathlib import Path

import pandas as pd
import pytest

from fairprivsynth import ConfigError, SynthConfig
from fairprivsynth.benchmark import compare_modes
from fairprivsynth.cli import main
from fairprivsynth.optimization import (
    Constraints,
    FairnessConstraints,
    PrivacyConstraints,
    SearchSpace,
    UtilityConstraints,
    evaluate_constraints,
    optimize,
)

FAST = dict(
    training={"epochs": 5, "auto_size": False, "batch_size": 64, "patience": 5},
    model={"latent_dim": 6, "hidden_dim": 32},
)


def test_constraint_evaluation_never_skips_missing_metrics():
    c = Constraints(
        privacy=PrivacyConstraints(max_mia_advantage=0.2), fairness=FairnessConstraints(max_equalized_odds_diff=0.1)
    )
    checks, ok, viol = evaluate_constraints(c, {"equalized_odds_diff": 0.05, "mia_advantage": None})
    assert not ok and viol >= 1.0
    assert [x["satisfied"] for x in checks] == [True, False] or [x["satisfied"] for x in checks] == [False, True]
    assert any("unavailable" in x["note"] for x in checks)


def test_optimizer_reports_infeasible_without_relaxing(sample_df, spec):
    cons = Constraints(fairness=FairnessConstraints(max_demographic_parity_diff=1e-6))
    r = optimize(
        sample_df,
        spec,
        cons,
        SynthConfig().with_overrides(**FAST),
        SearchSpace(modes=("none", "fairness"), fairness_strengths=(1.0,), max_trials=4),
    )
    assert r.feasible is False and "NO candidate" in r.message
    assert r.infeasibility["per_constraint"]["max_demographic_parity_diff"]["threshold"] == 1e-6
    assert r.best is not None and r.best.feasible is False  # 'closest' is flagged infeasible
    assert r.holds_on_test is False


def test_optimizer_feasible_case_and_split_separation(sample_df, spec):
    cons = Constraints(
        utility=UtilityConstraints(min_tstr_score=0.3), privacy=PrivacyConstraints(max_mia_advantage=0.9)
    )
    r = optimize(
        sample_df,
        spec,
        cons,
        SynthConfig().with_overrides(**FAST),
        SearchSpace(modes=("none", "privacy"), noise_sigmas=(0.1,), max_trials=4),
    )
    assert r.feasible and r.best.feasible and r.final_report is not None
    # test split used only for the final report: candidate metrics were computed on validation
    assert r.final_report.meta["n_test"] == r.split_sizes["test"]
    assert r.final_report.meta["n_train"] == r.best_synthesizer._train_df.shape[0]
    assert sum(r.split_sizes.values()) == len(sample_df)


def test_optimizer_requires_constraints_and_validation_split(sample_df, spec):
    with pytest.raises(ConfigError):
        optimize(sample_df, spec, Constraints())
    with pytest.raises(ConfigError):
        optimize(sample_df, spec, Constraints(utility=UtilityConstraints(min_tstr_score=0.1)), val_size=0.0)


@pytest.mark.slow
def test_benchmark_all_modes_end_to_end(sample_df, spec):
    r = compare_modes(sample_df, spec, SynthConfig().with_overrides(**FAST), seeds=(0, 1))
    assert list(r.mean.index) == ["none", "fairness", "privacy", "both"] and r.n_seeds == 2
    md = r.to_markdown()
    assert "Trade-offs relative to `none`" in md and "attack results" in md


def test_cli_end_to_end(tmp_path, sample_df, capsys):
    csv = tmp_path / "d.csv"
    sample_df.to_csv(csv, index=False)
    base = ["--data", str(csv), "--label", "approved", "--sensitive", "sex", "--name", "sample"]
    main(["profile", *base, "--out", str(tmp_path / "p.json")])
    assert "diagnostics" in json.loads(Path(tmp_path / "p.json").read_text())
    sets = [
        "--set",
        "training.epochs=5",
        "--set",
        "training.auto_size=false",
        "--set",
        "model.latent_dim=6",
        "--set",
        "model.hidden_dim=32",
    ]
    main(
        [
            "generate",
            *base,
            "--mode",
            "both",
            *sets,
            "--n",
            "50",
            "--out",
            str(tmp_path / "s.csv"),
            "--save-model",
            str(tmp_path / "m"),
        ]
    )
    assert len(pd.read_csv(tmp_path / "s.csv")) == 50
    main(["sample", "--model", str(tmp_path / "m"), "--n", "20", "--out", str(tmp_path / "s2.csv")])
    assert len(pd.read_csv(tmp_path / "s2.csv")) == 20
    sample_df.iloc[:150].to_csv(tmp_path / "t.csv", index=False)
    main(
        [
            "evaluate",
            "--model",
            str(tmp_path / "m"),
            "--test",
            str(tmp_path / "t.csv"),
            "--out",
            str(tmp_path / "r.json"),
        ]
    )
    assert set(json.loads(Path(tmp_path / "r.json").read_text())["privacy"]) == {"empirical"}
    cons = tmp_path / "c.json"
    cons.write_text(json.dumps({"fairness": {"max_demographic_parity_diff": 1e-9}}))
    space = tmp_path / "sp.json"
    space.write_text(json.dumps({"modes": ["none"], "max_trials": 2}))
    with pytest.raises(SystemExit) as e:
        main(
            [
                "optimize",
                *base,
                *sets,
                "--constraints",
                str(cons),
                "--space",
                str(space),
                "--out",
                str(tmp_path / "o.json"),
            ]
        )
    assert e.value.code == 2  # infeasible -> non-zero exit
