"""End-to-end: CSV in -> synthetic CSV + reports out, through the API and the CLI (small, fast settings)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from fairprivsynth import DatasetSpec, EvaluationConfig, SynthConfig, TabularSynthesizer
from fairprivsynth.datasets import MIXED_SPEC_KW, make_mixed_dataset

FAST = dict(
    training={"epochs": 4, "auto_size": False, "batch_size": 64, "patience": 4},
    model={"latent_dim": 6, "hidden_dim": 32},
    evaluation={"n_bootstrap": 20},
)


def test_csv_roundtrip_api(tmp_path):
    src = tmp_path / "in.csv"
    make_mixed_dataset(300, seed=9).to_csv(src, index=False)
    before = src.read_bytes()
    df = pd.read_csv(src)
    syn = TabularSynthesizer(
        DatasetSpec(**MIXED_SPEC_KW), SynthConfig(mode="both", random_state=1).with_overrides(**FAST)
    )
    syn.fit(df, holdout_size=0.2)
    out = syn.sample(n=150)
    out.to_csv(tmp_path / "synthetic.csv", index=False)
    back = pd.read_csv(tmp_path / "synthetic.csv")
    assert list(back.columns) == list(df.columns) and len(back) == 150
    rep = syn.evaluate(
        original=df, synthetic=back, config=EvaluationConfig(n_bootstrap=20, thresholds={"max_mean_ks": 1.0})
    )
    p = rep.save(str(tmp_path / "report"))
    assert os.path.exists(p["markdown"]) and json.loads(Path(p["json"]).read_text())["acceptance_overall"] == "PASS"
    assert src.read_bytes() == before  # input file untouched


def test_cli_generate_and_cv(tmp_path):
    src = tmp_path / "in.csv"
    make_mixed_dataset(200, seed=3).to_csv(src, index=False)
    common = [
        "--data",
        str(src),
        "--label",
        "outcome",
        "--sensitive",
        "group",
        "--categorical",
        "region_code",
        "--ordinal-levels",
        '{"education": ["school", "college", "graduate"]}',
        "--min-group-count",
        "10",
        "--set",
        "training.epochs=3",
        "--set",
        "training.auto_size=false",
        "--set",
        "evaluation.n_bootstrap=0",
    ]
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "fairprivsynth.cli",
            "generate",
            *common,
            "--mode",
            "none",
            "--n",
            "50",
            "--out",
            str(tmp_path / "s.csv"),
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    assert len(pd.read_csv(tmp_path / "s.csv")) == 50
    th = tmp_path / "th.json"
    th.write_text(json.dumps({"max_mean_ks": 1.0}))
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "fairprivsynth.cli",
            "cv",
            *common,
            "--n-splits",
            "2",
            "--thresholds",
            str(th),
            "--out",
            str(tmp_path / "cv"),
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    d = json.loads(Path(tmp_path / "cv.json").read_text())
    assert d["protocol"]["n_splits"] == 2 and d["acceptance_overall"] == "PASS"
