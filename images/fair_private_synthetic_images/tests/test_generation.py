import numpy as np
import pandas as pd
import pytest
import torch

import fair_private_synthetic_images.generation as gen_mod
from fair_private_synthetic_images import ConfigError, FairSynthError, GenerationConfig
from fair_private_synthetic_images.generation import GenerationAssets, LinearProbe, run_gates, sample_images, compute_features
from conftest import make_arrays


def cfg(**kw):
    base = dict(num_images=40, composition="group_balanced", seed=3, ddim_steps=2, sample_batch=16)
    base.update(kw)
    return GenerationConfig(**base)


# ---------------------------------------------------------------- composition is honoured exactly when no gate removes images
@pytest.mark.parametrize("mode,custom", [("natural", None), ("sensitive_balanced", None), ("group_balanced", None),
                                         ("custom", {(0, 0): 1, (0, 1): 1, (1, 0): 2, (1, 1): 4})])
def test_exact_quotas_without_quality_filter(fitted, mode, custom):
    g, _, _ = fitted
    imgs, meta = g.generate(cfg(num_images=41, composition=mode, custom_proportions=custom, quality_filter=False))
    r = g.last_report
    assert len(imgs) == len(meta) == 41 and r.complete and r.proportions_preserved and r.quota.sum() == 41
    assert np.bincount(meta["group"], minlength=4).tolist() == r.quota.tolist()
    assert imgs.dtype == torch.uint8 and imgs.shape[1:] == (3, 32, 32)
    assert r.max_share_error <= 1 / 41 + 1e-9 + 1e-12 or mode == "custom" or r.max_share_error <= 1.0 / 41 + 1e-9
    assert any("quality_filter=False" in n for n in r.notes)


def test_metadata_is_traceable_and_consistent(fitted):
    g, tr, _ = fitted
    _, meta = g.generate(cfg(quality_filter=False))
    assert (meta["group"] == 2 * meta["target"] + meta["sensitive"]).all()
    # every image's intended labels are those of its real source image; labels are never reassigned
    src = meta["source_index"].to_numpy()
    assert (meta["target"].to_numpy() == tr.target[src]).all() and (meta["sensitive"].to_numpy() == tr.sensitive[src]).all()
    assert (meta["source_id"].to_numpy() == np.asarray(tr.ids, dtype=object)[src]).all()


def test_generation_deterministic_given_seed(fitted):
    g, _, _ = fitted
    a, ma = g.generate(cfg(quality_filter=False)); b, mb = g.generate(cfg(quality_filter=False)); c, _ = g.generate(cfg(quality_filter=False, seed=4))
    assert torch.equal(a, b) and ma.equals(mb) and not torch.equal(a, c)


def test_source_pool_smaller_than_quota_reuses_sources_and_says_so(fitted):
    g, tr, _ = fitted
    counts = np.bincount(2 * tr.target + tr.sensitive, minlength=4)
    n = int(counts.min() * 4 * 3)
    _, meta = g.generate(cfg(num_images=n, quality_filter=False))
    assert any("re-used" in x for x in g.last_report.plan.notes)
    assert meta["source_index"].duplicated().any()


def test_zero_quota_cell_without_sources_is_an_error(fitted):
    g, _, _ = fitted
    saved = g.latent.assets.target.copy(), g.latent.assets.sensitive.copy()
    try:
        keep = ~((g.latent.assets.target == 1) & (g.latent.assets.sensitive == 1))
        g.latent.assets.target, g.latent.assets.sensitive = g.latent.assets.target.copy(), g.latent.assets.sensitive.copy()
        g.latent.assets.target[~keep], g.latent.assets.sensitive[~keep] = 0, 0  # pretend the (1,1) cell does not exist
        with pytest.raises(ConfigError, match="training data has none"):
            g.generate(cfg(composition="group_balanced"))
    finally:
        g.latent.assets.target, g.latent.assets.sensitive = saved


# ---------------------------------------------------------------- shortfall policies (gate outcome is injected so the test is deterministic)
def limited_gates(limit_cell, limit):
    def fake(feats, src, assets, gcfg, sem, active, seed, mem_thr=None):
        grp = 2 * assets.target[src] + assets.sensitive[src]
        passing = {gg: np.flatnonzero(grp == gg).tolist()[: (limit if gg == limit_cell else 10 ** 9)] for gg in range(4)}
        return {"verified": np.ones(len(src), bool), "not_mem": np.ones(len(src), bool), "nn_sim": np.zeros(len(src), np.float32), "group": grp, "passing": passing}
    return fake


def test_shortfall_report_policy_flags_incomplete_and_does_not_retarget(fitted, monkeypatch):
    g, _, _ = fitted
    monkeypatch.setattr(gen_mod, "run_gates", limited_gates(3, 3))
    imgs, meta = g.generate(cfg(num_images=40, shortfall_policy="report", max_topup_rounds=0))
    r = g.last_report
    assert r.quota.tolist() == [10, 10, 10, 10] and r.achieved.tolist() == [10, 10, 10, 3] and r.shortfall.tolist() == [0, 0, 0, 7]
    assert not r.complete and not r.proportions_preserved and len(imgs) == 33 and r.max_share_error > 0.05
    assert any("DEVIATES" in n for n in r.notes)


def test_shortfall_shrink_policy_keeps_requested_proportions(fitted, monkeypatch):
    g, _, _ = fitted
    monkeypatch.setattr(gen_mod, "run_gates", limited_gates(3, 3))
    imgs, meta = g.generate(cfg(num_images=40, shortfall_policy="shrink", max_topup_rounds=0))
    r = g.last_report
    assert r.proportions_preserved and not r.complete and len(imgs) < 40 and r.achieved.max() - r.achieved.min() <= 1
    assert r.achieved[3] <= 3 and np.bincount(meta["group"], minlength=4).tolist() == r.achieved.tolist()


def test_shortfall_raise_policy(fitted, monkeypatch):
    g, _, _ = fitted
    monkeypatch.setattr(gen_mod, "run_gates", limited_gates(3, 3))
    with pytest.raises(FairSynthError, match="short of their quota"):
        g.generate(cfg(shortfall_policy="raise", max_topup_rounds=0))


def test_everything_rejected_with_shrink_raises(fitted, monkeypatch):
    g, _, _ = fitted
    monkeypatch.setattr(gen_mod, "run_gates", limited_gates(3, 0))   # no image of cell (1,1) ever passes
    with pytest.raises(FairSynthError, match="Not even one image"):
        g.generate(cfg(num_images=40, composition="group_balanced", shortfall_policy="shrink", max_topup_rounds=0))


def test_topup_rounds_recover_a_short_cell(fitted, monkeypatch):
    g, _, _ = fitted
    calls = {"n": 0}

    def fake(feats, src, assets, gcfg, sem, active, seed, mem_thr=None):
        calls["n"] += 1
        grp = 2 * assets.target[src] + assets.sensitive[src]
        lim = 4 if calls["n"] == 1 else 10 ** 9  # first pass: only 4 images of cell 0 survive; later passes: all
        passing = {gg: np.flatnonzero(grp == gg).tolist()[: (lim if gg == 0 else 10 ** 9)] for gg in range(4)}
        return {"verified": np.ones(len(src), bool), "not_mem": np.ones(len(src), bool), "nn_sim": np.zeros(len(src), np.float32), "group": grp, "passing": passing}
    monkeypatch.setattr(gen_mod, "run_gates", fake)
    _, meta = g.generate(cfg(num_images=40, max_topup_rounds=2))
    r = g.last_report
    assert len(r.topup) == 1 and r.topup[0]["short_before"][0] > 0 and r.complete and len(meta) == 40
    assert r.funnel.loc["t0_s0", "generated"] > r.funnel.loc["t0_s0", "returned"] - 1


# ---------------------------------------------------------------- gates (unit tests on hand-made features)
def make_assets(n=8, d=6, val_sims=None):
    rng = np.random.default_rng(0)
    train_sem = rng.normal(size=(n, d)).astype(np.float32); train_sem /= np.linalg.norm(train_sem, axis=1, keepdims=True)
    t = np.array([0, 0, 1, 1] * (n // 4)); s = np.array([0, 1, 0, 1] * (n // 4))
    pt, ps = LinearProbe(), LinearProbe()
    pt.mean = ps.mean = np.zeros(d, np.float32); pt.scale = ps.scale = np.ones(d, np.float32)
    pt.coef = np.eye(d, dtype=np.float32)[0] * 10; ps.coef = np.eye(d, dtype=np.float32)[1] * 10; pt.intercept = ps.intercept = 0.0
    return GenerationAssets(np.zeros((n, 3), np.float32), t, s, train_sem, pt, ps, val_sims, [f"i{k}" for k in range(n)])


def feats(rows, d=6):
    f = np.zeros((len(rows), d), np.float32)
    for i, (a, b, rest) in enumerate(rows):
        f[i, 0], f[i, 1] = a, b
        f[i, 2:] = rest
    return f


def test_label_verifier_gate_rejects_images_that_do_not_show_the_intended_labels():
    assets = make_assets()
    src = np.array([0, 1, 2, 3])  # intended (t, s): (0,0) (0,1) (1,0) (1,1)
    # feature 0 > 0 means "target=1", feature 1 > 0 means "sensitive=1"
    f = feats([(-1, -1, [1, 0, 0, 0]), (-1, -1, [0, 1, 0, 0]), (1, -1, [0, 0, 1, 0]), (-1, 1, [0, 0, 0, 1])])  # 3rd ok, 4th wrong target, 2nd wrong s
    out = run_gates(f, src, assets, GenerationConfig(), 6, {"verify_labels": True, "memorization": False, "duplicates": False}, 0)
    assert out["verified"].tolist() == [True, False, True, False]
    assert out["passing"] == {0: [0], 1: [], 2: [2], 3: []}
    off = run_gates(f, src, assets, GenerationConfig(), 6, {"verify_labels": False, "memorization": False, "duplicates": False}, 0)
    assert off["verified"].all()


def test_memorization_gate_uses_threshold():
    assets = make_assets()
    src = np.array([0, 1])
    near_copy = assets.train_sem_n[0] * 5          # identical direction to a training image -> cosine similarity 1
    f = np.stack([near_copy, -assets.train_sem_n[1] + 0.3 * assets.train_sem_n[2]])
    inactive = {"verify_labels": False, "memorization": True, "duplicates": False}
    out = run_gates(f.astype(np.float32), src, assets, GenerationConfig(), 6, inactive, 0, mem_thr=0.99)
    assert out["not_mem"].tolist() == [False, True] and out["nn_sim"][0] == pytest.approx(1.0, abs=1e-5)


def test_duplicate_gate_keeps_one_of_two_near_identical_images_per_cell():
    assets = make_assets()
    src = np.array([0, 0, 0, 4])  # all four from cell (0,0)
    a = np.array([1, 0, 0, 0, 0, 0], np.float32); b = np.array([0, 1, 0, 0, 0, 0], np.float32)
    f = np.stack([a, a * 2, b, a])
    out = run_gates(f, src, assets, GenerationConfig(duplicate_threshold=0.95), 6, {"verify_labels": False, "memorization": False, "duplicates": True}, 0)
    kept = out["passing"][0]
    assert sorted(len(set(map(tuple, f[kept].round(3)))) for _ in [0]) == [len(kept)] and len(kept) == 2   # {a-like, b}


def test_memorization_threshold_from_validation_similarities():
    assets = make_assets(val_sims=np.linspace(0, 1, 101).astype(np.float32))
    assert assets.memorization_threshold(99) == pytest.approx(0.99, abs=1e-6)
    assert make_assets().memorization_threshold(99) is None


def test_gate_flags_when_no_validation_data(fitted):
    g, tr, _ = fitted
    saved = g.latent.assets.val_nn_sim
    g.latent.assets.val_nn_sim = None
    try:
        g.generate(cfg(num_images=8, memorization_gate=True, max_topup_rounds=0, shortfall_policy="report"))
        r = g.last_report
        assert r.gates_active["memorization"] is False and any("memorization gate DISABLED" in n for n in r.notes)
    finally:
        g.latent.assets.val_nn_sim = saved


def test_auditor_is_optional_and_recorded(fitted):
    g, _, _ = fitted
    _, meta = g.generate(cfg(quality_filter=False))
    assert g.last_report.audit is None and "audit_target_prob" not in meta.columns
    calls = []
    def auditor(x):
        calls.append(len(x)); return np.full((len(x), 2), 0.9)   # claims every image is (target=1, sensitive=1)
    _, meta = g.generate(cfg(num_images=40, quality_filter=False), auditor=auditor)
    a = g.last_report.audit
    assert sum(calls) == 40 and a["observed_cell_shares"] == [0, 0, 0, 1.0] and a["intended_cell_shares"] == [.25] * 4
    assert a["per_cell"]["t1_s1"]["target_agreement"] == 1.0 and a["per_cell"]["t0_s0"]["target_agreement"] == 0.0
    assert "audit_target_prob" in meta.columns and "_probs" not in a


def test_sampler_shapes_dtype_and_cfg_scale_zero(fitted):
    g, _, _ = fitted
    from diffusers import DDIMScheduler
    from fair_private_synthetic_images.diffusion import make_scheduler
    ddim = DDIMScheduler.from_config(make_scheduler(g.latent.config).config)
    n = 5; z = torch.as_tensor(g.latent.assets.z_cond[:n]); y = torch.as_tensor(g.latent.assets.target[:n]); s = torch.as_tensor(g.latent.assets.sensitive[:n])
    noise = gen_mod.make_noise(n, (4, 8, 8), 0)
    out = sample_images(g.latent.diffusion, g.extractor, ddim, z, y, s, noise, 0.0, 2, 4, g.latent.device, False)
    out2 = sample_images(g.latent.diffusion, g.extractor, ddim, z, y, s, noise, 2.0, 2, 4, g.latent.device, False)
    assert out.shape == (5, 3, 32, 32) and out.dtype == torch.uint8 and not torch.equal(out, out2)
