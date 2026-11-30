"""Evaluation modules: hand-checked privacy / utility / quality metrics and the mode-aware ``evaluate`` orchestration (toy models)."""
import numpy as np
import pandas as pd
import pytest
import torch

from fair_private_synthetic_images import FairSyntheticGenerator, FeatureAttacker, GenerationConfig, MetricHeadAttacker, PrivacyConfig
from fair_private_synthetic_images.evaluation import privacy as ev
from fair_private_synthetic_images.evaluation.quality import fidelity_with_reference, mean_pairwise_cos
from fair_private_synthetic_images.evaluation.utility import attr_report, balanced_acc, downstream_table, grouped_bootstrap_auc
from fair_private_synthetic_images.toy import ToyDecoder, ToyImageEncoder, make_identity_dataset


# ================================================================================================ privacy primitives
def test_id_scores_and_rank_k_by_hand():
    Q = np.array([[1.0, 0], [0, 1.0]])
    G = np.array([[1.0, 0], [0.8, 0.6], [0, 1.0]])
    sc = ev.id_scores(Q, G, np.array(["a", "a", "b"]), ["a", "b"])
    assert np.allclose(sc, [[1.0, 0.0], [0.6, 1.0]])
    assert ev.rank_k(sc, 1) == 1.0
    assert ev.rank_k(np.array([[0.1, 0.9], [0.9, 0.1]]), 1) == 0.0 and ev.rank_k(np.array([[0.1, 0.9], [0.9, 0.1]]), 2) == 1.0


def test_attack_perfect_and_random():
    ids = np.array([f"p{i}" for i in range(20)], dtype=object)
    E = ev._l2n(np.eye(20))
    gal = np.repeat(ids, 2)
    E_gal = np.repeat(E, 2, 0)
    t = ev.unseen_identity_attacks(E, E_gal, E, ids, gal)
    assert t.loc["real photo (attack strength)", "rank1_identification"] == 1.0 and t.loc["PRIVATE", "linkage_match_rate"] == 1.0
    assert not t.attrs["weak_attacker"]
    rng = np.random.default_rng(0)
    E_rand = ev._l2n(rng.normal(size=(20, 20)))
    t2 = ev.unseen_identity_attacks(E, E_gal, E_rand, ids, gal)
    assert t2.loc["PRIVATE", "rank1_identification"] < 0.3 and t2.loc["ideal (= random stranger)", "rank1_identification"] == 0.05
    weak = ev.unseen_identity_attacks(E_rand, E_gal, E_rand, ids, gal)
    assert weak.attrs["weak_attacker"] or weak.loc["real photo (attack strength)", "rank1_identification"] >= 0.25


def test_memorisation_and_release_reidentification_by_construction():
    rng = np.random.default_rng(1)
    n_id = 10
    T = ev._l2n(rng.normal(size=(n_id, 32)))
    y = np.repeat(np.arange(n_id), 3)
    E_train = ev._l2n(T[y] + 0.05 * rng.normal(size=(30, 32)))
    holdout = ev._l2n(rng.normal(size=(40, 32)))
    copies = E_train[::3]                                        # "synthetic" = copies of training images -> memorised
    m = ev.memorisation(E_train, y, n_id, holdout, copies, nearest_train_id=np.arange(n_id))
    assert m["too_close_to_a_train_photo_rate (PRIVATE)"] == 1.0 and m["linkage_to_nearest_train_identity (PRIVATE)"] == 1.0
    fresh = ev.memorisation(E_train, y, n_id, holdout, ev._l2n(rng.normal(size=(10, 32))))
    assert fresh["too_close_to_a_train_photo_rate (PRIVATE)"] <= 0.3
    r = ev.release_reidentification(copies, np.arange(n_id), E_train, y, n_id, E_train, y, m["_thresholds"]["identity"])
    assert r["source_identity_reidentified (synthetic)"] == 1.0 and r["chance"] == 0.1


def test_select_probe_gallery_protocol():
    ident = np.repeat(["a", "b", "c", "d"], [5, 4, 2, 6])
    pos = np.zeros(17, int)
    pos[7] = 1                                                   # identity b's 3rd image is positive
    p, g = ev.select_probe_gallery(ident, gallery_per_id=3, num_identities=10, seed=0, prefer_positive=pos)
    assert len(p) == 3 and set(ident[p]) == {"a", "b", "d"} and 7 in p          # 'c' has too few images
    assert not set(p) & set(g) and all((ident[g] == u).sum() == 3 for u in ("a", "b", "d"))


def test_per_group_privacy_has_gap_rows():
    ids = np.array([f"p{i}" for i in range(8)], dtype=object)
    E = ev._l2n(np.eye(8))
    t = ev.per_group_privacy(E, E, ids, ids, 0.5, {"sex": np.array([0, 1] * 4)})
    assert list(t.index) == ["sex=0", "sex=1", "sex |gap|"] and t.loc["sex |gap|", "rank1_identification"] == 0.0


def test_metric_head_attacker_learns_identities():
    ds = make_identity_dataset(n_ids=10, per_id=8)
    u8 = ds.load_u8(32)
    enc = ToyImageEncoder(seed=5)
    a = MetricHeadAttacker(lambda x: enc.encode(x).numpy(), epochs=20, seed=0).fit(u8, ds.identity, np.arange(len(ds)) % 4 != 0)
    assert a.val_accuracy > 0.5 and a.independent is True
    E = a.embed(u8[:5])
    assert np.allclose(np.linalg.norm(E, axis=1), 1, atol=1e-5)
    assert FeatureAttacker(lambda x: enc.encode(x).numpy()).independent is False


# ================================================================================================ utility / quality
def test_balanced_accuracy_and_attr_report_nan_semantics():
    y = np.array([[1, 0], [0, 0], [1, 0], [0, 0]])
    p = np.array([[1, 0], [0, 1], [0, 0], [0, 0]])
    b = balanced_acc(p, y)
    assert b[0] == 0.75 and np.isnan(b[1])
    r = attr_report(np.where(p == 1, 2.0, -2.0), y, ["t", "u"], "t")
    assert r["t_bacc"] == 0.75 and np.isnan(r["u_bacc"]) and r["attr_bacc_mean"] == 0.75 and r["t_auroc"] == 0.75


def test_downstream_table_and_grouped_bootstrap():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4)); y = (X[:, 0] > 0).astype(int)
    Xt = rng.normal(size=(100, 4)); yt = (Xt[:, 0] > 0).astype(int)
    t = downstream_table(X, y, X[:50], y[:50], Xt, yt, np.repeat(np.arange(50), 2), n_boot=20)
    assert list(t.index) == ["real only", "real + synthetic", "synthetic only (TSTR)"] and (t["AUROC"] > 0.9).all()
    lo, hi = grouped_bootstrap_auc(yt, Xt[:, 0], np.repeat(np.arange(50), 2), 30, 0)
    assert lo <= hi <= 1


def test_fidelity_with_reference_and_diversity():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(60, 8)), rng.normal(size=(60, 8))
    far = rng.normal(3, 1, size=(60, 8))
    r = fidelity_with_reference(a, b, far, pca_components=4)
    assert r["synthetic vs real B"]["FD"] > r["real A vs real B (reference)"]["FD"]
    E = np.ones((5, 3)) / np.sqrt(3)
    assert mean_pairwise_cos(E) == pytest.approx(1.0)


# ================================================================================================ evaluate(): mode-relevant sections
@pytest.fixture(scope="module")
def priv():
    g = FairSyntheticGenerator("privacy", make_identity_dataset(), privacy=PrivacyConfig(epochs=4, batch=64, min_group_size=3, device="cpu"),
                               semantic_encoder=ToyImageEncoder(), decoder=ToyDecoder(), device="cpu")
    g.fit()
    return g, g.generate(GenerationConfig(num_images=24, seed=0))


def test_evaluate_auto_runs_only_relevant_sections(priv):
    g, syn = priv
    rep = g.evaluate(syn, n_boot=10, num_identities=5, gallery_per_id=2)
    assert set(rep.sections) == {"privacy", "utility", "quality"} and "fairness" not in rep.sections
    p = rep.sections["privacy"]
    assert any(k.startswith("unseen-identity attacks") for k in p) and any(k.startswith("latent leakage") for k in p)
    assert any(k.startswith("released set") for k in p)
    assert rep.independence["attackers"] == {"generator-encoder attacker": False}
    assert any("no independent privacy attacker" in w for w in rep.warnings)
    assert isinstance(rep.summary(), str)
    import json; json.dumps(rep.to_dict())


def test_evaluate_all_and_independence_flags(priv):
    g, syn = priv
    enc = ToyImageEncoder(seed=11)
    feat = lambda x: enc.encode(x).numpy()
    rep = g.evaluate(syn, run="all", feature_fn=feat, feature_fn_independent=True, n_boot=10, num_identities=5, gallery_per_id=2,
                     attackers=[MetricHeadAttacker(feat, "independent toy attacker", epochs=3)],
                     attribute_classifier=lambda u: np.tile([[0.5, 0.5]], (len(u), 1)))
    assert set(rep.sections) == {"privacy", "fairness", "utility", "quality"}
    assert rep.independence["features"].startswith("independent") and rep.independence["attackers"] == {"independent toy attacker": True}
    assert "downstream group fairness on real test" in rep.sections["fairness"]
    with pytest.raises(Exception, match="unknown evaluation sections"):
        g.evaluate(syn, run=["privacy", "beauty"])


def test_evaluate_requires_synthetic_and_test_data(priv):
    g, _ = priv
    with pytest.raises(Exception, match="synthetic"):
        g.evaluate(None)


def test_downstream_table_with_a_single_class_synthetic_set():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 3)); y = (X[:, 0] > 0).astype(int)
    t = downstream_table(X, y, X[:10], np.ones(10, int), X, y, n_boot=5)
    assert t.loc["synthetic only (TSTR)", "AUROC_95CI"].startswith("undefined") and np.isfinite(t.loc["real + synthetic", "AUROC"])
