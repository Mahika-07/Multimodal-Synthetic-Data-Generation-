"""Numerical equivalence with the two ORIGINAL privacy notebooks (CelebA v2, ISIC v3).

The notebooks' own cells are executed (whole cells, or the notebook's own top-level statements selected by ``ast``; nothing is re-typed) in
a namespace holding small synthetic stand-ins for their globals, and the results are compared with this library on identical inputs.
Skipped when the notebook files are not available (set FSI_CELEBA_PRIVACY_NOTEBOOK / FSI_ISIC_NOTEBOOK). These tests compare CODE PATHS on
tiny random inputs (no DINOv2, CLIP, Kandinsky, FaceNet or real data); they say nothing about results on CelebA or ISIC.
"""
import ast
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_ATT = "/mnt/user-data/attachments/74b1852e-6d3d-5a80-83bc-94e0fb99a38b"
CELEBA = os.environ.get("FSI_CELEBA_PRIVACY_NOTEBOOK", f"{_ATT}/43972bfa-outputs_shown_privacy_preserving_celeba_dino_diffusion_v2_2.ipynb")
ISIC = os.environ.get("FSI_ISIC_NOTEBOOK", f"{_ATT}/8ba719b6-sdg_isic_solution.ipynb")
need_celeba = pytest.mark.skipif(not os.path.exists(CELEBA), reason="CelebA privacy notebook not available (set FSI_CELEBA_PRIVACY_NOTEBOOK)")
need_isic = pytest.mark.skipif(not os.path.exists(ISIC), reason="ISIC notebook not available (set FSI_ISIC_NOTEBOOK)")

from fair_private_synthetic_images.config import PrivacyConfig
from fair_private_synthetic_images.evaluation import privacy as ev
from fair_private_synthetic_images.evaluation.quality import frechet_distance, prdc
from fair_private_synthetic_images.evaluation.utility import downstream_run
from fair_private_synthetic_images.models import LatentSplitter
from fair_private_synthetic_images.privacy import (FeatureStats, IdentityModel, add_utility_noise, import_notebook_splitter, per_identity_fit_mask,
                                           train_split_model)
from fair_private_synthetic_images.utils import seed_everything

DEV = torch.device("cpu")
DIMS = dict(Z_SENS_DIM=16, Z_UTIL_DIM=12, ATTR_CH_DIM=4)


def cells(path):
    return ["".join(c["source"]) for c in json.load(open(path))["cells"]]


def _clean(src):
    return "\n".join("" if l.lstrip().startswith(("!", "%")) else l for l in src.splitlines())


def exec_defs(ns, path, cell, names):
    for node in ast.parse(_clean(cells(path)[cell])).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            exec(compile(ast.Module([node], []), f"<{Path(path).name} cell {cell}:{node.name}>", "exec"), ns)
    missing = set(names) - set(ns)
    assert not missing, missing
    return ns


def exec_cell(ns, path, cell, start=None, stop=None, skip=("display",)):
    """Execute a notebook cell (optionally only the top-level statements from the one whose source starts with ``start`` up to and
    including the one starting with ``stop``). Calls to ``display`` are skipped."""
    body = ast.parse(_clean(cells(path)[cell])).body
    src = _clean(cells(path)[cell]).splitlines()
    first = lambda n: src[n.lineno - 1].strip()
    if start is not None:
        i = next(k for k, n in enumerate(body) if first(n).startswith(start))
        body = body[i:]
    if stop is not None:
        j = next(k for k, n in enumerate(body) if first(n).startswith(stop))
        body = body[:j + 1]
    body = [n for n in body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and getattr(n.value.func, "id", "") in skip)]
    exec(compile(ast.Module(body, []), f"<{Path(path).name} cell {cell}>", "exec"), ns)
    return ns


def toy_data(n_id=12, per=8, d_raw=20, d_clip=12, seed=0, n_attr=4):
    """Identity-structured features: identity means + attribute directions + noise. Attribute 0 = 'target'."""
    rng = np.random.default_rng(seed)
    id_mu_r, id_mu_c = rng.normal(0, 1, (n_id, d_raw)), rng.normal(0, 1, (n_id, d_clip))
    dir_r, dir_c = rng.normal(0, 1, (n_attr, d_raw)), rng.normal(0, 1, (n_attr, d_clip))
    y = np.repeat(np.arange(n_id), per)
    id_level = rng.random((n_id, n_attr)) < 0.5
    A = np.zeros((len(y), n_attr), dtype=np.int64)
    A[:, 0] = rng.random(len(y)) < 0.5                    # image-level target
    A[:, 1] = rng.random(len(y)) < 0.4                    # image-level attribute
    A[:, 2:] = id_level[y][:, 2:]                         # identity-level attributes (sex / age band style)
    A[np.arange(0, len(y), per), 0] = 1                   # every identity has a positive and a negative image
    A[np.arange(1, len(y), per), 0] = 0
    Z = (id_mu_r[y] + A @ dir_r + rng.normal(0, .5, (len(y), d_raw))).astype(np.float32)
    C = (id_mu_c[y] + A @ dir_c + rng.normal(0, .5, (len(y), d_clip))).astype(np.float32)
    return Z, C, A, y


def common_ns(path_out):
    return {"torch": torch, "np": np, "nn": nn, "F": F, "math": math, "pd": pd, "random": random, "DEVICE": DEV, "SEED": 42,
            "print": lambda *a, **k: None, "display": lambda *a, **k: None, "OUTPUT_DIR": Path(path_out), "RETRAIN_SPLIT": True,
            "seed_everything": seed_everything, **DIMS}


ATTRS = ["t", "a1", "g1", "g2"]


def isic_ns(tmp_path, Z, C, A, y, fit):
    ns = common_ns(tmp_path)
    ns.update(dict(PRESERVE_ATTRS=ATTRS, TARGET="t", T_IDX=0, N_ATTR=len(ATTRS), MAX_POS_WEIGHT=25.0, SPLIT_EPOCHS=6, SPLIT_BATCH=32, SPLIT_LR=1e-3,
                   TRAIN_NOISE_MAX=1.0, TRAIN_STYLE_NOISE_MAX=1.0, W_REC=1.0, W_ID=1.0, W_ATTR=2.0, W_SWAP=0.5, W_ADV=1.0, W_SAME=2.0,
                   PRIVACY_NOISE_STD=0.5, STYLE_NOISE_STD=0.5, SURROGATE_MATCH_ATTRS=["t", "g1", "g2"], MIN_GROUP_SIZE=2, SURROGATE_SPREAD=1.0,
                   SENS_NOISE_STD=0.05, SURROGATE_CANDIDATES=64, SOURCE_SIM_QUANTILE=0.3, MEMORISATION_QUANTILE=0.5, RENORM_CONDITION=True,
                   Z_RAW_TRAIN=Z, CLIP_TRAIN=C, FIT=fit, VAL=~fit, N_ID=int(y.max()) + 1, D_RAW=Z.shape[1], D_CLIP=C.shape[1],
                   TRAIN_META=pd.DataFrame({**{a: A[:, j] for j, a in enumerate(ATTRS)}, "id_class": y})))
    exec_defs(ns, ISIC, 7, ["to_dev", "pos_weight_for", "balanced_acc", "safe_auc", "attr_report", "LinearProbe", "mlp", "add_utility_noise",
                            "CosFaceHead", "LatentSplitter", "Adversaries"])
    from sklearn.metrics import roc_auc_score
    ns["roc_auc_score"] = roc_auc_score
    return ns


def isic_cfg(**kw):
    return PrivacyConfig(z_sens_dim=16, z_util_dim=12, attr_dim=4, epochs=6, batch=32, min_group_size=2, **kw)


def lib_train(Z, C, A, y, fit, cfg):
    seed_everything(42)
    st = FeatureStats.compute(Z, C, fit, torch.zeros(1, C.shape[1]))
    t = lambda a, d=torch.float32: torch.as_tensor(np.asarray(a), dtype=d)
    X_all = t(st.split_input(Z, C, cfg.split_input))
    out = train_split_model(X_all, t((C - st.c_mu) / st.c_sd), t(C), t(A), t(y, torch.long), torch.as_tensor(np.where(fit)[0]),
                            torch.as_tensor(np.where(~fit)[0]), int(y.max()) + 1, cfg, DEV, 0, A[~fit], t(st.c_mu), t(st.c_sd))
    return st, out


def same_state(a, b):
    return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


# ================================================================================================ models and helpers
@need_isic
@need_celeba
@pytest.mark.parametrize("path,cell", [("isic", 7), ("celeba", 9)])
def test_split_model_classes_and_noise_match_notebook(path, cell, tmp_path):
    p = ISIC if path == "isic" else CELEBA
    ns = exec_defs(common_ns(tmp_path), p, cell, ["mlp", "CosFaceHead", "LatentSplitter", "Adversaries", "add_utility_noise"])
    torch.manual_seed(0); nb = ns["LatentSplitter"](20, 12, 7, 4)
    torch.manual_seed(0); ours = LatentSplitter(20, 12, 7, 4, 16, 12, 4)
    assert same_state(nb.state_dict(), ours.state_dict())             # same layers, same init order -> identical weights
    nb.eval(); ours.eval()
    x = torch.randn(9, 20)
    (a1, b1), (a2, b2) = nb.split(x), ours.split(x)
    assert torch.equal(a1, a2) and torch.equal(b1, b2) and torch.equal(nb.condition(a1, b1), ours.condition(a2, b2))
    z_u = torch.randn(6, 12)
    sig = torch.rand(6, 1)
    assert torch.equal(ns["add_utility_noise"](z_u, sig, 0.7, torch.Generator().manual_seed(3)),
                       add_utility_noise(z_u, sig, 0.7, 4, torch.Generator().manual_seed(3)))


# ================================================================================================ training loops (whole notebook cells)
@need_isic
def test_isic_v3_split_training_cell_matches_library(tmp_path):
    Z, C, A, y = toy_data()
    fit = per_identity_fit_mask(y, 0.2, 42)
    ns = exec_cell(isic_ns(tmp_path, Z, C, A, y, fit), ISIC, 8)
    st, (sp, _, best, hist, final, _) = lib_train(Z, C, A, y, fit, isic_cfg())
    assert same_state(ns["splitter"].state_dict(), sp.state_dict())
    assert ns["best"]["epoch"] == best["epoch"] and ns["best"]["score"] == pytest.approx(best["score"], abs=1e-9)
    assert [list(r.values()) for r in ns["history"]] == [list(r.values()) for r in hist]
    assert np.allclose(ns["X_MU"], st.x_mu) and ns["CLIP_NORM"] == pytest.approx(st.clip_norm)
    # the notebook's own checkpoint file (split_model_v3.pt) loads into the library's splitter after the shape check
    sd, _ = import_notebook_splitter(str(tmp_path / "split_model_v3.pt"), LatentSplitter(32, 12, 12, 4, 16, 12, 4))
    assert same_state(sd, sp.state_dict())


@need_celeba
def test_celeba_v2_split_training_cell_matches_library(tmp_path):
    Z, C, A, y = toy_data(seed=1)
    fit = per_identity_fit_mask(y, 0.2, 42)
    ns = common_ns(tmp_path)
    ns.update(dict(PRESERVE_ATTRS=ATTRS, SPLIT_EPOCHS=6, SPLIT_BATCH=32, SPLIT_LR=1e-3, TRAIN_NOISE_MAX=1.25, TRAIN_STYLE_NOISE_MAX=1.75,
                   W_REC=1.0, W_ID=1.0, W_ATTR=2.0, W_SWAP=0.5, W_ADV=1.0, PRIVACY_NOISE_STD=0.75, STYLE_NOISE_STD=1.0, Z_RAW_TRAIN=Z, CLIP_TRAIN=C,
                   FIT=fit, VAL=~fit, N_ID=12, D_RAW=20, D_CLIP=12, ZERO_EMBED=torch.zeros(1, 12),
                   TRAIN_META=pd.DataFrame({**{a: A[:, j] for j, a in enumerate(ATTRS)}, "id_class": y})))
    exec_defs(ns, CELEBA, 9, ["to_dev", "LinearProbe", "mlp", "add_utility_noise", "CosFaceHead", "LatentSplitter", "Adversaries"])
    exec_cell(ns, CELEBA, 10)
    assert ns["splitter"].training is True   # same notebook behaviour as ISIC (see the identity-model test): left in train mode
    cfg = PrivacyConfig.celeba_v2(z_sens_dim=16, z_util_dim=12, attr_dim=4, epochs=6, batch=32, min_group_size=2)
    _, (sp, _, best, hist, _, _) = lib_train(Z, C, A, y, fit, cfg)
    assert same_state(ns["splitter"].state_dict(), sp.state_dict())
    assert ns["best"]["epoch"] == best["epoch"] and [list(r.values()) for r in ns["history"]] == [list(r.values()) for r in hist]
    # CelebA checkpoint layout (numpy arrays inside) loads with restricted unpickling
    sd, extra = import_notebook_splitter(str(tmp_path / "split_model.pt"), LatentSplitter(20, 12, 12, 4, 16, 12, 4))
    assert same_state(sd, sp.state_dict()) and extra["PRESERVE_ATTRS"] == ATTRS and isinstance(extra["X_MU"], np.ndarray)
    with pytest.raises(Exception, match="shapes do not match"):
        import_notebook_splitter(str(tmp_path / "split_model.pt"), LatentSplitter(20, 12, 13, 4, 16, 12, 4))   # one identity too many


# ================================================================================================ identity model + privacy transformation
@need_isic
def test_isic_identity_model_and_privacy_transform_match_notebook(tmp_path):
    Z, C, A, y = toy_data(seed=2)
    fit = per_identity_fit_mask(y, 0.2, 42)
    ns = exec_cell(isic_ns(tmp_path, Z, C, A, y, fit), ISIC, 8)
    # DOCUMENTED DEVIATION: the notebook cell ends with print(..., split_val_metrics()), which switches the splitter back to .train(), so
    # every later notebook step runs with dropout active. The library uses eval mode; compare the remaining logic in eval mode.
    assert ns["splitter"].training is True
    ns["splitter"].eval()
    torch.manual_seed(7)
    exec_cell(ns, ISIC, 9, stop="SOURCE_SIM_LIMIT")
    exec_defs(ns, ISIC, 9, ["privacy_transform"])
    cfg = isic_cfg()
    st = FeatureStats.compute(Z, C, fit, torch.zeros(1, 12))
    with torch.no_grad():
        zs, zu = ns["splitter"].split(torch.as_tensor(st.split_input(Z, C, "semantic+condition")))
    torch.manual_seed(7)
    im = IdentityModel.build(zs, zu, A, y, fit, ATTRS, ["t", "g1", "g2"], ["t"], cfg)
    assert torch.equal(ns["PROTOTYPES"], im.prototypes) and (ns["PROTO_ATTRS"] == im.proto_attrs).all()
    assert torch.equal(ns["ID_CHOL"], im.id_chol) and ns["TRAIN_SIM_LIMIT"] == im.train_sim_limit and ns["SOURCE_SIM_LIMIT"] == im.source_sim_limit
    for kw in (dict(exclude=y[:20], src_attrs=A[:20]), dict(src_attrs=None), dict(match_attributes=False), dict(replace_identity=False)):
        a = ns["privacy_transform"](zs[:20], zu[:20], seed=43, return_info=True, **kw)
        b = im.transform(zs[:20], zu[:20], seed=43, return_info=True, **kw)
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
        for k in a[2]:
            assert np.array_equal(a[2][k], b[2][k], equal_nan=True), k


@need_celeba
def test_celeba_identity_model_predicted_match_attributes_match_notebook(tmp_path):
    Z, C, A, y = toy_data(seed=3)
    fit = per_identity_fit_mask(y, 0.2, 42)
    ns = common_ns(tmp_path)
    ns.update(dict(PRESERVE_ATTRS=ATTRS, FIT=fit, VAL=~fit, N_ID=12, Z_RAW_TRAIN=Z, X_MU=Z[fit].mean(0), X_SD=Z[fit].std(0) + 1e-6,
                   C_SD_T=torch.ones(12), C_MU_T=torch.zeros(12), CLIP_NORM=1.0, RENORM_CONDITION=True, SURROGATE_MATCH_ATTRS=["g1", "g2"],
                   MIN_GROUP_SIZE=2, SURROGATE_SPREAD=1.0, SENS_NOISE_STD=0.05, SURROGATE_CANDIDATES=64, SOURCE_SIM_QUANTILE=0.3,
                   MEMORISATION_QUANTILE=0.5, PRIVACY_NOISE_STD=0.75, STYLE_NOISE_STD=1.0,
                   TRAIN_META=pd.DataFrame({**{a: A[:, j] for j, a in enumerate(ATTRS)}, "id_class": y})))
    exec_defs(ns, CELEBA, 9, ["to_dev", "LinearProbe", "mlp", "add_utility_noise", "CosFaceHead", "LatentSplitter", "Adversaries"])
    torch.manual_seed(0)
    ns["splitter"] = ns["LatentSplitter"](20, 12, 12, 4).eval()
    torch.manual_seed(5)
    exec_cell(ns, CELEBA, 11, stop="SOURCE_SIM_LIMIT")
    exec_defs(ns, CELEBA, 11, ["privacy_transform"])
    zs, zu = ns["ZS_TR"], ns["ZU_TR"]
    torch.manual_seed(5)
    im = IdentityModel.build(zs, zu, A, y, fit, ATTRS, ["g1", "g2"], [], PrivacyConfig.celeba_v2(attr_dim=4, z_util_dim=12, min_group_size=2))
    assert torch.equal(ns["ID_CHOL"], im.id_chol) and (ns["PROTO_ATTRS"] == im.proto_attrs).all() and ns["SOURCE_SIM_LIMIT"] == im.source_sim_limit
    a = ns["privacy_transform"](zs[:15], zu[:15], exclude=y[:15], seed=9, return_info=True)
    b = im.transform(zs[:15], zu[:15], exclude=y[:15], seed=9, return_info=True)   # no src_attrs: predicted from Z_utility (v2)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and np.array_equal(a[2]["nearest_train_id"], b[2]["nearest_train_id"])


# ================================================================================================ evaluation code
def _emb(n, d, seed):
    return ev._l2n(np.random.default_rng(seed).normal(size=(n, d)))


@need_isic
def test_attack_rank_and_memorisation_match_notebook(tmp_path):
    rng = np.random.default_rng(0)
    n_p, G, n_id = 15, 3, 10
    probe_ids = np.array([f"p{i}" for i in range(n_p)], dtype=object)
    gal_ids = np.repeat(probe_ids, G)
    base = _emb(n_p, 16, 1)
    E_REAL = ev._l2n(base + 0.4 * rng.normal(size=base.shape))
    E_GAL = ev._l2n(np.repeat(base, G, 0) + 0.4 * rng.normal(size=(n_p * G, 16)))
    E_PRIV, E_RECON = _emb(n_p, 16, 2), ev._l2n(base + 1.0 * rng.normal(size=base.shape))
    SAME = probe_ids[:, None] == gal_ids[None, :]
    S_REAL = E_REAL @ E_GAL.T
    TAU = float(np.quantile(S_REAL[~SAME], 0.99))
    ns = common_ns(tmp_path)
    ns.update(dict(GAL_IDS=gal_ids, PROBE_IDS=probe_ids, E_GAL=E_GAL, E_REAL=E_REAL, SAME=SAME, TAU=TAU))
    exec_defs(ns, ISIC, 11, ["id_scores", "rank_k"])
    exec_defs(ns, ISIC, 14, ["attack"])
    for E, link in ((E_PRIV, True), (E_RECON, True), (E_REAL, False)):
        assert ns["attack"](E, linkage=link) == pytest.approx(ev.attack(E, E_GAL, SAME, TAU, probe_ids, gal_ids, E_REAL if link else None))
    tab = ev.unseen_identity_attacks(E_REAL, E_GAL, E_PRIV, probe_ids, gal_ids, E_RECON)
    assert tab.attrs["tau_far1"] == TAU and tab.loc["PRIVATE", "rank1_identification"] == ns["attack"](E_PRIV)["rank1_identification"]
    # memorisation block of ISIC cell 15, executed on stand-in embeddings
    Y_TR = np.repeat(np.arange(n_id), 6)
    FIT = per_identity_fit_mask(Y_TR, 0.2, 42)
    F_TRAIN = _emb(len(Y_TR), 16, 3)
    nearest_id = rng.integers(0, n_id, n_p)
    ns.update(dict(N_ID=n_id, FIT=FIT, Y_TR=Y_TR, MEM_IMAGES_PER_ID=3, F_TRAIN=F_TRAIN, attacker_embed=lambda f: np.asarray(f), E_PRIV=E_PRIV,
                   E_RECON=E_RECON, PRIV_INFO={"nearest_train_id": nearest_id}))
    exec_cell(ns, ISIC, 15, start="_rng = np.random.RandomState(SEED)", stop="MEMORISATION = {")
    rows = ev.memorisation_sample(Y_TR, FIT, 3, 42)
    assert (np.asarray(ns["mem_rows"]) == rows).all()
    ours = ev.memorisation(F_TRAIN[rows], Y_TR[rows], n_id, np.concatenate([E_REAL, E_GAL]), E_PRIV, nearest_id, E_RECON, seed=42)
    nb = ns["MEMORISATION"]
    for k_nb, k_ours in [("nearest_train_photo_cos (unseen real patients)", "nearest_train_photo_cos (unseen real people)"),
                         ("too_close_to_a_train_photo_rate (PRIVATE)", "too_close_to_a_train_photo_rate (PRIVATE)"),
                         ("too_close_to_a_train_patient_rate (PRIVATE)", "too_close_to_a_train_identity_rate (PRIVATE)"),
                         ("too_close_to_a_train_patient_rate (reconstruction)", "too_close_to_a_train_identity_rate (reconstruction)"),
                         ("linkage_to_nearest_train_patient (PRIVATE)", "linkage_to_nearest_train_identity (PRIVATE)")]:
        assert nb[k_nb] == pytest.approx(ours[k_ours]), k_nb
    # the placebo uses the notebook's RNG stream *after* drawing mem_rows; ours draws it from a fresh RandomState(seed)
    assert 0 <= ours["linkage_placebo (shuffled)"] <= 1


@need_isic
def test_downstream_run_and_fidelity_match_notebook(tmp_path):
    rng = np.random.default_rng(4)
    X, Xh = rng.normal(size=(120, 6)), rng.normal(size=(90, 6))
    y, yh = (X[:, 0] + rng.normal(0, 1, 120) > 0.8).astype(int), (Xh[:, 0] + rng.normal(0, 1, 90) > 0.8).astype(int)
    groups = np.repeat(np.arange(30), 3)
    ns = common_ns(tmp_path)
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
    from sklearn.preprocessing import StandardScaler
    from scipy.spatial.distance import cdist
    ns.update(dict(LogisticRegression=LogisticRegression, StandardScaler=StandardScaler, roc_auc_score=roc_auc_score, roc_curve=roc_curve,
                   average_precision_score=average_precision_score, cdist=cdist, LOGREG_C=0.1, N_BOOT=50, Z_RAW_HOLD=Xh, y_hold=yh,
                   H_GROUPS=list(pd.Series(np.arange(90)).groupby(groups).indices.values())))
    exec_defs(ns, ISIC, 17, ["sens_at_spec", "boot_ci", "run"])
    a, b = ns["run"]("x", X, y), downstream_run("x", X, y, Xh, yh, groups, n_boot=50, seed=42)
    for k in ("AUROC", "AP", "sens@90%spec", "AUROC_95CI", "n_train"):
        assert a[k] == (pytest.approx(b[k]) if isinstance(a[k], float) else b[k]), k
    exec_defs(ns, ISIC, 18, ["frechet", "prdc"])
    r, f = rng.normal(size=(80, 5)), rng.normal(0.3, 1.2, size=(70, 5))
    assert ns["frechet"](r, f) == pytest.approx(frechet_distance(r, f), rel=1e-6)
    assert ns["prdc"](r, f, 5) == pytest.approx(prdc(r, f, 5), abs=1e-6)


@need_isic
def test_latent_leakage_table_matches_notebook_cell(tmp_path):
    Z, C, A, y = toy_data(seed=5)
    fit = per_identity_fit_mask(y, 0.2, 42)
    ns = isic_ns(tmp_path, Z, C, A, y, fit)
    reps = {"Z_raw (DINOv2)": Z, "other": C}
    ns.update(dict(reps=reps, Y_TR=y, A_TR=A, ATTR_POS_W=torch.as_tensor(np.clip((1 - A[fit].mean(0)) / A[fit].mean(0), 1, 25), dtype=torch.float32)))
    torch.manual_seed(1)
    exec_cell(ns, ISIC, 10, start="rows = []", stop="LATENT_TABLE")
    torch.manual_seed(1)
    ours = ev.latent_leakage(reps, y, A, fit, ATTRS, "t", 25.0)
    nb = ns["LATENT_TABLE"]
    assert np.allclose(nb["patient_id_acc (held-out)"].to_numpy(), ours["identity_acc (held-out)"].to_numpy())
    assert np.allclose(nb["t_auroc"].to_numpy(), ours["t_auroc"].to_numpy()) and np.allclose(nb["attr_bacc_mean"], ours["attr_bacc_mean"])
