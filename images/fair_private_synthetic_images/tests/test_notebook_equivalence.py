"""Numerical equivalence with the ORIGINAL notebook.

The notebook's own function/class source is extracted with `ast` (nothing is re-typed), executed in a namespace holding the notebook's globals,
and compared with this library on identical inputs. These tests are skipped when the notebook file is not available
(set FSI_NOTEBOOK=/path/to/fair_synthetic_celeba_pipeline_v5_1_eo_exp1_disk.ipynb). They compare CODE PATHS on tiny random inputs; they say
nothing about results on CelebA, and they do not involve real notebook checkpoints.
"""
import ast
import copy
import json
import os

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

NB_PATH = os.environ.get("FSI_NOTEBOOK", "/mnt/user-data/uploads/fair_synthetic_celeba_pipeline_v5_1_eo_exp1_disk__1_.ipynb")
pytestmark = pytest.mark.skipif(not os.path.exists(NB_PATH), reason="original notebook not available (set FSI_NOTEBOOK)")

from fair_private_synthetic_images import GenerationConfig, composition_quota, fairness_metrics
from fair_private_synthetic_images.generation import GenerationAssets, LinearProbe, run_gates, sample_images
from fair_private_synthetic_images.losses import MMDProtocol, conditional_mmd_loss, mmd2_unbiased, soft_eo_penalty
from fair_private_synthetic_images.evaluation.quality import frechet_distance, kid, prdc
from fair_private_synthetic_images.models import CondLatentDiffusion
from fair_private_synthetic_images.diffusion import make_scheduler, train_diffusion
from fair_private_synthetic_images.fairness import train_fair_encoder
from conftest import make_extractor, tiny_cfg

DEV = torch.device("cpu")


def _cells():
    nb = json.load(open(NB_PATH))
    return ["".join(c["source"]) for c in nb["cells"]]


def _clean(src):
    return "\n".join("" if l.lstrip().startswith(("!", "%")) else l for l in src.splitlines())


def load_defs(ns, cells, names):
    """exec the FIRST top-level def/class named in `names` found in the given notebook cells into namespace `ns`."""
    src = _cells()
    wanted, seen = set(names), set()
    for ci in cells:
        for node in ast.parse(_clean(src[ci])).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted and node.name not in seen:
                seen.add(node.name)
                exec(compile(ast.Module([node], []), f"<notebook cell {ci}:{node.name}>", "exec"), ns)
    missing = wanted - seen
    assert not missing, f"not found in notebook cells {cells}: {missing}"
    return ns


def base_ns():
    from dataclasses import dataclass
    return {"torch": torch, "np": np, "nn": nn, "F": F, "os": os, "copy": copy, "DEVICE": DEV, "dataclass": dataclass, "SEED": 42, "MMD_FACTORS": (0.25, 1.0, 4.0), "MMD_PROTOCOL": None,
            "seed_everything": lambda s: (np.random.seed(s), torch.manual_seed(s))}


# ------------------------------------------------------------------------------------------------ losses
def test_mmd_and_soft_eo_match_notebook():
    ns = load_defs(base_ns(), [19, 20], ["sq_dists", "standardize", "rbf_kernel", "mmd2_unbiased", "median_sigma2s", "fix_mmd_protocol",
                                           "conditional_mmd_loss", "soft_eo_penalty"])
    torch.manual_seed(0)
    y = torch.tensor([1, 1, 0, 0] * 24); s = torch.tensor([0, 1, 0, 1] * 24)
    z_ref = torch.randn(200, 8) * 2 + 1
    nb_proto = ns["fix_mmd_protocol"](z_ref)
    ours = MMDProtocol.fix(z_ref, (0.25, 1.0, 4.0))
    assert torch.allclose(nb_proto["mu"], ours.mu) and torch.allclose(nb_proto["sd"], ours.sd) and nb_proto["sigma2s"] == pytest.approx(ours.sigma2s)
    z = torch.randn(96, 8) + 0.7 * s.unsqueeze(1)
    assert ns["conditional_mmd_loss"](z, y, s, norm=nb_proto).item() == pytest.approx(conditional_mmd_loss(z, y, s, ours).item(), abs=1e-6)
    a, b = torch.randn(30, 8), torch.randn(25, 8) + .3
    assert ns["mmd2_unbiased"](a, b, nb_proto["sigma2s"]).item() == pytest.approx(mmd2_unbiased(a, b, ours.sigma2s).item(), abs=1e-6)
    p = torch.rand(96)
    assert ns["soft_eo_penalty"](p, y, s).item() == pytest.approx(soft_eo_penalty(p, y, s).item(), abs=1e-7)
    keep = ~((y == 0) & (s == 1))
    assert ns["soft_eo_penalty"](p[keep], y[keep], s[keep]).item() == pytest.approx(soft_eo_penalty(p[keep], y[keep], s[keep]).item(), abs=1e-7)


# ------------------------------------------------------------------------------------------------ Stage 2: the whole training loop (variant D = cMMD + EO)
@pytest.mark.parametrize("method,lam_fair,lam_eo", [("A", 0.0, 0.0), ("D", 5.0, 3.0)])
def test_encoder_training_loop_matches_notebook(method, lam_fair, lam_eo):
    n, d, dino = 96, 20, 6
    rng = np.random.default_rng(0)
    t = rng.integers(0, 2, n); s = rng.integers(0, 2, n); t[:4], s[:4] = [0, 0, 1, 1], [0, 1, 0, 1]
    X = torch.tensor(rng.normal(size=(n, d)).astype(np.float32)); X[:, 0] += 2 * torch.tensor(t); X[:, 1] += 2 * torch.tensor(s)
    cfg = tiny_cfg(emb_dim=16, enc_epochs=3, enc_batch=32, enc_hidden=1024, dec_hidden=512, fair_per_group=8, enc_lr=1e-3, enc_weight_decay=1e-4,
                   notebook_rng_compat=True)
    ns = base_ns()
    ns.update(EMB_DIM=16, ADV_HIDDEN=128, FE_EPOCHS=3, FE_BATCH=32, FE_LR=1e-3, FAIR_PER_GROUP=8, ADV_RAMP_FRAC=0.3, RECON_DINO_WEIGHT=1.0, RECON_VAE_WEIGHT=1.0,
              UTILITY_WEIGHT=1.0, DINO_DIM=dino, GROUPS=[0, 1, 2, 3], Xtr_t=X, y_tr=t, s_tr=s, ytr_t=torch.as_tensor(t, dtype=torch.float32),
              s_tr_t=torch.as_tensor(s, dtype=torch.long), v=None)
    load_defs(ns, [9], ["Variant"]); load_defs(ns, [19, 20], ["sq_dists", "standardize", "rbf_kernel", "mmd2_unbiased", "median_sigma2s", "fix_mmd_protocol",
                                                              "conditional_mmd_loss", "GradReverse", "grad_reverse", "FairEncoder", "soft_eo_penalty", "sample_cell",
                                                              "train_fair_encoder"])
    Variant = ns["Variant"]
    ref_nb = ns["train_fair_encoder"](Variant("A"), seed=7)                             # notebook's A encoder (also fixes the protocol)
    ref_ours = train_fair_encoder(X, t, s, cfg, dino, 0.0, 0.0, None, 7, DEV)
    for k, v in ref_nb.state_dict().items():
        if not k.startswith("adv"):
            assert torch.allclose(v, ref_ours.state_dict()[k], atol=1e-6), f"reference encoder differs in {k}"
    z_ref = ref_ours(X)[0].detach()
    nb_proto = ns["fix_mmd_protocol"](ref_nb(X)[0].detach())
    ours_proto = MMDProtocol.fix(z_ref, (0.25, 1.0, 4.0))
    assert nb_proto["sigma2s"] == pytest.approx(ours_proto.sigma2s, rel=1e-5)
    if method == "A":
        return
    v = Variant("D", lam_fair, lam_eo=lam_eo)
    nb = ns["train_fair_encoder"](v, seed=7)
    ours = train_fair_encoder(X, t, s, cfg, dino, lam_fair, lam_eo, ours_proto, 7, DEV)
    for k, val in nb.state_dict().items():
        if k.startswith("adv"):
            continue                                                                    # the (inert for D) adversary has no counterpart here
        assert torch.allclose(val, ours.state_dict()[k], atol=1e-5), f"variant D encoder differs in {k}: max |diff| = {(val - ours.state_dict()[k]).abs().max():.2e}"
    assert not any(k.startswith("adv") for k in ours.state_dict())


# ------------------------------------------------------------------------------------------------ Stage 3: architecture, training loop, sampler
def _gen_ns(tmp_path, lat, t, s, n):
    from diffusers import DDPMScheduler, DDIMScheduler
    ns = base_ns()
    sched = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2", clip_sample=False)
    class _Bar:
        def __init__(self, it, **k): self.it = it
        def __iter__(self): return iter(self.it)
        def set_postfix(self, **k): pass
    ns.update(UNet2DModel=__import__("diffusers").UNet2DModel, noise_sched=sched, GEN_CHANNELS=(32, 32, 64), LATENT_RES=8, GEN_STEPS=6, GEN_BATCH=8, GEN_LR=2e-4,
              EMA_DECAY=0.999, CFG_DROP=0.1, NULL=2, AMP=False, autocast=lambda: torch.autocast(device_type="cpu", dtype=torch.float16, enabled=False), tqdm=_Bar,
              INIT_CHECKSUM={}, GEN_STATUS={}, WORK_DIR=str(tmp_path), CODE_VERSION="t", TRAIN_MODE="biased", lat_tr=lat, y_tr=t, s_tr=s, GEN_RES=64,
              TRAIN_ID_HASH="h", TRAIN_P_MALE=.4, TRAIN_P_SMILE={0: .6, 1: .3}, EMB_DIM=16, FE_EPOCHS=1, FE_BATCH=32, FE_LR=1e-3, RECON_DINO_WEIGHT=1., RECON_VAE_WEIGHT=1.,
              UTILITY_WEIGHT=1., FAIR_PER_GROUP=8, ADV_HIDDEN=128, ADV_RAMP_FRAC=.3, GEN_REUSE_TOL=1e-3, FORCE_REUSE_GENERATORS=False,
              MMD_PROTOCOL={"sigma2s": [1., 2., 3.], "sd": torch.ones(1, 3)}, DDIM_STEPS=3, SAMPLE_BATCH=4, CFG_SCALE=2.0,
              ddim=DDIMScheduler.from_config(sched.config), seed_everything=lambda sd: (np.random.seed(sd), torch.manual_seed(sd)))
    load_defs(ns, [24], ["CondLatentDiffusion", "generator_meta_compatible", "train_generator"])
    return ns


def test_generator_architecture_training_and_sampling_match_notebook(tmp_path):
    rng = np.random.default_rng(0)
    n, zd = 24, 16
    t = rng.integers(0, 2, n); s = rng.integers(0, 2, n)
    lat = torch.randn(n, 2, 4, 8, 8).half()
    z = rng.normal(size=(n, zd)).astype(np.float32)
    ns = _gen_ns(tmp_path, lat, t, s, n)
    ns["MMD_FACTORS"] = (0.25, 1.0, 4.0)
    nb_ema = ns["train_generator"](z, tag="D", seed=3)
    cfg = tiny_cfg(gen_channels=(32, 32, 64), gen_norm_groups=32, gen_layers_per_block=2, gen_steps=6, gen_batch=8, gen_lr=2e-4, gen_warmup=500, ema_decay=.999,
                   cfg_drop=.1, amp=False, log_every=100)
    ours_ema, _ = train_diffusion(lat, z, t, s, cfg, DEV, 3)
    a, b = nb_ema.state_dict(), ours_ema.state_dict()
    assert list(a) == list(b), "state-dict keys / order differ"
    worst = max((a[k].float() - b[k].float()).abs().max().item() for k in a)
    assert worst < 1e-5, f"EMA weights after 6 identical training steps differ by {worst:.2e}"
    # DDIM + classifier-free-guidance sampler on identical weights, conditions and noise
    class _VAE:
        def __init__(self, e): self.e = e
        def decode(self, x): 
            class R: pass
            r = R(); r.sample = self.e.vae.decode(x).sample; return r
    ext = make_extractor(blocks=4, sample=64)
    ns["extractor"] = type("E", (), {"vae": ext.vae})()
    ns["VAE_SCALE"] = ext.scale
    load_defs(ns, [25], ["sample_images"])
    zz, yy, ss = torch.as_tensor(z[:6]), torch.as_tensor(t[:6]), torch.as_tensor(s[:6])
    noise = torch.randn(6, 4, 8, 8, generator=torch.Generator().manual_seed(1))
    nb_img = ns["sample_images"](nb_ema, zz, yy, ss, noise.clone())
    from diffusers import DDIMScheduler
    ours_img = sample_images(ours_ema, ext, DDIMScheduler.from_config(make_scheduler(cfg).config), zz, yy, ss, noise.clone(), 2.0, 3, 4, DEV, False)
    assert torch.equal(nb_img, ours_img)


# ------------------------------------------------------------------------------------------------ composition quotas, fairness metrics, fidelity metrics
def test_quotas_match_notebook_for_every_mode():
    ns = base_ns()
    rng = np.random.default_rng(0)
    for trial in range(6):
        counts = rng.integers(1, 3000, 4)
        ns["group_counts_tr"] = counts
        load_defs(ns, [25, 47], ["quota_from_counts", "natural_quota", "integer_quota", "composition_quota", "target_share"])
        for total in (1, 7, 100, 999, 2400, 2401, 5003):
            for nb_mode, mode in (("natural", "natural"), ("gender_balanced", "sensitive_balanced"), ("group_balanced", "group_balanced")):
                assert ns["composition_quota"](nb_mode, total).tolist() == composition_quota(mode, total, counts).tolist(), (counts, total, mode)


def test_fairness_metrics_match_notebook():
    ns = base_ns()
    import pandas as pd
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
    ns.update(S_LABEL={0: "Female", 1: "Male"}, pd=pd, accuracy_score=accuracy_score, balanced_accuracy_score=balanced_accuracy_score, f1_score=f1_score,
              roc_auc_score=roc_auc_score)
    load_defs(ns, [15], ["_rate", "group_rates", "_check_binary", "fairness_metrics"])
    rng = np.random.default_rng(1)
    for _ in range(25):
        n = int(rng.integers(8, 200))
        y, s, p = rng.integers(0, 2, n), rng.integers(0, 2, n), rng.random(n)
        if _ % 5 == 0:
            s[:] = 0 if _ % 10 == 0 else s                      # include a missing group
        a = ns["fairness_metrics"](y, (p > .5).astype(int), s, p)
        b = fairness_metrics(y, (p > .5).astype(int), s, p, group_names=("Female", "Male"))
        assert set(a) == set(b) - {"TPR_diff_10", "FPR_diff_10"} | {"TPR_diff_MF", "FPR_diff_MF"}
        for k in a:
            kk = {"TPR_diff_MF": "TPR_diff_10", "FPR_diff_MF": "FPR_diff_10"}.get(k, k)
            assert (np.isnan(a[k]) and np.isnan(b[kk])) or a[k] == pytest.approx(b[kk]), k


def test_frechet_kid_prdc_match_notebook():
    ns = base_ns()
    ns.update(KID_SUBSETS=100, KID_SUBSET_SIZE=200, PRDC_K=5)
    src = _cells()[32]
    for node in ast.parse(_clean(src)).body:                       # cell 16 also builds torchmetrics objects at top level: take only the defs
        if isinstance(node, ast.FunctionDef) and node.name in {"_psd_sqrt", "frechet_distance", "kid", "prdc"}:
            exec(compile(ast.Module([node], []), node.name, "exec"), ns)
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(120, 7)), rng.normal(size=(150, 7)) * 1.3 + .5
    assert ns["frechet_distance"](a, b) == pytest.approx(frechet_distance(a, b), rel=1e-9)
    assert ns["kid"](a, b, subsets=20, subset_size=60, seed=3)[0] == pytest.approx(kid(a, b, subsets=20, subset_size=60, seed=3)[0], rel=1e-9)
    pa, pb = ns["prdc"](a, b), prdc(a, b)
    assert {k: round(v, 6) for k, v in pa.items()} == {k: round(v, 6) for k, v in pb.items()}


# ------------------------------------------------------------------------------------------------ quality gates
def test_gates_match_notebook():
    rng = np.random.default_rng(0)
    n_tr, n_gen, dino, d = 40, 60, 6, 10
    X_tr = rng.normal(size=(n_tr, d)).astype(np.float32)
    y_tr, s_tr = np.array([0, 0, 1, 1] * 10), np.array([0, 1, 0, 1] * 10)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    X_tr[:, 7] += 2 * y_tr; X_tr[:, 8] += 2 * s_tr
    lp = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
    probe_y, probe_s = lp().fit(X_tr, y_tr), lp().fit(X_tr, s_tr)
    src = rng.integers(0, n_tr, n_gen)
    X_gen = rng.normal(size=(n_gen, d)).astype(np.float32); X_gen[:, 7] += 2 * y_tr[src]; X_gen[:, 8] += 2 * s_tr[src] * (rng.random(n_gen) < .8)
    ns = base_ns()
    ns.update(DINO_DIM=dino, dino_part=lambda X: X[:, :dino], GROUPS=[0, 1, 2, 3], y_tr=y_tr, s_tr=s_tr, probe_y=probe_y, probe_s=probe_s, DUP_THRESHOLD=0.95,
              dual_features=lambda u8: X_gen)
    load_defs(ns, [27], ["l2n", "nn_to_train", "run_gates"])
    ns["train_dino_t"] = torch.as_tensor(ns["l2n"](X_tr[:, :dino]), dtype=torch.float32)
    val_sims = ns["nn_to_train"](rng.normal(size=(30, d)).astype(np.float32))[0]
    ns["MEM_THRESHOLD"] = float(np.percentile(val_sims, 90))
    cond = {"src": src, "u8": None}
    ns["run_gates"](cond, 11)
    assets = GenerationAssets(np.zeros((n_tr, 3), np.float32), y_tr, s_tr, ns["l2n"](X_tr[:, :dino]).astype(np.float32), LinearProbe(), LinearProbe(), val_sims, [str(i) for i in range(n_tr)])
    for probe, name in ((probe_y, "probe_target"), (probe_s, "probe_sensitive")):
        setattr(assets, name, LinearProbe().fit(X_tr, y_tr if name == "probe_target" else s_tr))     # our numpy probe, fitted the same way
    ours = run_gates(X_gen, src, assets, GenerationConfig(), dino, {"verify_labels": True, "memorization": True, "duplicates": True}, 11,
                     mem_thr=float(np.percentile(val_sims, 90)))
    assert (ours["verified"] == cond["verified"]).all() and (ours["not_mem"] == cond["not_mem"]).all()
    assert {g: v for g, v in ours["passing"].items()} == {g: [int(i) for i in v] for g, v in cond["passing"].items()}
