"""Privacy evaluation of the privacy notebooks: re-identification / verification / linkage attacks on UNSEEN identities, calibrated
memorisation of TRAINING identities, re-identification of the source identity from a released synthetic set, latent identity leakage,
and per-group privacy.

Attackers are pluggable (:class:`IdentityAttacker`). Each declares ``independent``: True only if it shares NO model with the generator
(the notebooks used FaceNet for faces and an ImageNet ResNet-50 + metric head for dermoscopy; their DINOv2-space attacker is NOT
independent of the generator's DINOv2 encoder). Reports mark results from non-independent attackers, and a run with no independent
attacker is flagged. Always read the "real photo (attack strength)" row first: if the attacker cannot re-identify REAL photos, low
leakage on synthetic ones means nothing.

Conventions (from the notebooks): embeddings are L2-normalised; a query's score for a person is its best cosine over that person's gallery
photos; the verification threshold tau is the 99% quantile of real non-matching probe-gallery similarities (1% false-accept rate);
"too close" = closer than 95% of unseen real people are to the training set.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import DataValidationError, logger, seed_everything


def _l2n(E) -> np.ndarray:
    E = np.asarray(E, dtype=np.float32)
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)


# ================================================================================================ attack primitives (notebook functions)
def id_scores(Q, G, gallery_ids, id_order) -> np.ndarray:
    """(n_query x n_people) = best cosine against each person's gallery photos."""
    Q = F.normalize(torch.as_tensor(np.asarray(Q), dtype=torch.float32), dim=1)
    G = F.normalize(torch.as_tensor(np.asarray(G), dtype=torch.float32), dim=1)
    S = (Q @ G.t()).numpy()
    gallery_ids = np.asarray(gallery_ids)
    return np.stack([S[:, gallery_ids == pid].max(1) for pid in id_order], axis=1)


def rank_k(scores: np.ndarray, k: int) -> float:
    """Query i belongs to id_order[i]; share of queries whose true person is among the top k."""
    true = np.arange(len(scores))
    order = np.argsort(-scores, axis=1)[:, :k]
    return float((order == true[:, None]).any(1).mean())


def attack(E, E_gal, same, tau: float, probe_ids, gal_ids, E_real=None) -> dict:
    """Verification match rate at tau, rank-1 / rank-5 identification, mean cosine to own gallery [+ linkage to the original photo]."""
    S = E @ E_gal.T
    sc = id_scores(E, E_gal, gal_ids, probe_ids)
    out = {"verification_match_rate": float((S[same] > tau).mean()), "rank1_identification": rank_k(sc, 1),
           "rank5_identification": rank_k(sc, 5), "mean_cos_to_own_gallery": float(S[same].mean())}
    if E_real is not None:
        link = (E * E_real).sum(1)
        out.update({"linkage_match_rate": float((link > tau).mean()), "mean_cos_to_original": float(link.mean())})
    return out


# ================================================================================================ attackers
class IdentityAttacker:
    """Interface: ``fit(images_u8, identity, fit_mask)`` (may be a no-op) and ``embed(images_u8) -> (N, d)`` unit-norm numpy."""
    name: str = "attacker"
    independent: bool = False

    def fit(self, images_u8, identity, fit_mask=None) -> "IdentityAttacker":
        return self

    def embed(self, images_u8) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class FeatureAttacker(IdentityAttacker):
    """Cosine matching in a feature space, standardised with the training images' statistics (notebooks' DINO-space attacker).
    ``feature_fn(u8) -> (N, d)``. Set ``independent=True`` only if feature_fn shares no model with the generator."""

    def __init__(self, feature_fn: Callable, name: str = "feature-space attacker", independent: bool = False):
        self.feature_fn, self.name, self.independent = feature_fn, name, independent
        self.mu = self.sd = None

    def fit(self, images_u8, identity, fit_mask=None):
        f = np.asarray(self.feature_fn(images_u8), dtype=np.float32)
        m = np.ones(len(f), bool) if fit_mask is None else np.asarray(fit_mask)
        self.mu, self.sd = f[m].mean(0), f[m].std(0) + 1e-6
        return self

    def embed(self, images_u8):
        f = np.asarray(self.feature_fn(images_u8), dtype=np.float32)
        return _l2n((f - self.mu) / self.sd) if self.mu is not None else _l2n(f)


class MetricHeadAttacker(IdentityAttacker):
    """ISIC notebook ``ReIDAttacker``: frozen backbone features -> MLP projection trained with a CosFace head on the TRAINING identities
    (fit photos), embeddings = normalised projection. ``feature_fn`` should be a backbone the generator does not use (ISIC: ResNet-50)."""

    def __init__(self, feature_fn: Callable, name: str = "metric-head attacker", independent: bool = True, epochs: int = 40,
                 batch: int = 256, dim: int = 128, seed: int = 42, device: str = "cpu"):
        self.feature_fn, self.name, self.independent = feature_fn, name, independent
        self.epochs, self.batch, self.dim, self.seed, self.device = epochs, batch, dim, seed, torch.device(device)
        self.val_accuracy = float("nan")

    def fit(self, images_u8, identity, fit_mask=None):
        from ..models import CosFaceHead, mlp
        f = np.asarray(self.feature_fn(images_u8), dtype=np.float32)
        ids = pd.factorize(pd.Series(np.asarray(identity)))[0]
        fit = np.ones(len(f), bool) if fit_mask is None else np.asarray(fit_mask, bool)
        self.mu, self.sd = f[fit].mean(0), f[fit].std(0) + 1e-6
        seed_everything(self.seed)
        n_id = int(ids.max()) + 1

        class _Net(nn.Module):
            def __init__(s, d_in):
                super().__init__()
                s.proj, s.head = mlp(d_in, 512, self.dim), CosFaceHead(self.dim, n_id)

            def embed(s, x):
                return F.normalize(s.proj(x), dim=1)
        self.net = _Net(f.shape[1]).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=1e-3, weight_decay=1e-2)
        X = torch.as_tensor((f - self.mu) / self.sd, device=self.device)
        Y = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        fit_i = torch.as_tensor(np.where(fit)[0], device=self.device)
        steps = max(1, int(np.ceil(len(fit_i) / self.batch)))
        self.net.train()
        for _ in range(self.epochs):
            perm = fit_i[torch.randperm(len(fit_i), device=self.device)]
            for b in range(steps):
                idx = perm[b * self.batch:(b + 1) * self.batch]
                if len(idx) < 2:
                    continue
                x = X[idx] + 0.05 * torch.randn_like(X[idx])
                loss = F.cross_entropy(self.net.head(self.net.embed(x), Y[idx]), Y[idx])
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        self.net.eval()
        val = ~fit
        if val.any():
            with torch.no_grad():
                pred = self.net.head(self.net.embed(X[torch.as_tensor(np.where(val)[0])])).argmax(1).cpu().numpy()
            self.val_accuracy = float((pred == ids[val]).mean())
        return self

    @torch.no_grad()
    def embed(self, images_u8):
        f = np.asarray(self.feature_fn(images_u8), dtype=np.float32)
        return self.net.embed(torch.as_tensor((f - self.mu) / self.sd, device=self.device)).cpu().numpy()


# ================================================================================================ probe / gallery protocol
def select_probe_gallery(identity, gallery_per_id: int = 3, num_identities: int = 100, seed: int = 42, prefer_positive=None):
    """Unseen-identity protocol: per selected identity 1 probe photo (anonymised) + ``gallery_per_id`` other photos (attacker's gallery).
    ``prefer_positive``: optional 0/1 array; the probe is a positive image when the identity has one (ISIC: its melanoma)."""
    ident = pd.Series(np.asarray(identity))
    groups = ident.groupby(ident).indices
    pool = np.array(sorted([k for k, v in groups.items() if len(v) >= 1 + gallery_per_id], key=str), dtype=object)
    if len(pool) < 2:
        raise DataValidationError(f"the unseen-identity protocol needs >= 2 test identities with >= {1 + gallery_per_id} images; found {len(pool)}")
    rng = np.random.RandomState(seed)
    chosen = pool[rng.choice(len(pool), size=min(num_identities, len(pool)), replace=False)]
    probes, gallery = [], []
    for pid in chosen:
        idx = rng.permutation(groups[pid])
        probe = idx[0]
        if prefer_positive is not None:
            pos = idx[np.asarray(prefer_positive)[idx] == 1]
            probe = pos[0] if len(pos) else idx[0]
        probes.append(int(probe))
        gallery += [int(i) for i in idx if i != probe][:gallery_per_id]
    return np.array(probes), np.array(gallery)


def unseen_identity_attacks(E_real, E_gal, E_private, probe_ids, gal_ids, E_recon=None, ref_attrs_probe=None, ref_attrs_gal=None,
                            ref_name: str = "same attributes") -> pd.DataFrame:
    """The notebooks' PRIVACY table for one attacker: real-photo attack strength, [reconstruction without privacy], PRIVATE, and the ideal
    (random stranger) / same-attribute-stranger references."""
    probe_ids, gal_ids = np.asarray(probe_ids, dtype=object), np.asarray(gal_ids, dtype=object)
    same = probe_ids[:, None] == gal_ids[None, :]
    S_real = E_real @ E_gal.T
    tau = float(np.quantile(S_real[~same], 0.99))
    rows = {"real photo (attack strength)": attack(E_real, E_gal, same, tau, probe_ids, gal_ids)}
    if E_recon is not None:
        rows["reconstruction (no privacy)"] = attack(E_recon, E_gal, same, tau, probe_ids, gal_ids, E_real)
    rows["PRIVATE"] = attack(E_private, E_gal, same, tau, probe_ids, gal_ids, E_real)
    n = len(probe_ids)
    rows["ideal (= random stranger)"] = {"verification_match_rate": 0.01, "rank1_identification": 1 / n, "rank5_identification": min(5, n) / n,
                                          "mean_cos_to_own_gallery": float(S_real[~same].mean())}
    if ref_attrs_probe is not None and np.asarray(ref_attrs_probe).shape[1] > 0:
        sa = (np.asarray(ref_attrs_probe)[:, None, :] == np.asarray(ref_attrs_gal)[None, :, :]).all(-1) & ~same
        if sa.any():
            rows[f"reference: stranger with {ref_name}"] = {"verification_match_rate": float((S_real[sa] > tau).mean()),
                                                            "mean_cos_to_own_gallery": float(S_real[sa].mean())}
    df = pd.DataFrame(rows).T
    df.attrs["tau_far1"] = tau
    real_r1 = rows["real photo (attack strength)"]["rank1_identification"]
    df.attrs["weak_attacker"] = bool(real_r1 < min(5 / n, 0.5))  # notebooks: rank-1 < 5 / N (N = 100); capped for small N
    if df.attrs["weak_attacker"]:
        logger.warning("the attacker barely recognises REAL photos (rank-1 %.3f, chance %.3f): low leakage is weak evidence of privacy", real_r1, 1 / n)
    return df


# ================================================================================================ memorisation of training identities
def identity_templates(E_train_img, mem_y, n_id: int) -> np.ndarray:
    T = np.stack([E_train_img[mem_y == c].mean(0) for c in range(n_id)])
    return T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-8)


def memorisation(E_train_img, mem_y, n_id: int, E_holdout, E_private, nearest_train_id=None, E_recon=None, seed: int = 42) -> dict:
    """Calibrated memorisation test (privacy notebooks, v2): nearest-training-photo and nearest-training-identity similarity of private
    images vs the 95% quantile of what UNSEEN real people reach; targeted linkage to the training identity nearest to the sampled new
    identity, against a shuffled placebo and chance."""
    T = identity_templates(E_train_img, mem_y, n_id)

    def nearest(E):
        s_img = (E @ E_train_img.T).max(1)
        S_id = E @ T.T
        return s_img, S_id.max(1), S_id.argmax(1)
    h_img, h_id, _ = nearest(E_holdout)
    thr_img, thr_id = np.quantile(h_img, 0.95), np.quantile(h_id, 0.95)
    p_img, p_id, p_arg = nearest(E_private)
    out = {"nearest_train_photo_cos (unseen real people)": float(h_img.mean()), "nearest_train_photo_cos (PRIVATE)": float(p_img.mean()),
           "too_close_to_a_train_photo_rate (PRIVATE)": float((p_img > thr_img).mean()),
           "too_close_to_a_train_identity_rate (PRIVATE)": float((p_id > thr_id).mean()),
           "too_close_reference (unseen real people, by construction)": 0.05}
    if E_recon is not None:
        out["too_close_to_a_train_identity_rate (reconstruction)"] = float((nearest(E_recon)[1] > thr_id).mean())
    if nearest_train_id is not None:
        rng = np.random.RandomState(seed)
        nt = np.asarray(nearest_train_id)
        out["linkage_to_nearest_train_identity (PRIVATE)"] = float((p_arg == nt).mean())
        out["linkage_placebo (shuffled)"] = float(np.mean([(p_arg == rng.permutation(nt)).mean() for _ in range(20)]))
        out["linkage_chance"] = 1 / n_id
    out["_thresholds"] = {"image": float(thr_img), "identity": float(thr_id)}
    return out


def release_reidentification(E_syn, syn_source_ids, E_train_img, mem_y, n_id: int, E_val_real, y_val, thr_id: Optional[float] = None) -> dict:
    """Can an attacker who holds templates of every training identity tell WHICH training identity a released synthetic image came from?
    Reference: held-out REAL photos of the training identities (what re-identification of real data looks like)."""
    T = identity_templates(E_train_img, mem_y, n_id)
    S = E_syn @ T.T
    out = {"source_identity_reidentified (synthetic)": float((S.argmax(1) == np.asarray(syn_source_ids)).mean()),
           "source_identity_reidentified (real held-out photo, reference)": float(((E_val_real @ T.T).argmax(1) == np.asarray(y_val)).mean()),
           "chance": 1 / n_id}
    if thr_id is not None:
        out["too_close_to_a_train_identity_rate (synthetic)"] = float((S.max(1) > thr_id).mean())
    return out


def memorisation_sample(id_class, fit_mask, per_id: int = 3, seed: int = 42) -> np.ndarray:
    """Training photos per identity used by the memorisation attacker (notebooks: MEM_IMAGES_PER_ID = 3 FIT photos)."""
    rng = np.random.RandomState(seed)
    rows = []
    for c in range(int(np.max(id_class)) + 1):
        idx = np.where(fit_mask & (id_class == c))[0]
        rows += rng.choice(idx, size=min(per_id, len(idx)), replace=False).tolist()
    return np.array(rows, dtype=int)


# ================================================================================================ latent leakage
def latent_leakage(reps: Dict[str, np.ndarray], id_class, attrs, fit_mask, names: Sequence[str], target_name: Optional[str],
                   max_pos_weight: float = 25.0, device="cpu") -> pd.DataFrame:
    """Probes trained on "fit" photos, tested on held-out "val" photos of the SAME training identities (privacy notebooks' latent table).
    Want: Z_sensitive high identity accuracy; Z_utility + noise and Z_private near chance; attributes high except in Z_sensitive."""
    from ..privacy import TorchLinearProbe, pos_weight_for
    from .utility import attr_report
    FIT, VAL = np.asarray(fit_mask, bool), ~np.asarray(fit_mask, bool)
    n_id = int(np.max(id_class)) + 1
    pw = pos_weight_for(attrs[FIT], max_pos_weight, torch.device(device))
    rows = []
    for name, Z in reps.items():
        id_acc = TorchLinearProbe(n_id, device=device).fit(Z[FIT], id_class[FIT]).accuracy(Z[VAL], id_class[VAL])
        probe = TorchLinearProbe(attrs.shape[1], multilabel=True, pos_weight=pw, device=device).fit(Z[FIT], attrs[FIT])
        rows.append({"representation": name, "identity_acc (held-out)": id_acc, **attr_report(probe.scores(Z[VAL]), attrs[VAL], names, target_name)})
    df = pd.DataFrame(rows).set_index("representation")
    df.attrs["identity_chance"] = 1 / n_id
    return df


# ================================================================================================ per-group privacy
def per_group_privacy(E_private, E_gal, probe_ids, gal_ids, tau: float, groups: Dict[str, np.ndarray], private_scores=None,
                      labels=None, names: Sequence[str] = (), target_name: Optional[str] = None) -> pd.DataFrame:
    """Privacy (and, if scores are given, label preservation) per sensitive group, with |gap| rows (notebooks' fairness cells)."""
    from .utility import attr_report
    probe_ids, gal_ids = np.asarray(probe_ids, dtype=object), np.asarray(gal_ids, dtype=object)
    same = probe_ids[:, None] == gal_ids[None, :]
    S = E_private @ E_gal.T
    sc = id_scores(E_private, E_gal, gal_ids, probe_ids)
    hit = np.argmax(sc, axis=1) == np.arange(len(sc))
    rows = {}
    for col, vals in groups.items():
        vals = np.asarray(vals)
        sub = {}
        for g in (0, 1):
            m = vals == g
            if not m.any():
                continue
            row = {"n": int(m.sum()), "verification_match_rate": float((S[m][same[m]] > tau).mean()), "rank1_identification": float(hit[m].mean())}
            if private_scores is not None:
                rep = attr_report(np.asarray(private_scores)[m], np.asarray(labels)[m], names, target_name)
                row.update({k: v for k, v in rep.items() if k == "attr_bacc_mean" or (target_name and k.startswith(target_name))})
            sub[f"{col}={g}"] = row
        rows.update(sub)
        if len(sub) == 2:
            a, b = sub.values()
            rows[f"{col} |gap|"] = {k: abs(a[k] - b[k]) for k in a if k in b}
    return pd.DataFrame(rows).T
