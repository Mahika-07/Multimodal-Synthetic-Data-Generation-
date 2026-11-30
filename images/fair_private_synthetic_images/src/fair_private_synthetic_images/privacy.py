"""Privacy mechanism of the CelebA v2 and ISIC v3 notebooks (one implementation; ``PrivacyConfig`` selects the variant).

    image --frozen ImageEncoder--> Z_raw --+--> LatentSplitter --> Z_sensitive (identity, unit sphere)
          --frozen decoder.embed--> C ----/                    \\-> Z_utility = [attribute channel | style channel]
    privacy transformation:
        Z_sensitive -> NEW identity sampled from a Gaussian model of TRAINING identities that share the match attributes
                       (no donor), kept only if (1) no closer to ANY training identity than training identities are to each other
                       (memorisation guard) and (2) no closer to the source than most same-attribute strangers (source guard)
        Z_utility   -> attribute channel + N(0, privacy_noise_std^2), style channel + N(0, style_noise_std^2)
    Z_private --bridge--> decoder embedding --frozen ConditionalDecoder--> synthetic image

This is an EMPIRICAL anonymisation evaluated with re-identification and memorisation attacks. It is NOT differential privacy: there is
no privacy budget and no formal guarantee. The fitted engine stores per-image codes and per-identity prototypes of the training people,
so a checkpoint is as confidential as the training data itself.

Faithfulness: the training loop, checkpoint selection, identity model, guards and transformation are line-by-line ports of the notebook
cells (numerically compared in tests/test_notebook_equivalence.py). Changes, all for generality: notebook globals became arguments; the
CelebA/ISIC differences became ``PrivacyConfig`` switches; dataset-specific attribute names became column lists; the per-identity
fit/val split is done by :func:`per_identity_fit_mask` instead of the notebooks' dataset-specific selection cells.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import PrivacyConfig
from .evaluation.utility import balanced_acc, safe_auc
from .models import Adversaries, LatentSplitter
from .utils import CheckpointError, DataValidationError, FairSynthError, logger, seed_everything


def _to_dev(x, device, dtype=torch.float32):
    if isinstance(x, torch.Tensor):
        return x.to(device, dtype)
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


# ================================================================================================ helpers ported from the notebooks
class TorchLinearProbe:
    """A fresh linear classifier trained full-batch with Adam (privacy notebooks' ``LinearProbe``); attacker / evaluator / match probe."""

    def __init__(self, n_out: int, multilabel: bool = False, steps: int = 300, lr: float = 0.05, wd: float = 1e-3, pos_weight=None,
                 device="cpu"):
        self.n_out, self.multilabel, self.steps, self.lr, self.wd = n_out, multilabel, steps, lr, wd
        self.pos_weight, self.device = pos_weight, torch.device(device)

    def fit(self, X, y) -> "TorchLinearProbe":
        X = _to_dev(X, self.device)
        y = _to_dev(y, self.device, torch.float32 if self.multilabel else torch.long)
        self.mu, self.sd = X.mean(0, keepdim=True), X.std(0, keepdim=True) + 1e-6
        Xn = (X - self.mu) / self.sd
        self.lin = nn.Linear(X.shape[1], self.n_out).to(self.device)
        opt = torch.optim.Adam(self.lin.parameters(), lr=self.lr, weight_decay=self.wd)
        with torch.enable_grad():
            for _ in range(self.steps):
                out = self.lin(Xn)
                loss = (F.binary_cross_entropy_with_logits(out, y, pos_weight=self.pos_weight) if self.multilabel else F.cross_entropy(out, y))
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.lin.requires_grad_(False)
        return self

    def logits(self, X):
        return self.lin((_to_dev(X, self.device) - self.mu) / self.sd)

    @torch.no_grad()
    def scores(self, X) -> np.ndarray:
        return self.logits(X).cpu().numpy()

    @torch.no_grad()
    def predict(self, X) -> np.ndarray:
        out = self.logits(X)
        return (out > 0).long().cpu().numpy() if self.multilabel else out.argmax(1).cpu().numpy()

    def accuracy(self, X, y):
        p, y = self.predict(X), np.asarray(y)
        return (p == y).mean(0) if self.multilabel else float((p == y).mean())

    def state(self) -> dict:
        return {"mu": self.mu.cpu(), "sd": self.sd.cpu(), "weight": self.lin.weight.detach().cpu(), "bias": self.lin.bias.detach().cpu(),
                "multilabel": torch.tensor(int(self.multilabel))}

    @classmethod
    def from_state(cls, st: dict, device="cpu") -> "TorchLinearProbe":
        p = cls(int(st["weight"].shape[0]), bool(int(st["multilabel"])), device=device)
        p.mu, p.sd = st["mu"].to(p.device), st["sd"].to(p.device)
        p.lin = nn.Linear(st["weight"].shape[1], st["weight"].shape[0]).to(p.device)
        p.lin.weight.data.copy_(st["weight"])
        p.lin.bias.data.copy_(st["bias"])
        p.lin.requires_grad_(False)
        return p


def pos_weight_for(Y, max_pos_weight: float, device) -> Optional[torch.Tensor]:
    """Rare-class BCE weight (1 - p) / p clipped to [1, max_pos_weight] per column (ISIC). ``max_pos_weight <= 1`` -> None (CelebA: unweighted)."""
    if max_pos_weight <= 1:
        return None
    pos = np.asarray(Y, dtype=np.float64).mean(0).clip(1e-6, 1 - 1e-6)
    return torch.tensor(np.clip((1 - pos) / pos, 1.0, max_pos_weight), dtype=torch.float32, device=device)


def add_utility_noise(z_u: torch.Tensor, attr_std, style_std, attr_dim: int, gen: Optional[torch.Generator] = None) -> torch.Tensor:
    """Gaussian noise on Z_utility: attr_std on the attribute channel, style_std on the style channel (floats or (B, 1) tensors)."""
    noise = torch.randn_like(z_u) if gen is None else torch.randn(z_u.shape, generator=gen).to(z_u.device)
    B, D = z_u.shape
    ones_a = torch.ones(B, attr_dim, device=z_u.device)
    ones_s = torch.ones(B, D - attr_dim, device=z_u.device)
    scale = torch.cat([attr_std * ones_a, style_std * ones_s], dim=1)
    return z_u + scale * noise


def per_identity_fit_mask(identity, val_fraction: float = 0.2, seed: int = 42) -> np.ndarray:
    """True = "fit" photo, False = held-out "val" photo of a TRAINING identity: per identity n_val = min(max(1, round(f * n)), n - 1)
    (the notebooks' rule). Identities are processed in sorted order with one RandomState, so the split is reproducible."""
    ident = pd.Series(np.asarray(identity))
    rng = np.random.RandomState(seed)
    fit = np.ones(len(ident), dtype=bool)
    for _, idx in sorted(ident.groupby(ident).indices.items(), key=lambda kv: str(kv[0])):
        picks = rng.permutation(idx)
        n_val = min(max(1, int(round(val_fraction * len(picks)))), len(picks) - 1)
        fit[picks[:n_val]] = False
    return fit


@dataclass
class FeatureStats:
    """Standardisation statistics of the FIT photos (notebook X_MU / X_SD / C_MU / C_SD / CLIP_NORM / ZERO_EMBED)."""
    x_mu: np.ndarray
    x_sd: np.ndarray
    c_mu: np.ndarray
    c_sd: np.ndarray
    clip_norm: float
    zero_embed: torch.Tensor

    @classmethod
    def compute(cls, Z_raw, CLIP, fit, zero_embed) -> "FeatureStats":
        return cls(Z_raw[fit].mean(0), Z_raw[fit].std(0) + 1e-6, CLIP[fit].mean(0), CLIP[fit].std(0) + 1e-6,
                   float(np.median(np.linalg.norm(CLIP[fit], axis=1))), torch.as_tensor(zero_embed, dtype=torch.float32))

    def split_input(self, z_raw, clip, mode: str) -> np.ndarray:
        """Splitter input: standardised semantic features (v2) or [standardised semantic | standardised decoder embedding] (v3)."""
        x = (np.asarray(z_raw, dtype=np.float32) - self.x_mu) / self.x_sd
        if mode == "semantic":
            return x.astype(np.float32)
        return np.hstack([x, (np.asarray(clip, dtype=np.float32) - self.c_mu) / self.c_sd]).astype(np.float32)

    def state(self) -> dict:
        return {k: torch.as_tensor(np.asarray(getattr(self, k))) for k in ("x_mu", "x_sd", "c_mu", "c_sd")} | {
            "clip_norm": torch.tensor(self.clip_norm, dtype=torch.float64), "zero_embed": self.zero_embed}

    @classmethod
    def from_state(cls, st: dict) -> "FeatureStats":
        return cls(st["x_mu"].numpy(), st["x_sd"].numpy(), st["c_mu"].numpy(), st["c_sd"].numpy(), float(st["clip_norm"]), st["zero_embed"])


# ================================================================================================ split-model training
def train_split_model(X_all: torch.Tensor, C_all: torch.Tensor, Craw_all: torch.Tensor, U_all: torch.Tensor, Y_all: torch.Tensor,
                      fit_i: torch.Tensor, val_i: torch.Tensor, n_id: int, cfg: PrivacyConfig, device: torch.device,
                      target_idx: Optional[int], A_val: np.ndarray, c_mu_t: torch.Tensor, c_sd_t: torch.Tensor,
                      init_state: Optional[dict] = None):
    """The notebooks' split-model cell. Inputs are the prepared device tensors (standardised splitter input, standardised / raw decoder
    embeddings, preserved attributes, identity classes, fit / val row indices, decoder-embedding mean / std on the device). The caller
    seeds the RNG (the notebooks call seed_everything(SEED) at the top of the cell).

    Returns (splitter (eval mode), adversaries, best = {"epoch", "score"}, history rows, CLIP-space probes)."""
    n_attr = U_all.shape[1]
    v3 = cfg.selection == "v3"
    if v3 and target_idx is None:
        raise FairSynthError("selection='v3' scores checkpoints by the target's AUROC: the target column must be preserved")
    # same-identity partner sampler (ISIC): a random FIT photo of the same identity for every row
    Y_np = Y_all.cpu().numpy()
    fit_np = fit_i.cpu().numpy()
    _fit_sorted = fit_np[np.argsort(Y_np[fit_np], kind="stable")]
    _ids_sorted = Y_np[_fit_sorted]
    _g_start = np.searchsorted(_ids_sorted, np.arange(n_id), side="left")
    _g_count = np.searchsorted(_ids_sorted, np.arange(n_id), side="right") - _g_start
    if (_g_count == 0).any():
        raise DataValidationError("every training identity needs at least one FIT photo")
    FIT_SORTED, G_START, G_COUNT = (_to_dev(a, device, torch.long) for a in (_fit_sorted, _g_start, _g_count))

    def partner(idx, gen=None):
        y = Y_all[idx]
        u = torch.rand(len(idx), device=device) if gen is None else torch.rand(len(idx), generator=gen).to(device)
        return FIT_SORTED[G_START[y] + (u * G_COUNT[y]).long().clamp(max=G_COUNT[y] - 1)]

    attr_pos_w = pos_weight_for(U_all[fit_i].cpu().numpy(), cfg.max_pos_weight, device)
    clip_attr_probe = TorchLinearProbe(n_attr, multilabel=True, pos_weight=attr_pos_w, device=device).fit(C_all[fit_i], U_all[fit_i])
    clip_id_probe = TorchLinearProbe(n_id, device=device).fit(C_all[fit_i], Y_all[fit_i])

    splitter = LatentSplitter(X_all.shape[1], C_all.shape[1], n_id, n_attr, cfg.z_sens_dim, cfg.z_util_dim, cfg.attr_dim).to(device)
    adv = Adversaries(n_id, n_attr, cfg.z_sens_dim, cfg.z_util_dim).to(device)
    steps_per_epoch = max(1, math.ceil(len(fit_i) / cfg.batch))
    LOG_N_ID, LOG_2 = math.log(n_id), math.log(2.0)
    RAMP_EPOCHS = max(1.0, 0.3 * cfg.epochs)

    @torch.no_grad()
    def val_metrics():
        splitter.eval(); adv.eval()
        zs, zu = splitter.split(X_all[val_i])
        if v3:
            zu_n = add_utility_noise(zu, cfg.privacy_noise_std, cfg.style_noise_std, cfg.attr_dim, torch.Generator().manual_seed(cfg.seed))
        else:
            zu_n = add_utility_noise(zu, cfg.privacy_noise_std, cfg.style_noise_std, cfg.attr_dim)
        c_hat = splitter.condition(zs, zu) * c_sd_t + c_mu_t
        m = {"val_id_acc(Z_s)": (splitter.id_head(zs).argmax(1) == Y_all[val_i]).float().mean().item()}
        if v3:
            zs_partner, _ = splitter.split(X_all[partner(val_i, torch.Generator().manual_seed(cfg.seed))])
            r2 = lambda c: 1.0 - F.mse_loss(c, C_all[val_i]).item()
            logits = splitter.attr_logits(zu_n).cpu().numpy()
            m.update({"val_attr_bacc(Z_u+noise)": float(np.nanmean(balanced_acc((logits > 0).astype(np.int64), A_val))),
                      "val_target_auroc(Z_u+noise)": safe_auc(A_val[:, target_idx], logits[:, target_idx]),
                      "val_adv_id_acc(Z_u+noise)": (adv.id_from_u(zu_n).argmax(1) == Y_all[val_i]).float().mean().item(),
                      "val_bridge_cos": F.cosine_similarity(c_hat, Craw_all[val_i]).mean().item(),
                      "val_rec_r2(Z_u+noise)": r2(splitter.condition(zs, zu_n)),
                      "val_same_identity_swap_r2": r2(splitter.condition(zs_partner, zu_n))})
        else:
            m.update({"val_attr_acc(Z_u+noise)": ((splitter.attr_logits(zu_n) > 0).float() == U_all[val_i]).float().mean().item(),
                      "val_adv_id_acc(Z_u+noise)": (adv.id_from_u(zu_n).argmax(1) == Y_all[val_i]).float().mean().item(),
                      "val_bridge_cos": F.cosine_similarity(c_hat, Craw_all[val_i]).mean().item()})
        splitter.train(); adv.train()
        return m

    def score_of(m):
        if v3:
            return float(np.nan_to_num(m["val_target_auroc(Z_u+noise)"], nan=0.5) + np.nan_to_num(m["val_attr_bacc(Z_u+noise)"], nan=0.5)
                         - m["val_adv_id_acc(Z_u+noise)"] + m["val_same_identity_swap_r2"])
        return m["val_attr_acc(Z_u+noise)"] - m["val_adv_id_acc(Z_u+noise)"] + m["val_bridge_cos"]

    min_select = min(max(5, RAMP_EPOCHS / 2), cfg.epochs) if v3 else RAMP_EPOCHS
    history: List[dict] = []
    if init_state is not None:
        splitter.load_state_dict(init_state)
        best = {"epoch": None, "score": float("nan"), "imported": True}
    else:
        opt_main = torch.optim.AdamW(splitter.parameters(), lr=cfg.lr, weight_decay=1e-2)
        opt_adv = torch.optim.AdamW(adv.parameters(), lr=cfg.lr, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_main, T_max=cfg.epochs * steps_per_epoch)
        best = {"score": -float("inf"), "epoch": None, "state": None}
        splitter.train(); adv.train()
        for epoch in range(1, cfg.epochs + 1):
            ramp = min(1.0, epoch / RAMP_EPOCHS)
            perm = fit_i[torch.randperm(len(fit_i), device=device)]
            names = ("rec", "id", "attr", "swap", "conf") + (("same",) if cfg.same_identity_swap else ())
            sums = {k: 0.0 for k in names}
            for b in range(steps_per_epoch):
                idx = perm[b * cfg.batch:(b + 1) * cfg.batch]
                if len(idx) < 2:
                    continue
                x = X_all[idx] + 0.05 * torch.randn_like(X_all[idx])
                c, c_raw, u, y = C_all[idx], Craw_all[idx], U_all[idx], Y_all[idx]
                z_s, z_u = splitter.split(x)
                sig_a = cfg.train_noise_max * torch.rand(len(idx), 1, device=device)
                sig_s = cfg.train_style_noise_max * torch.rand(len(idx), 1, device=device)
                z_u_n = add_utility_noise(z_u, sig_a, sig_s, cfg.attr_dim)

                adv_loss = (F.cross_entropy(adv.id_from_u(z_u_n.detach()), y)
                            + F.binary_cross_entropy_with_logits(adv.attr_from_s(z_s.detach()), u))
                opt_adv.zero_grad(set_to_none=True); adv_loss.backward(); opt_adv.step()

                l_id = F.cross_entropy(splitter.id_head(z_s, y), y)
                l_attr = F.binary_cross_entropy_with_logits(splitter.attr_logits(z_u_n), u, pos_weight=attr_pos_w)
                c_hat = splitter.condition(z_s, z_u_n)
                c_hat_raw = c_hat * c_sd_t + c_mu_t
                l_rec = F.mse_loss(c_hat, c) + (1 - F.cosine_similarity(c_hat_raw, c_raw)).mean()
                if cfg.same_identity_swap:
                    j = partner(idx)
                    z_s_j, _ = splitter.split(X_all[j] + 0.05 * torch.randn_like(X_all[j]))
                    c_same = splitter.condition(z_s_j, z_u_n)
                    l_same = F.mse_loss(c_same, c) + (1 - F.cosine_similarity(c_same * c_sd_t + c_mu_t, c_raw)).mean()
                p = torch.randperm(len(idx), device=device)
                c_swap = splitter.condition(z_s[p], z_u_n)
                l_swap = (F.binary_cross_entropy_with_logits(clip_attr_probe.logits(c_swap), u, pos_weight=attr_pos_w)
                          + F.cross_entropy(clip_id_probe.logits(c_swap), y[p]))
                l_conf = (-F.log_softmax(adv.id_from_u(z_u_n), dim=1).mean() - LOG_N_ID
                          + F.binary_cross_entropy_with_logits(adv.attr_from_s(z_s), torch.full_like(u, 0.5)) - LOG_2)
                loss = cfg.w_rec * l_rec + cfg.w_id * l_id + cfg.w_attr * l_attr + cfg.w_swap * l_swap + cfg.w_adv * ramp * l_conf
                if cfg.same_identity_swap:
                    loss = loss + cfg.w_same * l_same
                opt_main.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(splitter.parameters(), 5.0)
                opt_main.step(); sched.step()
                vals = (l_rec, l_id, l_attr, l_swap, l_conf) + ((l_same,) if cfg.same_identity_swap else ())
                for k, v in zip(sums, vals):
                    sums[k] += float(v.detach()) / steps_per_epoch
            if epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs:
                m = val_metrics()
                score = score_of(m)
                if epoch >= min_select and score > best["score"]:
                    best = {"score": score, "epoch": epoch, "state": {k: v.detach().clone() for k, v in splitter.state_dict().items()}}
                row = {"epoch": epoch, **{k: round(v, 4) for k, v in sums.items()}, **{k: round(v, 3) for k, v in m.items()}, "score": round(score, 3)}
                history.append(row)
                if epoch == 1 or epoch % 10 == 0 or epoch == cfg.epochs:
                    logger.info("split model %s", row)
        if best["state"] is not None:
            splitter.load_state_dict(best["state"])
        else:
            logger.warning("no split-model checkpoint was eligible for selection (epochs < selection start); using the last epoch")
        best.pop("state", None)
    splitter.eval(); adv.eval()
    final = val_metrics()
    splitter.eval(); adv.eval()
    return splitter, adv, best, history, final, (clip_attr_probe, clip_id_probe)


# ================================================================================================ identity model + transformation
class IdentityModel:
    """Prototypes of the training identities, their identity-level match attributes, the Gaussian identity model and both guards."""

    def __init__(self, prototypes, proto_attrs, id_chol, train_sim_limit, source_sim_limit, match_idx, match_probe, cfg: PrivacyConfig):
        self.prototypes, self.proto_attrs, self.id_chol = prototypes, proto_attrs, id_chol
        self.train_sim_limit, self.source_sim_limit = float(train_sim_limit), float(source_sim_limit)
        self.match_idx, self.match_probe, self.cfg = list(match_idx), match_probe, cfg

    @property
    def n_id(self) -> int:
        return len(self.prototypes)

    @classmethod
    def build(cls, ZS_TR, ZU_TR, A_TR, Y_TR, FIT, preserve: Sequence[str], match: Sequence[str], any_cols: Sequence[str],
              cfg: PrivacyConfig, device="cpu") -> "IdentityModel":
        VAL = ~FIT
        n_id = int(Y_TR.max()) + 1
        M_IDX = [list(preserve).index(a) for a in match]
        PROTOTYPES = torch.stack([F.normalize(ZS_TR[torch.as_tensor(FIT & (Y_TR == c))].mean(0), dim=0) for c in range(n_id)])

        def identity_attrs(c):
            row = A_TR[FIT & (Y_TR == c)][:, M_IDX].mean(0) > 0.5
            for col in any_cols:
                if col in match:
                    row[list(match).index(col)] = A_TR[Y_TR == c, list(preserve).index(col)].max() == 1
            return row
        PROTO_ATTRS = np.stack([identity_attrs(c) for c in range(n_id)]).astype(np.int64).reshape(n_id, len(M_IDX))
        match_probe = None
        if M_IDX:
            pw = pos_weight_for(A_TR[FIT][:, M_IDX], cfg.max_pos_weight, device)
            match_probe = TorchLinearProbe(len(M_IDX), multilabel=True, pos_weight=pw, device=device).fit(ZU_TR[FIT], A_TR[FIT][:, M_IDX])
        model = cls(PROTOTYPES, PROTO_ATTRS, None, 0.0, 0.0, M_IDX, match_probe, cfg)
        _resid = []
        for c in range(n_id):
            _, mem = model.resolve_group(PROTO_ATTRS[c])
            _resid.append(PROTOTYPES[c] - PROTOTYPES[torch.as_tensor(mem)].mean(0))
        _R = torch.stack(_resid).double()
        _COV = _R.t() @ _R / max(1, n_id - 1)
        _COV += (1e-3 * _COV.diagonal().mean() + 1e-8) * torch.eye(_COV.shape[0], dtype=torch.float64)
        model.id_chol = torch.linalg.cholesky(_COV).float()
        _S_PP = PROTOTYPES @ PROTOTYPES.t()
        _S_PP.fill_diagonal_(-1.0)
        model.train_sim_limit = float(np.quantile(_S_PP.max(1).values.numpy(), cfg.memorisation_quantile))
        _zs_val, _y_val = ZS_TR[torch.as_tensor(VAL)], Y_TR[VAL]
        _S_vp = (_zs_val @ PROTOTYPES.t()).numpy()
        _other = np.arange(n_id)[None, :] != _y_val[:, None]
        _same_grp = (PROTO_ATTRS[_y_val][:, None, :] == PROTO_ATTRS[None, :, :]).all(-1)
        _vals = _S_vp[_other & _same_grp] if (_other & _same_grp).any() else _S_vp[_other]
        model.source_sim_limit = float(np.quantile(_vals, cfg.source_sim_quantile))
        return model

    def resolve_group(self, attr_row, exclude_id: int = -1, match: bool = True):
        """Training identities sharing the source's attributes; drops the last attribute(s) if the group is too small."""
        for level in (range(len(self.match_idx), -1, -1) if match else [0]):
            mask = (self.proto_attrs[:, :level] == np.asarray(attr_row)[:level]).all(1)
            if exclude_id >= 0:
                mask[exclude_id] = False
            members = np.where(mask)[0]
            if len(members) >= self.cfg.min_group_size or level == 0:
                return level, members

    def match_attrs_for(self, z_u, src_attrs=None) -> np.ndarray:
        """Attributes the new identity must share: the known labels if given, otherwise predicted from Z_utility."""
        if src_attrs is not None:
            return np.asarray(src_attrs)[:, self.match_idx].astype(np.int64)
        if self.match_probe is None:
            return np.zeros((len(z_u), 0), dtype=np.int64)
        return self.match_probe.predict(z_u)

    def transform(self, z_s, z_u, noise_std=None, style_noise_std=None, replace_identity=True, exclude=None, seed=0,
                  match_attributes=True, return_info=False, src_attrs=None):
        """The notebooks' ``privacy_transform`` (``exclude``: per-row identity class of the source when anonymising TRAINING people)."""
        cfg = self.cfg
        noise_std = cfg.privacy_noise_std if noise_std is None else noise_std
        style_noise_std = cfg.style_noise_std if style_noise_std is None else style_noise_std
        rng = np.random.default_rng(seed)
        gen = torch.Generator().manual_seed(int(seed))
        z_s, z_u = z_s.float().cpu(), z_u.float().cpu()
        n = len(z_s)
        info = {"guard_ok": np.ones(n, dtype=bool), "sim_to_source": np.full(n, np.nan), "max_sim_to_train": np.full(n, np.nan),
                "nearest_train_id": np.full(n, -1, dtype=np.int64), "group_level": np.zeros(n, dtype=np.int64), "group_size": np.zeros(n, dtype=np.int64)}
        if replace_identity:
            attrs = self.match_attrs_for(z_u, src_attrs)
            out = torch.empty_like(z_s)
            for i in range(n):
                ex = int(exclude[i]) if exclude is not None else -1
                level, members = self.resolve_group(attrs[i], ex, match=match_attributes)
                mu = self.prototypes[torch.as_tensor(members)].mean(0)
                eps = torch.randn(cfg.surrogate_candidates, mu.shape[0], generator=gen)
                extra = torch.randn(cfg.surrogate_candidates, mu.shape[0], generator=gen)
                cand = F.normalize(mu + cfg.surrogate_spread * eps @ self.id_chol.t() + cfg.sens_noise_std * extra, dim=1)
                s_src = cand @ z_s[i]
                s_tr, nearest = (cand @ self.prototypes.t()).max(1)
                ok = torch.nonzero((s_src <= self.source_sim_limit) & (s_tr <= self.train_sim_limit)).flatten()
                if len(ok):
                    j = int(ok[int(rng.integers(len(ok)))])
                else:   # nothing passed both guards: take the candidate that violates them least
                    j = int(torch.maximum(s_src - self.source_sim_limit, s_tr - self.train_sim_limit).argmin())
                out[i] = cand[j]
                info["guard_ok"][i] = len(ok) > 0
                info["sim_to_source"][i] = float(s_src[j])
                info["max_sim_to_train"][i] = float(s_tr[j])
                info["nearest_train_id"][i] = int(nearest[j])
                info["group_level"][i], info["group_size"][i] = level, len(members)
            z_s = out
        z_u = add_utility_noise(z_u, noise_std, style_noise_std, cfg.attr_dim, gen)
        return (z_s, z_u, info) if return_info else (z_s, z_u)

    def state(self) -> dict:
        st = {"prototypes": self.prototypes, "proto_attrs": torch.as_tensor(self.proto_attrs), "id_chol": self.id_chol,
              "train_sim_limit": torch.tensor(self.train_sim_limit, dtype=torch.float64),
              "source_sim_limit": torch.tensor(self.source_sim_limit, dtype=torch.float64), "match_idx": torch.as_tensor(self.match_idx, dtype=torch.long)}
        if self.match_probe is not None:
            st["match_probe"] = self.match_probe.state()
        return st

    @classmethod
    def from_state(cls, st: dict, cfg: PrivacyConfig, device="cpu") -> "IdentityModel":
        probe = TorchLinearProbe.from_state(st["match_probe"], device) if "match_probe" in st else None
        return cls(st["prototypes"], st["proto_attrs"].numpy(), st["id_chol"], float(st["train_sim_limit"]), float(st["source_sim_limit"]),
                   st["match_idx"].tolist(), probe, cfg)


# ================================================================================================ notebook checkpoint import
def _restricted_load(path: str):
    """torch.load(weights_only=True), additionally allowing plain numpy arrays (the CelebA notebook stored X_MU etc. as numpy)."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        core = getattr(np, "_core", None) or np.core
        allowed = [core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.float32)), type(np.dtype(np.float64)),
                   type(np.dtype(np.int64)), type(np.dtype("<U1")), type(np.dtype(np.bool_))]
        with torch.serialization.safe_globals(allowed):
            return torch.load(path, map_location="cpu", weights_only=True)


def import_notebook_splitter(path: str, expected: LatentSplitter) -> Tuple[dict, dict]:
    """Read a ``split_model.pt`` (CelebA v2) / ``split_model_v3.pt`` (ISIC) written by the notebooks and verify that its ``splitter``
    state dict fits ``expected`` (same keys and shapes). Returns (state_dict, other entries). Restricted unpickling only: tensors,
    numpy arrays and plain containers. The identity model is NOT in these files; it is rebuilt from your training data."""
    try:
        ck = _restricted_load(path)
    except Exception as e:
        raise CheckpointError(f"cannot read {path} with restricted (weights-only) unpickling: {type(e).__name__}: {e}") from e
    if not isinstance(ck, dict) or "splitter" not in ck:
        raise CheckpointError(f"{path} is not a notebook split-model checkpoint (no 'splitter' entry)")
    sd, want = ck["splitter"], expected.state_dict()
    if set(sd) != set(want):
        raise CheckpointError(f"splitter keys differ: missing {sorted(set(want) - set(sd))[:5]}, unexpected {sorted(set(sd) - set(want))[:5]}")
    bad = {k: (tuple(sd[k].shape), tuple(want[k].shape)) for k in want if tuple(sd[k].shape) != tuple(want[k].shape)}
    if bad:
        raise CheckpointError(f"splitter shapes do not match this dataset / PrivacyConfig (checkpoint vs expected): {dict(list(bad.items())[:5])}. "
                              "Input dimension, number of identities, number of preserved attributes and Z sizes must all agree.")
    return sd, {k: v for k, v in ck.items() if k != "splitter"}


# ================================================================================================ the engine used by FairSyntheticGenerator
class PrivacyEngine:
    """Fit the split model + identity model on a dataset with identities; transform, anonymise, generate from training sources."""

    def __init__(self, cfg: PrivacyConfig, encoder, decoder, preserve: Sequence[str], match: Sequence[str], any_cols: Sequence[str],
                 target_column: str, device: torch.device):
        self.cfg, self.encoder, self.decoder, self.device = cfg, encoder, decoder, device
        self.preserve, self.match, self.any_cols, self.target_column = list(preserve), list(match), list(any_cols), target_column
        self.splitter: Optional[LatentSplitter] = None
        self.identity_model: Optional[IdentityModel] = None
        self.stats: Optional[FeatureStats] = None
        self.bank: Dict[str, np.ndarray] = {}
        self.report: dict = {}

    @property
    def target_idx(self) -> Optional[int]:
        return self.preserve.index(self.target_column) if self.target_column in self.preserve else None

    # ---------------------------------------------------------------- features
    def features(self, u8: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        out_z, out_c = [], []
        for i in range(0, len(u8), self.cfg.feature_batch):
            b = u8[i:i + self.cfg.feature_batch]
            out_z.append(torch.as_tensor(self.encoder.encode(b)).float().cpu().numpy())
            out_c.append(torch.as_tensor(self.decoder.embed(b)).float().cpu().numpy())
        if not out_z:
            return np.zeros((0, self.encoder.dim), np.float32), np.zeros((0, self.decoder.embed_dim), np.float32)
        return np.concatenate(out_z).astype(np.float32), np.concatenate(out_c).astype(np.float32)

    # ---------------------------------------------------------------- fit
    def fit(self, dataset, identity_classes: np.ndarray, fit_mask: np.ndarray, u8: torch.Tensor) -> dict:
        cfg = self.cfg
        A = dataset.binary(self.preserve)
        Z_raw, CLIP = self.features(u8)
        zero = torch.as_tensor(self.decoder.zero_embedding()).float().cpu().reshape(1, -1)
        seed_everything(cfg.seed)
        self.stats = st = FeatureStats.compute(Z_raw, CLIP, fit_mask, zero)
        X_all = _to_dev(st.split_input(Z_raw, CLIP, cfg.split_input), self.device)
        C_all = _to_dev((CLIP - st.c_mu) / st.c_sd, self.device)
        Craw_all = _to_dev(CLIP, self.device)
        U_all = _to_dev(A, self.device)
        Y_all = _to_dev(identity_classes, self.device, torch.long)
        fit_i = torch.as_tensor(np.where(fit_mask)[0], device=self.device)
        val_i = torch.as_tensor(np.where(~fit_mask)[0], device=self.device)
        n_id = int(identity_classes.max()) + 1
        init = None
        if cfg.init_splitter_from:
            probe_model = LatentSplitter(X_all.shape[1], C_all.shape[1], n_id, A.shape[1], cfg.z_sens_dim, cfg.z_util_dim, cfg.attr_dim)
            init, extra = import_notebook_splitter(cfg.init_splitter_from, probe_model)
            if "PRESERVE_ATTRS" in extra and list(extra["PRESERVE_ATTRS"]) != self.preserve:
                raise CheckpointError(f"the notebook split model preserves {list(extra['PRESERVE_ATTRS'])}, this run preserves {self.preserve}")
        self.splitter, _, best, history, final, _ = train_split_model(X_all, C_all, Craw_all, U_all, Y_all, fit_i, val_i, n_id, cfg,
                                                                      self.device, self.target_idx, A[~fit_mask], _to_dev(st.c_mu, self.device),
                                                                      _to_dev(st.c_sd, self.device), init)
        ZS, ZU = self.split_latents(Z_raw, CLIP)
        seed_everything(cfg.seed + 1)
        self.identity_model = IdentityModel.build(ZS, ZU, A, identity_classes, fit_mask, self.preserve, self.match, self.any_cols, cfg, self.device)
        self.bank = {"z_raw": Z_raw, "clip": CLIP, "zs": ZS.numpy(), "zu": ZU.numpy(), "attrs": A, "id_class": identity_classes.astype(np.int64),
                     "fit": fit_mask.astype(bool)}
        sizes = [len(self.identity_model.resolve_group(self.identity_model.proto_attrs[c])[1]) for c in range(n_id)]
        self.report = {"n_images": int(len(A)), "n_identities": n_id, "n_fit": int(fit_mask.sum()), "n_val": int((~fit_mask).sum()),
                       "preserve_columns": self.preserve, "match_columns": self.match, "identity_any_columns": self.any_cols,
                       "split_model_best": best, "split_model_final_val": final, "history": history,
                       "source_sim_limit": self.identity_model.source_sim_limit, "train_sim_limit": self.identity_model.train_sim_limit,
                       "match_group_sizes": [int(min(sizes)), int(max(sizes))]}
        return self.report

    # ---------------------------------------------------------------- latent operations
    @torch.no_grad()
    def split_latents(self, z_raw, clip) -> Tuple[torch.Tensor, torch.Tensor]:
        x = _to_dev(self.stats.split_input(z_raw, clip, self.cfg.split_input), self.device)
        zs, zu = [], []
        for i in range(0, len(x), 1024):
            a, b = self.splitter.split(x[i:i + 1024])
            zs.append(a.cpu()); zu.append(b.cpu())
        if not zs:
            return torch.zeros(0, self.cfg.z_sens_dim), torch.zeros(0, self.cfg.z_util_dim)
        return torch.cat(zs), torch.cat(zu)

    @torch.no_grad()
    def to_condition(self, z_s, z_u, renorm: Optional[bool] = None) -> torch.Tensor:
        renorm = self.cfg.renorm_condition if renorm is None else renorm
        c = self.splitter.condition(_to_dev(z_s, self.device), _to_dev(z_u, self.device)).cpu() * torch.from_numpy(self.stats.c_sd) + torch.from_numpy(self.stats.c_mu)
        return F.normalize(c, dim=1) * self.stats.clip_norm if renorm else c

    def transform(self, z_s, z_u, **kw):
        if kw.get("src_attrs") is not None and self.cfg.match_source == "predicted":
            kw["src_attrs"] = None  # CelebA v2 behaviour: match attributes are always predicted from Z_utility
        return self.identity_model.transform(z_s, z_u, **kw)

    def anonymize_u8(self, u8: torch.Tensor, seed: int, samples_per_image: int = 1, exclude=None, src_attrs=None,
                     decode_seeds: Optional[Sequence[int]] = None):
        """The notebooks' ``anonymize``: images -> ``samples_per_image`` private versions each. Returns (list of uint8 tensors per sample,
        list of guard-info dicts per sample)."""
        Z_raw, CLIP = self.features(u8)
        z_s, z_u = self.split_latents(Z_raw, CLIP)
        outs, infos = [], []
        for s in range(samples_per_image):
            zs2, zu2, info = self.transform(z_s, z_u, exclude=exclude, seed=seed + 1000 * s, src_attrs=src_attrs, return_info=True)
            seeds = list(decode_seeds) if decode_seeds is not None else [seed + 1000 * s + i for i in range(len(u8))]
            outs.append(self.decoder.decode(self.to_condition(zs2, zu2), seeds))
            infos.append(info)
        return outs, infos

    def generate_from_sources(self, src: np.ndarray, seed: int):
        """Private images from TRAINING sources (what a data holder would release): exclude = the source's own identity."""
        b = self.bank
        zs, zu = torch.as_tensor(b["zs"][src]), torch.as_tensor(b["zu"][src])
        zs2, zu2, info = self.transform(zs, zu, exclude=b["id_class"][src], seed=seed, src_attrs=b["attrs"][src], return_info=True)
        images = self.decoder.decode(self.to_condition(zs2, zu2), [seed + i for i in range(len(src))])
        return images, info

    # ---------------------------------------------------------------- persistence
    def state(self) -> dict:
        return {"splitter": self.splitter.state_dict(), "stats": self.stats.state(), "identity_model": self.identity_model.state(),
                "bank": {k: torch.as_tensor(v) for k, v in self.bank.items()}}

    def load_state(self, st: dict, n_in: int, n_clip: int):
        b = {k: v.numpy() for k, v in st["bank"].items()}
        n_id, n_attr = int(b["id_class"].max()) + 1, b["attrs"].shape[1]
        sp = LatentSplitter(n_in, n_clip, n_id, n_attr, self.cfg.z_sens_dim, self.cfg.z_util_dim, self.cfg.attr_dim)
        try:
            sp.load_state_dict(st["splitter"])
        except RuntimeError as e:
            raise CheckpointError(f"split-model weights do not fit the checkpoint's own PrivacyConfig: {e}") from e
        self.splitter = sp.to(self.device).eval()
        self.stats = FeatureStats.from_state(st["stats"])
        self.identity_model = IdentityModel.from_state(st["identity_model"], self.cfg, self.device)
        self.bank = b
