"""Fairness mechanism (Variant D): the encoder trained with
    L = w_sem * L_rec,sem + w_lat * L_rec,lat + lam_util * BCE(target | z) + lam_fair * cMMD(z) + lam_eo * soft-EO(head(z))
following the fairness notebook's procedure. With lam_fair = lam_eo = 0 the same function trains the notebook's unregularised
reference encoder (variant A), which (i) fixes the MMD protocol and (ii) is the encoder of mode "none".

Documented deviations (generality only, the objective is unchanged): effective batch = min(enc_batch, N) for tiny datasets; the
gradient-reversal adversary (variant C) is not instantiated (lambda_adv = 0 in Variant D, see ``LatentConfig.notebook_rng_compat``).
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .config import LatentConfig
from .losses import MMDProtocol, conditional_mmd_loss, soft_eo_penalty
from .models import FairEncoder
from .utils import logger, seed_everything


# ------------------------------------------------------------------------------------------------ Stage 2
def _sample_cell(idx: torch.Tensor, k: int, device) -> torch.Tensor:
    """k indices from one cell WITHOUT replacement (with replacement only if the cell has fewer than k)."""
    if len(idx) >= k:
        return idx[torch.randperm(len(idx), device=device)[:k]]
    return idx[torch.randint(0, len(idx), (k,), device=device)]


def train_fair_encoder(X: torch.Tensor, target: np.ndarray, sensitive: np.ndarray, cfg: LatentConfig, semantic_dim: int,
                       lam_fair: float, lam_eo: float, protocol: Optional[MMDProtocol], seed: int, device: torch.device) -> FairEncoder:
    """Train one encoder. ``X``: standardised frozen features (N, D) on ``device``.

    With lam_fair = lam_eo = 0 this is the *reference* encoder (the notebook's variant A): the estimation batch is still built and passed
    through the network so that the training procedure (and BatchNorm statistics) is identical for every setting; only the loss weights differ.
    """
    if lam_fair > 0 and protocol is None:
        raise ValueError("lam_fair > 0 needs an MMDProtocol (fix it from the reference encoder first)")
    seed_everything(seed)  # seed BEFORE model creation -> reference and fair encoders start from identical weights
    n = len(X)
    model = FairEncoder(X.shape[1], cfg.emb_dim, cfg.enc_hidden, cfg.dec_hidden).to(device)
    if cfg.notebook_rng_compat:  # burn the random numbers the notebook's (unused here) adversary initialisation consumed
        torch.nn.Sequential(torch.nn.Linear(cfg.emb_dim + 1, 128), torch.nn.LeakyReLU(0.2), torch.nn.Linear(128, 1))
    opt = torch.optim.Adam(model.parameters(), lr=cfg.enc_lr, weight_decay=cfg.enc_weight_decay)
    y_t = torch.as_tensor(target, dtype=torch.float32, device=device)
    s_t = torch.as_tensor(sensitive, dtype=torch.long, device=device)
    grp = torch.as_tensor(2 * np.asarray(target) + np.asarray(sensitive), dtype=torch.long, device=device)
    grp_idx = [torch.nonzero(grp == g).squeeze(1) for g in range(4)]
    batch = max(2, min(cfg.enc_batch, n))
    for epoch in range(cfg.enc_epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        sums, nb = np.zeros(5), 0
        for i in range(0, n - batch + 1, batch):
            idx = perm[i:i + batch]
            fidx = torch.cat([_sample_cell(g, cfg.fair_per_group, device) for g in grp_idx if len(g)])   # empty cells only without a sensitive attribute (mode none)
            z_all, logit_all = model(torch.cat([X[idx], X[fidx]]))  # one pass: BatchNorm sees both
            z, logit = z_all[:len(idx)], logit_all[:len(idx)]
            z_f, logit_f = z_all[len(idx):], logit_all[len(idx):]
            y_f, s_f = y_t[fidx].long(), s_t[fidx]
            l_fair = conditional_mmd_loss(z_f, y_f, s_f, protocol) if protocol is not None else z_f.sum() * 0.0
            l_eo = soft_eo_penalty(torch.sigmoid(logit_f), y_f, s_f)
            l_tgt = F.binary_cross_entropy_with_logits(logit, y_t[idx])
            x_hat = model.reconstruct(z, s_t[idx])
            r_sem = F.mse_loss(x_hat[:, :semantic_dim], X[idx, :semantic_dim])
            r_lat = F.mse_loss(x_hat[:, semantic_dim:], X[idx, semantic_dim:])
            l_recon = cfg.recon_semantic_weight * r_sem + cfg.recon_latent_weight * r_lat
            loss = l_recon + cfg.utility_weight * l_tgt + lam_fair * l_fair + lam_eo * l_eo
            opt.zero_grad()
            loss.backward()
            opt.step()
            sums += [l_tgt.item(), r_sem.item(), r_lat.item(), l_fair.item(), l_eo.item()]
            nb += 1
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == cfg.enc_epochs:
            t, rs, rl, m, e = sums / max(nb, 1)
            logger.info("encoder(lam_fair=%g, lam_eo=%g) epoch %d/%d target=%.4f recon_sem=%.4f recon_lat=%.4f cMMD=%s soft-EO=%.4f",
                        lam_fair, lam_eo, epoch + 1, cfg.enc_epochs, t, rs, rl, "n/a" if protocol is None else f"{m:.4f}", e)
    return model.eval()


@torch.no_grad()
def encode(model: FairEncoder, X: torch.Tensor, batch: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    """(z, P(target=1)) in eval mode."""
    zs, ps = [], []
    for i in range(0, len(X), batch):
        z, logit = model(X[i:i + batch])
        zs.append(z.cpu())
        ps.append(torch.sigmoid(logit).cpu())
    return torch.cat(zs).numpy(), torch.cat(ps).numpy()
