"""Training loops.

* :func:`train_fair_vae` -- the original's ``train_fair_vae`` with the global CONFIG replaced by explicit configs and a
  *separate* validation set (the original's k-fold runner passed the test fold as validation; that leakage is removed).
* :func:`train_fair_copula` -- the same loop (loader, fairness schedule, loss weights, early-stopping rule, history
  keys) for the factor Gaussian copula backend.
* :func:`fairness_activity` -- how much of the configured fairness strength was in force in the selected checkpoint.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from .config import SynthConfig
from .fairness.losses import (
    AdaptiveFairnessScheduler,
    conditional_mmd_loss,
    grad_reverse,
    hsic_loss,
    latent_consistency_loss,
)
from .losses import ReconLoss, target_loss_fn
from .models.copula import CopulaMarginals, GaussianCopulaFairModel, TargetMarginal
from .models.vae import FairVAE
from .utils import get_logger, seed_everything

log = get_logger("training")

LOG_EVERY = 25  # epochs between DEBUG loss lines (the first and the last epoch are always logged)


def _log_epoch(epoch: int, n_epochs: int) -> bool:
    """Whether this epoch gets a DEBUG loss line (checked before any extra work, so INFO runs pay nothing)."""
    return (epoch % LOG_EVERY == 0 or epoch == n_epochs - 1) and log.isEnabledFor(10)  # 10 = logging.DEBUG


def _add(parts: dict, **terms) -> None:
    for k, v in terms.items():
        parts[k] = parts.get(k, 0.0) + float(v.detach())


def _components(parts: dict, nb: int, fw: dict | None) -> str:
    """``recon 0.41, target 0.32, ...`` (batch means of the unweighted terms) plus the fairness weights in use."""
    txt = ", ".join(f"{k} {v / max(nb, 1):.4g}" for k, v in parts.items())
    if fw is not None:
        txt += " (fairness weights " + ", ".join(f"{k} {v:.3g}" for k, v in fw.items()) + ")"
    return txt


def make_loader(x, y, s, batch_size: int, seed: int, target_type: str = "classification") -> DataLoader:
    """Mini-batches drawn with a (target-bucket x sensitive-group)-stratified WeightedRandomSampler so
    small minority subgroups are not drowned out."""
    dataset = TensorDataset(
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32 if target_type == "regression" else torch.long),
        torch.tensor(s, dtype=torch.long),
    )
    if target_type == "regression":
        try:
            yy = pd.qcut(pd.Series(y), q=min(5, max(2, len(np.unique(y)))), duplicates="drop").astype(str)
        except Exception:
            yy = pd.Series(np.zeros(len(y), dtype=int)).astype(str)
    else:
        yy = pd.Series(y).astype(str)
    strata = yy + "_" + pd.Series(s).astype(str)
    counts = strata.value_counts()
    # copy=True: a writable array (pandas copy-on-write can return a read-only view, which torch warns about)
    weights = strata.map(lambda v: 1.0 / counts[v]).to_numpy(dtype=np.float64, copy=True)
    sampler = WeightedRandomSampler(
        weights, len(weights), replacement=True, generator=torch.Generator().manual_seed(seed)
    )
    return DataLoader(dataset, batch_size=max(1, min(batch_size, len(dataset))), sampler=sampler, drop_last=False)


def fairness_weights_active(cfg: SynthConfig) -> bool:
    """True if the fairness losses are enabled with a non-zero strength and weight."""
    f = cfg.fairness
    return bool(f.enabled and f.strength > 0 and (f.w_adv or f.w_mmd or f.w_hsic))


ACTIVE_SHARE_INACTIVE = 0.05  # below this share of full strength the losses are reported as inactive
ACTIVE_SHARE_FULL = 0.95  # at or above this share they are reported as fully active


def fairness_activity(history: dict, cfg: SynthConfig) -> dict:
    """Share of the configured adversary / MMD / HSIC weights that was in force in the SELECTED checkpoint.

    ``share`` is the minimum over the three terms of (weight at the best epoch) / (full weight). ``status``:
    ``"off"`` (losses disabled or strength 0), ``"inactive"`` (share < 5 %), ``"partial"`` or ``"full"`` (>= 95 %)."""
    f = cfg.fairness
    if not fairness_weights_active(cfg):
        return {"status": "off", "share": None, "best_epoch": (history or {}).get("best_epoch")}
    fw = (history or {}).get("fairness_weights_at_best") or {}
    full = {"adv": f.w_adv * f.strength, "mmd": f.w_mmd * f.strength, "hsic": f.w_hsic * f.strength}
    shares = [float(fw.get(k, 0.0)) / v for k, v in full.items() if v > 0]
    share = min(shares) if shares else 0.0
    status = "inactive" if share < ACTIVE_SHARE_INACTIVE else "full" if share >= ACTIVE_SHARE_FULL else "partial"
    return {
        "status": status,
        "share": share,
        "best_epoch": (history or {}).get("best_epoch"),
        "weights_at_best": dict(fw),
        "full_weights": full,
    }


def _early_stopping_start(cfg: SynthConfig, warmup: int) -> int:
    """Epoch from which checkpoints may be selected ("auto" = epoch at which the fairness weights reach full strength;
    computed from the schedule even when fairness is off, so paired none/fairness runs share one rule)."""
    t, f = cfg.training, cfg.fairness
    es = t.early_stopping_start_epoch
    start = (warmup + f.ramp_epochs) if es == "auto" else int(es or 0)
    if start >= t.epochs:
        from .exceptions import ConfigError

        raise ConfigError(
            f"training.early_stopping_start_epoch={start} >= effective epochs {t.epochs} "
            "(after size tiering); lower it or set training.epochs"
        )
    return start


def _scheduler(cfg: SynthConfig):
    f, t = cfg.fairness, cfg.training
    warmup = f.warmup if f.warmup is not None else min(10, t.epochs // 4)
    sched = (
        AdaptiveFairnessScheduler(
            warmup=warmup,
            ramp_epochs=f.ramp_epochs,
            max_adv=f.w_adv * f.strength,
            max_mmd=f.w_mmd * f.strength,
            max_hsic=f.w_hsic * f.strength,
        )
        if fairness_weights_active(cfg)
        else None
    )
    return sched, warmup


def train_fair_vae(x_train, y_train, s_train, x_val, y_val, s_val, prep, cfg: SynthConfig, seed: int, device):
    """Train the FairVAE. Returns ``(model, history)``.

    * ``cfg.fairness.enabled`` False -> the adversarial / MMD / HSIC terms are not even computed and the
      sensitive head ``s_head`` receives no gradient (it stays at its initial weights).
    * ``x_val is None`` -> no early stopping; the final-epoch model is returned.
    """
    seed_everything(seed)
    m, t, f = cfg.model, cfg.training, cfg.fairness
    model = FairVAE(
        prep.input_dim,
        m.latent_dim,
        prep.y_output_dim,
        prep.n_sensitive,
        m.hidden_dim,
        m.dropout,
        prep.target_type,
        m.use_causal_scm,
        m.decoder_conditions_on_s,
    ).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=t.lr, weight_decay=t.weight_decay)
    fair_on = fairness_weights_active(cfg)
    scheduler, warmup = _scheduler(cfg)

    loader = make_loader(x_train, y_train, s_train, t.batch_size, seed, prep.target_type)
    recon_fn = ReconLoss(prep, device)
    y_weights = None
    if prep.target_type == "classification":
        counts = torch.bincount(torch.tensor(y_train, dtype=torch.long), minlength=prep.y_output_dim).float().to(device)
        y_weights = counts.sum() / torch.clamp(counts, min=1)
        y_weights = y_weights / y_weights.mean().clamp_min(1e-8)

    use_amp = bool(t.mixed_precision and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    have_val = x_val is not None and len(x_val) > 0
    if have_val:
        xv = torch.tensor(x_val, dtype=torch.float32, device=device)
        yv = torch.tensor(y_val, dtype=torch.float32 if prep.target_type == "regression" else torch.long, device=device)
        sv = torch.tensor(s_val, dtype=torch.long, device=device)

    best_val, best_state, patience_ctr, stopped = float("inf"), None, 0, None
    start = _early_stopping_start(cfg, warmup)
    best_epoch, best_fw = None, None
    hist = {
        "train_loss": [],
        "val_loss": [],
        "fairness_active": fair_on,
        "fairness_weights_last": None,
        "fairness_terms_computed": 0,
    }
    t0 = time.time()
    for epoch in range(t.epochs):
        model.train()
        fw = scheduler.weights(epoch, t.epochs) if fair_on else {"adv": 0.0, "mmd": 0.0, "hsic": 0.0}
        alpha = min(t.max_alpha, (epoch + 1) / max(t.epochs // 2, 1) * t.max_alpha)
        ep_loss, nb = 0.0, 0
        track, parts = _log_epoch(epoch, t.epochs), {}
        for xb, yb, sb in loader:
            xb, yb, sb = xb.to(device), yb.to(device), sb.to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, enabled=use_amp):
                recon, y_logits, s_logits, mu, logvar, z = model(xb, alpha=alpha, y=yb, s=sb)
                rec = recon_fn(recon, xb)
                tgt = target_loss_fn(y_logits, yb, prep.target_type, y_weights)
                cons = latent_consistency_loss(z, mu)
                kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
                loss = t.w_recon * rec + t.w_clf * tgt + t.w_consistency * cons + t.w_kl * kl
                if track:
                    _add(parts, recon=rec, target=tgt, KL=kl, consistency=cons)
                if fair_on:
                    hist["fairness_terms_computed"] += 1
                    adv = F.cross_entropy(s_logits, sb.long())
                    mmd = conditional_mmd_loss(
                        mu, sb.long(), yb, prep.target_type, legacy_bandwidth=f.legacy_mmd_bandwidth
                    )
                    hs = hsic_loss(mu, sb.long())
                    loss = loss + (fw["adv"] * adv + fw["mmd"] * mmd + fw["hsic"] * hs)
                    if track:
                        _add(parts, adversary=adv, MMD=mmd, HSIC=hs)
                if model.use_causal_scm:
                    dag = model.scm.dag_penalty()
                    loss = loss + t.w_scm * dag
                    if track:
                        _add(parts, DAG=dag)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            ep_loss += float(loss.detach())
            nb += 1
        hist["train_loss"].append(ep_loss / max(nb, 1))
        hist["fairness_weights_last"] = fw

        if have_val:
            model.eval()
            with torch.no_grad():
                recon, y_logits, _, _, _, _ = model(xv, alpha=0.0, y=yv, s=sv)
                val_loss = float(
                    (recon_fn(recon, xv) + t.w_clf * target_loss_fn(y_logits, yv, prep.target_type)).item()
                )
            hist["val_loss"].append(val_loss)
        if track:
            log.debug("VAE epoch %d/%d: train loss %.4g%s; %s", epoch + 1, t.epochs, hist["train_loss"][-1],
                      f", validation loss {hist['val_loss'][-1]:.4g}" if have_val else "",
                      _components(parts, nb, fw if fair_on else None))  # fmt: skip
        if have_val:
            if epoch < start:  # opt-in: no checkpoint selection before this epoch
                continue
            if val_loss < best_val:
                best_val, patience_ctr = val_loss, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_epoch, best_fw = epoch, dict(fw)
            else:
                patience_ctr += 1
            if patience_ctr >= t.patience:
                stopped = epoch
                log.debug("early stopping after epoch %d: no improvement for %d epochs (best validation loss %.4g "
                          "at epoch %s)", epoch + 1, t.patience, best_val, best_epoch + 1)  # fmt: skip
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    if best_state is None:
        best_epoch, best_fw = epoch, hist["fairness_weights_last"]
    hist.update(best_epoch=best_epoch, fairness_weights_at_best=best_fw, early_stopping_start_epoch=start)
    hist.update(
        epochs_run=epoch + 1,
        early_stopped_at=stopped,
        best_val_loss=None if best_val == float("inf") else best_val,
        seconds=time.time() - t0,
    )
    hist["fairness_activity"] = fairness_activity(hist, cfg)
    return model, hist


def train_fair_copula(
    x_train, y_train, s_train, x_val, y_val, s_val, prep, cfg: SynthConfig, seed: int, has_target: bool = True
):
    """Fit the factor Gaussian copula and fine-tune it with the fairness losses. Returns ``(model, history)``.

    Mirrors :func:`train_fair_vae`: same stratified loader, fairness schedule and loss weights, gradient-reversal
    ramp, early-stopping rule and history keys. Reconstruction is the MSE over all copula coordinates in normal-score
    space; the target loss (``w_clf``) is the MSE of the target coordinate. Runs on the CPU (the model is linear and
    its marginals are numpy step functions)."""
    seed_everything(seed)
    m, t, f = cfg.model, cfg.training, cfg.fairness
    ttype = prep.target_type
    y_num = np.asarray(y_train, dtype=float)
    # categories are ordered by mean target only when that mean is meaningful (binary label or regression)
    y_order = y_num if has_target and (ttype == "regression" or prep.y_output_dim == 2) else None
    marg = CopulaMarginals(prep, seed, smooth=m.copula_smooth_marginals).fit(x_train, y_order)
    tmarg = TargetMarginal(y_train, ttype, prep.y_output_dim, seed) if has_target else None
    model = GaussianCopulaFairModel(
        marg, tmarg, prep.n_sensitive, m.decoder_conditions_on_s, n_factors=m.copula_factors, seed=seed
    )
    U = model.to_U(x_train, y_train if has_target else None)
    model.init_from_copula(U)

    fair_on = fairness_weights_active(cfg)
    scheduler, warmup = _scheduler(cfg)
    # strata / MMD buckets use the real target (classes or standardised values), as for the VAE
    loader = make_loader(U.astype(np.float32), y_train, s_train, t.batch_size, seed, ttype)
    optimizer = optim.AdamW(model.parameters(), lr=t.lr, weight_decay=t.weight_decay)
    have_val = x_val is not None and len(x_val) > 0
    if have_val:
        Uv = torch.tensor(model.to_U(x_val, y_val if has_target else None, randomize=False), dtype=torch.float32)
        sv = torch.tensor(s_val, dtype=torch.long)

    def target_term(z, U_batch):
        return F.mse_loss(model.y_head.u(z), U_batch[:, -1]) if has_target else torch.zeros((), dtype=z.dtype)

    start = _early_stopping_start(cfg, warmup)
    best_val, best_state, patience_ctr, stopped, best_epoch, best_fw = float("inf"), None, 0, None, None, None
    hist = {
        "train_loss": [],
        "val_loss": [],
        "fairness_active": fair_on,
        "fairness_weights_last": None,
        "fairness_terms_computed": 0,
        "backend": "copula",
        "copula_dim": model.d,
        "latent_dim": model.k,
        "factor_variance_explained": model.factor_variance_explained,
        "copula_correlation_shrinkage": model.copula_correlation_shrinkage,
    }
    t0 = time.time()
    epoch = -1
    for epoch in range(t.epochs):
        model.train()
        fw = scheduler.weights(epoch, t.epochs) if fair_on else {"adv": 0.0, "mmd": 0.0, "hsic": 0.0}
        alpha = min(t.max_alpha, (epoch + 1) / max(t.epochs // 2, 1) * t.max_alpha)
        ep_loss, nb = 0.0, 0
        track, parts = _log_epoch(epoch, t.epochs), {}
        for ub, yb, sb in loader:
            optimizer.zero_grad()
            z = model.encode_u(ub)
            # deterministic encoder (mu = z, logvar = 0): the VAE's consistency term is identically 0 and its KL term
            # reduces to a mild L2 penalty on z
            rec = F.mse_loss(model.decode_u(z, sb), ub)
            tgt = target_term(z, ub)
            size = torch.mean(z.pow(2))
            loss = t.w_recon * rec + t.w_clf * tgt + t.w_kl * 0.5 * size
            if track:
                _add(parts, recon=rec, **({"target": tgt} if has_target else {}), latent_size=size)
            if fair_on:
                hist["fairness_terms_computed"] += 1
                u_t = ub[:, -1] if has_target else None
                s_logits = model.s_head(grad_reverse(model.adversary_input(z, u_t), alpha))
                adv = F.cross_entropy(s_logits, sb.long())
                mmd = conditional_mmd_loss(z, sb.long(), yb, ttype, legacy_bandwidth=f.legacy_mmd_bandwidth)
                hs = hsic_loss(z, sb.long())
                loss = loss + (fw["adv"] * adv + fw["mmd"] * mmd + fw["hsic"] * hs)
                if track:
                    _add(parts, adversary=adv, MMD=mmd, HSIC=hs)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            ep_loss += float(loss.detach())
            nb += 1
        hist["train_loss"].append(ep_loss / max(nb, 1))
        hist["fairness_weights_last"] = fw
        if have_val:
            model.eval()
            with torch.no_grad():
                zv = model.encode_u(Uv)
                val_loss = float(F.mse_loss(model.decode_u(zv, sv), Uv) + t.w_clf * target_term(zv, Uv))
            hist["val_loss"].append(val_loss)
        if track:
            log.debug("copula epoch %d/%d: train loss %.4g%s; %s", epoch + 1, t.epochs, hist["train_loss"][-1],
                      f", validation loss {hist['val_loss'][-1]:.4g}" if have_val else "",
                      _components(parts, nb, fw if fair_on else None))  # fmt: skip
        if have_val:
            if epoch < start:
                continue
            if val_loss < best_val:
                best_val, patience_ctr = val_loss, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best_epoch, best_fw = epoch, dict(fw)
            else:
                patience_ctr += 1
            if patience_ctr >= t.patience:
                stopped = epoch
                log.debug("early stopping after epoch %d: no improvement for %d epochs (best validation loss %.4g "
                          "at epoch %s)", epoch + 1, t.patience, best_val, best_epoch + 1)  # fmt: skip
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch, best_fw = epoch, hist["fairness_weights_last"]
    model.finalize(U, s_train)
    hist.update(
        best_epoch=best_epoch,
        fairness_weights_at_best=best_fw,
        early_stopping_start_epoch=start,
        epochs_run=epoch + 1,
        early_stopped_at=stopped,
        best_val_loss=None if best_val == float("inf") else best_val,
        seconds=time.time() - t0,
    )
    hist["fairness_activity"] = fairness_activity(hist, cfg)
    return model, hist
