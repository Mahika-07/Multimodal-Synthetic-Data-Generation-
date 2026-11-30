"""Conditional latent diffusion of the fairness notebook (trained from scratch on the frozen autoencoder's latents)."""
from __future__ import annotations

import copy
import os
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .config import LatentConfig
from .models import CondLatentDiffusion
from .utils import CheckpointError, autocast, logger, seed_everything


def atomic_save(obj, path: str) -> None:
    """torch.save to a temporary file, then rename: an interrupted write never leaves a truncated file behind."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_resume(path: Optional[str], fingerprint: str) -> Optional[dict]:
    """The saved state if ``path`` exists and belongs to the same run (same fingerprint), None if there is none."""
    if not path or not os.path.isfile(path):
        return None
    try:
        st = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:
        raise CheckpointError(f"cannot read the resume file {path} ({type(e).__name__}: {e}); delete it to start this stage again") from e
    if st.get("fingerprint") != fingerprint:
        raise CheckpointError(f"{path} was written by a run with different data or settings; delete it (or use another resume_dir) "
                              "to start this stage again")
    return st


# ------------------------------------------------------------------------------------------------ Stage 3
def vae_batch_for(resolution: int) -> int:
    """Images per VAE encode / decode call: 64 at 128 px (the fairness notebook), scaled by 1 / pixels (16 at 256 px, 4 at 512 px).
    VAE activations at full resolution dominate GPU memory (a 64 x 128 ch x 256 x 256 float32 map alone is 2 GB)."""
    return max(1, int(64 * (128 / resolution) ** 2))


def run_chunked(fn, x: torch.Tensor, batch: int) -> torch.Tensor:
    """``torch.cat([fn(chunk) ...])`` over chunks of ``x``; on CUDA out-of-memory the chunk size is halved and the chunk retried.
    Only for per-sample-independent ``fn`` (VAE encode / decode), so the chunk size does not change the result beyond kernel-level float noise."""
    out, i = [], 0
    while i < len(x):
        try:
            out.append(fn(x[i:i + batch]))
            i += batch
        except torch.cuda.OutOfMemoryError:
            if batch == 1:
                raise
            batch = max(1, batch // 2)
            torch.cuda.empty_cache()
            logger.warning("CUDA out of memory in the image autoencoder: retrying with %d images per call", batch)
    return torch.cat(out) if out else fn(x[:0])


@torch.no_grad()
def vae_latent_bank(extractor, u8: torch.Tensor, device: torch.device, hflip: bool, batch: Optional[int] = None) -> torch.Tensor:
    """Latents of the generation-resolution images (+ horizontally flipped copies if ``hflip``): (N, F, C, h, w), float16 on CPU."""
    batch = batch or vae_batch_for(u8.shape[-1])

    def one(u):
        x = u.to(device).float() / 255
        lat = extractor.encode_latents(x)
        if hflip:
            return torch.stack([lat, extractor.encode_latents(x.flip(3))], dim=1).half().cpu()
        return lat.unsqueeze(1).half().cpu()
    return run_chunked(one, u8, batch)


def make_scheduler(cfg: LatentConfig):
    from diffusers import DDPMScheduler
    return DDPMScheduler(num_train_timesteps=cfg.num_train_timesteps, beta_schedule="squaredcos_cap_v2", clip_sample=False)


def build_generator_model(cfg: LatentConfig, z_dim: int, latent_res: int, latent_channels: int) -> CondLatentDiffusion:
    return CondLatentDiffusion(z_dim, latent_res, latent_channels, cfg.gen_channels, cfg.gen_layers_per_block, cfg.gen_norm_groups,
                               cfg.use_sensitive_conditioning)


def train_diffusion(latents: torch.Tensor, z_cond: np.ndarray, target: np.ndarray, sensitive: np.ndarray, cfg: LatentConfig,
                    device: torch.device, seed: int, resume_path: Optional[str] = None, fingerprint: str = "",
                    _stop_after: Optional[int] = None) -> Tuple[CondLatentDiffusion, List[float]]:
    """Train the conditional latent diffusion model; returns the EMA model (eval mode) and the logged training losses.

    With ``resume_path``: the full training state (model, EMA, optimiser, warm-up, fp16 scaler, CPU / CUDA random-number states, losses)
    is saved there every ``cfg.resume_every`` steps and at the end; if the file exists, training continues after its last saved step.
    On a CPU the resumed run is bitwise identical to an uninterrupted one (tested); on a GPU nondeterministic kernels can differ slightly.
    ``_stop_after`` simulates a crash after that many steps (tests only)."""
    sched = make_scheduler(cfg)
    n, _, c, h, w = latents.shape
    seed_everything(seed)  # seed BEFORE creating the model
    model = build_generator_model(cfg, z_cond.shape[1], h, c).to(device)
    seed_everything(seed + 7919)  # training noise independent of the architecture's RNG use
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.gen_lr, weight_decay=0.0)
    warm = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1.0, (step + 1) / max(cfg.gen_warmup, 1)))
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    z_all = torch.as_tensor(z_cond, dtype=torch.float32, device=device)
    y_all = torch.as_tensor(target, dtype=torch.long, device=device)
    s_all = torch.as_tensor(sensitive, dtype=torch.long, device=device)
    lat_all = latents.to(device)
    n_flip = lat_all.shape[1]
    losses: List[float] = []
    start = 0
    st = load_resume(resume_path, fingerprint)
    if st is not None:
        model.load_state_dict(st["model"]); ema.load_state_dict(st["ema"]); opt.load_state_dict(st["opt"]); warm.load_state_dict(st["warm"])
        scaler.load_state_dict(st["scaler"])
        torch.set_rng_state(st["rng_cpu"])
        if device.type == "cuda" and st.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(st["rng_cuda"], device)
        start, losses = int(st["step"]), list(st["losses"])
        logger.info("diffusion: resuming from step %d/%d (%s)", start, cfg.gen_steps, resume_path)

    def save(step_done: int):
        atomic_save({"fingerprint": fingerprint, "step": step_done, "model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                     "warm": warm.state_dict(), "scaler": scaler.state_dict(), "rng_cpu": torch.get_rng_state(),
                     "rng_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None, "losses": losses}, resume_path)
    model.train()
    for step in range(start, cfg.gen_steps):
        idx = torch.randint(0, n, (cfg.gen_batch,), device=device)
        flip = torch.randint(0, n_flip, (cfg.gen_batch,), device=device)
        x0 = lat_all[idx, flip].float()
        noise = torch.randn_like(x0)
        t = torch.randint(0, sched.config.num_train_timesteps, (cfg.gen_batch,), device=device)
        x_t = sched.add_noise(x0, noise, t)
        drop = torch.rand(cfg.gen_batch, device=device) < cfg.cfg_drop
        with autocast(device, use_amp):
            pred = model(x_t, t, z_all[idx], y_all[idx], s_all[idx], drop)
        loss = F.mse_loss(pred.float(), noise)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gen_grad_clip)
        scaler.step(opt)
        scaler.update()
        warm.step()
        decay = min(cfg.ema_decay, (1 + step) / (10 + step))
        with torch.no_grad():
            for p_ema, p in zip(ema.parameters(), model.parameters()):
                p_ema.lerp_(p, 1 - decay)
        if step % cfg.log_every == 0 or step + 1 == cfg.gen_steps:
            losses.append(loss.item())
            logger.info("diffusion step %d/%d loss=%.4f", step + 1, cfg.gen_steps, losses[-1])
        if resume_path and ((step + 1) % cfg.resume_every == 0 or step + 1 == cfg.gen_steps):
            save(step + 1)
        if _stop_after is not None and step + 1 >= _stop_after:
            raise KeyboardInterrupt(f"simulated interruption after step {step + 1}")
    return ema, losses


@torch.no_grad()
def diffusion_noise_loss(model: CondLatentDiffusion, sched, latents: torch.Tensor, z: np.ndarray, target: np.ndarray, sensitive: np.ndarray,
                         device: torch.device, amp: bool, seed: int = 0, max_n: int = 512) -> float:
    """Noise-prediction MSE on fixed (image, t, noise) triples of held-out latents (validation diagnostic)."""
    g = torch.Generator().manual_seed(seed)
    n = min(max_n, len(latents))
    idx = torch.randperm(len(latents), generator=g)[:n]
    x0 = latents[idx, 0].float().to(device)
    noise = torch.randn(x0.shape, generator=g).to(device)
    T = sched.config.num_train_timesteps
    t = ((torch.arange(n) % 10) * (T // 10) + T // 20).long().to(device)
    x_t = sched.add_noise(x0, noise, t)
    i = idx.numpy()
    zz = torch.as_tensor(z[i], dtype=torch.float32, device=device)
    yy = torch.as_tensor(target[i], dtype=torch.long, device=device)
    ss = torch.as_tensor(sensitive[i], dtype=torch.long, device=device)
    model.eval()
    with autocast(device, amp):
        pred = model(x_t, t, zz, yy, ss, torch.zeros(n, dtype=torch.bool, device=device))
    return F.mse_loss(pred.float(), noise).item()
