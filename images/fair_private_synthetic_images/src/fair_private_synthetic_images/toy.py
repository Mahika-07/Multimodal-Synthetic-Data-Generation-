"""Tiny stand-ins for the pretrained components and a synthetic dataset WITH identities, for tests and ``--tiny`` examples.

FOR PLUMBING ONLY. These models are random or linear; the images they produce are meaningless and every metric computed with them says
nothing about the real methods. They exist so that every code path (all four modes, checkpoints, evaluation) can run on a CPU in
seconds without downloading anything.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .encoders import ConditionalDecoder, ImageEncoder


class ToyImageEncoder(ImageEncoder):
    """Frozen random features: 8x8 average pool -> fixed random projection -> tanh, concatenated with the pooled colours."""

    def __init__(self, dim: int = 48, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("W", torch.randn(192, dim - 12, generator=g) / np.sqrt(192))
        self.dim, self.seed = dim, seed

    @torch.no_grad()
    def encode(self, u8: torch.Tensor) -> torch.Tensor:
        x = u8.float() / 255
        p8 = F.adaptive_avg_pool2d(x, 8).flatten(1)
        p2 = F.adaptive_avg_pool2d(x, 2).flatten(1)
        return torch.cat([torch.tanh((p8 - 0.5) @ self.W * 3), p2], 1)

    def spec(self) -> dict:
        return {"class": "ToyImageEncoder", "dim": self.dim, "seed": self.seed}


class ToyDecoder(ConditionalDecoder):
    """'Decoder' whose embedding is a linear map of the 4x4 pooled image and whose decode is the least-squares inverse, upsampled, plus
    seeded noise. Coherent enough for end-to-end tests; not an image model."""

    def __init__(self, embed_dim: int = 32, output_resolution: int = 32, noise: float = 6.0, seed: int = 1):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("P", torch.randn(48, embed_dim, generator=g) / np.sqrt(48))
        self.register_buffer("P_inv", torch.linalg.pinv(self.P))
        self.embed_dim, self.output_resolution, self.noise, self.seed = embed_dim, output_resolution, noise, seed

    @torch.no_grad()
    def embed(self, u8: torch.Tensor) -> torch.Tensor:
        return ((F.adaptive_avg_pool2d(u8.float() / 255, 4).flatten(1) - 0.5) @ self.P) * 4

    @torch.no_grad()
    def zero_embedding(self) -> torch.Tensor:
        return self.embed(torch.zeros(1, 3, 4, 4, dtype=torch.uint8))

    @torch.no_grad()
    def decode(self, cond: torch.Tensor, seeds: Sequence[int]) -> torch.Tensor:
        cond = torch.as_tensor(cond, dtype=torch.float32)
        pooled = (cond / 4) @ self.P_inv + 0.5
        img = F.interpolate(pooled.view(-1, 3, 4, 4), size=self.output_resolution, mode="bilinear", align_corners=False) * 255
        noise = torch.stack([torch.randn(3, self.output_resolution, self.output_resolution, generator=torch.Generator().manual_seed(int(s)))
                             for s in seeds]) if len(seeds) else torch.zeros_like(img)
        return (img + self.noise * noise).round().clamp(0, 255).to(torch.uint8)

    def spec(self) -> dict:
        return {"class": "ToyDecoder", "embed_dim": self.embed_dim, "output_resolution": self.output_resolution, "seed": self.seed}


def toy_dual_stream_extractor(blocks: int = 3, sample: int = 32, seed: int = 0):
    """Tiny randomly initialised SD-VAE-like AutoencoderKL + tiny DINOv2 (needs ``diffusers`` and ``transformers``; nothing downloaded)."""
    from diffusers import AutoencoderKL
    from transformers import Dinov2Config, Dinov2Model

    from .encoders import HFDualStreamExtractor
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        vae = AutoencoderKL(in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D",) * blocks, up_block_types=("UpDecoderBlock2D",) * blocks,
                            block_out_channels=(8,) * (blocks - 1) + (16,), latent_channels=4, layers_per_block=1, norm_num_groups=4, sample_size=sample)
        dino = Dinov2Model(Dinov2Config(hidden_size=16, num_hidden_layers=1, num_attention_heads=2, image_size=sample, patch_size=8, intermediate_size=32))
    return HFDualStreamExtractor(vae=vae, dino=dino)


def make_identity_arrays(n_ids: int = 24, per_id: int = 8, res: int = 32, seed: int = 0, bias: float = 0.3) -> Tuple[np.ndarray, pd.DataFrame]:
    """Synthetic 'people': every identity has its own random colour field (the identity signal) and an identity-level binary 'tint'
    (sensitive attribute, shifts the red channel); every image independently has or lacks a bright central disk (target, correlated with
    the tint by ``bias``) and a horizontal 'stripe' (extra attribute). Returns (uint8 images (N,3,R,R), metadata)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:res, :res] / res
    disk = ((yy - .5) ** 2 + (xx - .5) ** 2) < 0.06
    imgs, rows = [], []
    for i in range(n_ids):
        tint = int(i % 2)
        base = rng.uniform(40, 150, (3, 2, 2))
        field = np.stack([np.kron(base[c], np.ones((res // 2, res // 2))) for c in range(3)])
        for k in range(per_id):
            t = int(rng.random() < 0.5 - bias / 2 + bias * tint)
            if k < 2:  # every identity gets both target values, so every cell is populated
                t = k
            stripe = int(rng.random() < 0.4)
            im = field + rng.normal(0, 8, field.shape)
            im[0] += 45 * tint
            if t:
                im[:, disk] += 70
            if stripe:
                im[:, res // 2 - 2: res // 2 + 2, :] -= 35
            imgs.append(np.clip(im, 0, 255).astype(np.uint8))
            rows.append({"file": f"id{i:03d}_{k:02d}.png", "subject": f"person_{i:03d}", "has_disk": "yes" if t else "no",
                         "tint": "red" if tint else "plain", "stripe": stripe})
    return np.stack(imgs), pd.DataFrame(rows)


def make_identity_dataset(n_ids: int = 24, per_id: int = 8, res: int = 32, seed: int = 0, bias: float = 0.3):
    """:func:`make_identity_arrays` as an in-memory :class:`~fair_synthetic_images.data.ImageDataset` (target has_disk, sensitive tint,
    attribute stripe, identity subject)."""
    from .data import ImageDataset
    imgs, meta = make_identity_arrays(n_ids, per_id, res, seed, bias)
    return ImageDataset.from_arrays(imgs, meta["has_disk"].to_numpy(), {"tint": meta["tint"].to_numpy()}, identity=meta["subject"].to_numpy(),
                                    ids=meta["file"].tolist(), attributes={"stripe": meta["stripe"].to_numpy()}, target_column="has_disk",
                                    positive_target="yes", positive_sensitive="red")
