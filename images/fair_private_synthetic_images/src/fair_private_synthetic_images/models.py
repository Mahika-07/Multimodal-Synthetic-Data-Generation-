"""Trainable models of the two research pipelines (frozen encoders / decoders live in ``encoders.py``).

Fairness notebook:  FairEncoder, CondLatentDiffusion.
Privacy notebooks:  mlp, CosFaceHead, LatentSplitter, Adversaries (identical layers in the CelebA v2 and ISIC v3 notebooks; only the input
                    and Z_utility sizes differ, which are constructor arguments here instead of notebook globals).
``diffusers`` is imported lazily inside CondLatentDiffusion, so importing this module needs neither diffusers nor network access.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

NULL = 2  # index of the "dropped" token for y and s in the generator's condition embeddings


# ------------------------------------------------------------------------------------------------ Stage 2: fair encoder
class FairEncoder(nn.Module):
    """Encoder z = bridge(x), target head on z, and a decoder reconstructing x from (z, s).

    Same layers as the notebook's ``FairEncoder``. The notebook also created a gradient-reversal *adversary* (variant C); it is
    omitted here because the selected method (cMMD + EO) never lets it influence the encoder (its gradient was multiplied by lambda_adv = 0).
    """

    def __init__(self, in_dim: int, emb_dim: int = 128, hidden: int = 1024, dec_hidden: int = 512):
        super().__init__()
        self.bridge = nn.Sequential(nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.LeakyReLU(0.2), nn.Dropout(0.1), nn.Linear(hidden, emb_dim))
        self.head = nn.Linear(emb_dim, 1)
        self.decoder = nn.Sequential(nn.Linear(emb_dim + 1, dec_hidden), nn.LeakyReLU(0.2), nn.Linear(dec_hidden, in_dim))

    def forward(self, x):
        z = self.bridge(x)
        return z, self.head(z).squeeze(1)

    def reconstruct(self, z, s):
        return self.decoder(torch.cat([z, s.float().unsqueeze(1)], dim=1))


# ------------------------------------------------------------------------------------------------ Stage 3: conditional latent diffusion
def unet_block_types(levels: int):
    down = ("DownBlock2D",) + ("AttnDownBlock2D",) * (levels - 1)
    up = ("AttnUpBlock2D",) * (levels - 1) + ("UpBlock2D",)
    return down, up


class CondLatentDiffusion(nn.Module):
    """Latent-diffusion UNet conditioned on [z, y, s] with classifier-free-guidance dropout (notebook ``CondLatentDiffusion``).

    The condition vector is added to the timestep embedding (``class_embed_type='identity'``). State-dict keys (``unet.*``, ``y_emb``,
    ``s_emb``, ``z_null``, ``cond_mlp``) deliberately match the notebook's class.
    """

    def __init__(self, z_dim: int, latent_res: int, latent_channels: int = 4, channels: Sequence[int] = (128, 256, 256),
                 layers_per_block: int = 2, norm_groups: int = 32, use_s: bool = True):
        super().__init__()
        from diffusers import UNet2DModel
        self.use_s = use_s
        emb_dim = channels[0] * 4
        down, up = unet_block_types(len(channels))
        self.unet = UNet2DModel(sample_size=latent_res, in_channels=latent_channels, out_channels=latent_channels,
                                block_out_channels=tuple(channels), layers_per_block=layers_per_block, norm_num_groups=norm_groups,
                                down_block_types=down, up_block_types=up, class_embed_type="identity")
        self.y_emb = nn.Embedding(3, 64)
        self.s_emb = nn.Embedding(3, 64)
        self.z_null = nn.Parameter(torch.zeros(z_dim))
        self.cond_mlp = nn.Sequential(nn.Linear(z_dim + 128, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))

    def forward(self, x_t, t, z, y, s, drop):
        if not self.use_s:
            s = torch.full_like(s, NULL)
        z = torch.where(drop[:, None], self.z_null.expand_as(z), z)
        y = torch.where(drop, torch.full_like(y, NULL), y)
        s = torch.where(drop, torch.full_like(s, NULL), s)
        cond = self.cond_mlp(torch.cat([z, self.y_emb(y), self.s_emb(s)], dim=1))
        return self.unet(x_t, t, class_labels=cond).sample


# ------------------------------------------------------------------------------------------------ privacy: latent splitter
def mlp(d_in: int, d_hidden: int, d_out: int, depth: int = 2, dropout: float = 0.1) -> nn.Sequential:
    layers, d = [], d_in
    for _ in range(depth - 1):
        layers += [nn.Linear(d, d_hidden), nn.LayerNorm(d_hidden), nn.GELU(), nn.Dropout(dropout)]
        d = d_hidden
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


class CosFaceHead(nn.Module):
    """Identity classifier on the unit sphere (margin makes Z_sensitive strongly identity-bearing)."""

    def __init__(self, d: int, n: int, s: float = 16.0, m: float = 0.2):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n, d) * 0.01)
        self.s, self.m, self.n = s, m, n

    def forward(self, z, y=None):
        cos = z @ F.normalize(self.W, dim=1).t()
        if y is not None and self.training:
            cos = cos - self.m * F.one_hot(y, self.n).float()
        return self.s * cos


class LatentSplitter(nn.Module):
    """Z_raw -> Z_sensitive (identity, unit sphere) + Z_utility = [attribute channel (d_a) | style channel] -> bridge -> standardised
    decoder embedding. Attributes are read ONLY from the attribute channel."""

    def __init__(self, d_in: int, d_clip: int, n_id: int, n_attr: int, d_s: int = 128, d_u: int = 64, d_a: int = 16):
        super().__init__()
        assert 0 < d_a < d_u
        self.d_u, self.d_a = d_u, d_a
        self.enc_s = mlp(d_in, 512, d_s)
        self.enc_u = mlp(d_in, 512, d_u)
        self.id_head = CosFaceHead(d_s, n_id)
        self.attr_head = nn.Linear(d_a, n_attr)
        self.bridge = mlp(d_s + d_u, 1024, d_clip, depth=3)

    def split(self, x):
        z_s = F.normalize(self.enc_s(x), dim=1)
        h = self.enc_u(x)
        z_a = F.layer_norm(h[:, :self.d_a], (self.d_a,))
        z_st = F.layer_norm(h[:, self.d_a:], (self.d_u - self.d_a,))
        return z_s, torch.cat([z_a, z_st], dim=1)

    def attr_logits(self, z_u):
        return self.attr_head(z_u[:, :self.d_a])

    def condition(self, z_s, z_u):
        return self.bridge(torch.cat([z_s, z_u], dim=1))


class Adversaries(nn.Module):
    """Linear + dropout adversaries reading identity from Z_utility and attributes from Z_sensitive."""

    def __init__(self, n_id: int, n_attr: int, d_s: int = 128, d_u: int = 64):
        super().__init__()
        self.id_from_u = nn.Sequential(nn.Dropout(0.2), nn.Linear(d_u, n_id))
        self.attr_from_s = nn.Sequential(nn.Dropout(0.2), nn.Linear(d_s, n_attr))
