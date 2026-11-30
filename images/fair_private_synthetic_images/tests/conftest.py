"""Shared fixtures. Everything is tiny and CPU-only: randomly initialised 8-16 channel models, 16-32 px images, ~100-200 images.
These tests exercise code paths and invariants; they say NOTHING about image quality or about fairness on real data."""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))

from fair_private_synthetic_images import FairnessConfig, FairSyntheticGenerator, ImageDataset, LatentConfig
from fair_private_synthetic_images.encoders import HFDualStreamExtractor


def make_extractor(blocks=3, sample=32, seed=0):
    """Tiny randomly-initialised SD-VAE-like AutoencoderKL + tiny DINOv2: latent downsample = 2**(blocks-1)."""
    from diffusers import AutoencoderKL
    from transformers import Dinov2Config, Dinov2Model
    g = torch.random.fork_rng()
    with g:
        torch.manual_seed(seed)
        vae = AutoencoderKL(in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D",) * blocks, up_block_types=("UpDecoderBlock2D",) * blocks,
                            block_out_channels=(8,) * (blocks - 1) + (16,), latent_channels=4, layers_per_block=1, norm_num_groups=4, sample_size=sample)
        dino = Dinov2Model(Dinov2Config(hidden_size=16, num_hidden_layers=1, num_attention_heads=2, image_size=sample, patch_size=8, intermediate_size=32))
    return HFDualStreamExtractor(vae=vae, dino=dino)


def make_arrays(n=160, seed=0, res=32, p_s=0.5, bias=0.3):
    """Random images whose brightness carries the target and whose first channel carries the sensitive attribute; all four cells present."""
    rng = np.random.default_rng(seed)
    t = rng.integers(0, 2, n)
    s = (rng.random(n) < (p_s - bias / 2 + bias * t)).astype(int)
    t[:4], s[:4] = [0, 0, 1, 1], [0, 1, 0, 1]  # guarantee every cell is populated
    imgs = rng.integers(0, 120, (n, 3, res, res)).astype(np.uint8)
    imgs += (t[:, None, None, None] * 100).astype(np.uint8)
    imgs[:, 0] += (s[:, None, None] * 30).astype(np.uint8)
    return imgs, t, s


def tiny_cfg(**kw):
    base = dict(resolution=32, feature_resolution=32, emb_dim=8, enc_epochs=3, enc_batch=32, enc_hidden=32, dec_hidden=16, fair_per_group=8,
                gen_channels=(16, 32), gen_layers_per_block=1, gen_norm_groups=4, gen_steps=12, gen_batch=16, gen_warmup=4, log_every=6,
                device="cpu", amp=False)
    base.update(kw)
    return LatentConfig(**base)


def fair_gen(extractor, lam_fair=10.0, lam_eo=3.0, mode="fairness", checkpoint_dir=None, **kw):
    """Fairness-mode facade (or the lambda = 0 latent baseline with mode='none') around a tiny latent config."""
    if mode == "none":
        return FairSyntheticGenerator("none", backend="latent_diffusion", latent=tiny_cfg(**kw), extractor=extractor, device="cpu",
                                      checkpoint_dir=checkpoint_dir)
    return FairSyntheticGenerator("fairness", latent=tiny_cfg(**kw), fairness=FairnessConfig(lam_fair, lam_eo), extractor=extractor,
                                  device="cpu", checkpoint_dir=checkpoint_dir)


@pytest.fixture(scope="session")
def extractor():
    return make_extractor()


@pytest.fixture()
def arrays_dataset():
    imgs, t, s = make_arrays()
    return ImageDataset.from_arrays(imgs, t, s, resolution=32)


@pytest.fixture(scope="session")
def fitted(extractor):
    """One fitted generator reused by the (read-only) generation / checkpoint tests."""
    from fair_private_synthetic_images import FairSyntheticGenerator, split_dataset
    imgs, t, s = make_arrays(n=200, seed=1)
    ds = ImageDataset.from_arrays(imgs, t, s, resolution=32)
    tr, va = split_dataset(ds, (0.75, 0.25), seed=0)
    g = fair_gen(extractor)
    g.fit(tr, validation_data=va)
    return g, tr, va
