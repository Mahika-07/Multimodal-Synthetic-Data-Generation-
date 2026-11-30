"""Resumable training (LatentConfig.resume_dir): an interrupted and resumed run must equal an uninterrupted one (CPU, bitwise)."""
import functools
import os

import numpy as np
import pytest
import torch

import fair_private_synthetic_images.latent as latent_mod
from fair_private_synthetic_images import CheckpointError, FairnessConfig, FairSyntheticGenerator, GenerationConfig, ImageDataset, split_dataset
from fair_private_synthetic_images.diffusion import train_diffusion
from conftest import make_arrays, tiny_cfg

GC = GenerationConfig(num_images=12, seed=1, ddim_steps=2, sample_batch=12, quality_filter=False)


def _inputs(n=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    lat = torch.randn(n, 2, 4, 8, 8, generator=g).half()
    rng = np.random.default_rng(seed)
    return lat, rng.normal(size=(n, 6)).astype(np.float32), rng.integers(0, 2, n), rng.integers(0, 2, n)


def test_interrupted_diffusion_training_resumes_bitwise(tmp_path):
    lat, z, y, s = _inputs()
    cfg = tiny_cfg(gen_steps=12, resume_every=4, gen_batch=8)
    dev = torch.device("cpu")
    full, losses_full = train_diffusion(lat, z, y, s, cfg, dev, 3, str(tmp_path / "a.pt"), "fp")
    with pytest.raises(KeyboardInterrupt):
        train_diffusion(lat, z, y, s, cfg, dev, 3, str(tmp_path / "b.pt"), "fp", _stop_after=6)    # "disconnect" after step 6
    assert torch.load(tmp_path / "b.pt", weights_only=True)["step"] == 4                            # last save before the crash
    resumed, losses_res = train_diffusion(lat, z, y, s, cfg, dev, 3, str(tmp_path / "b.pt"), "fp")
    assert all(torch.equal(a, b) for a, b in zip(full.state_dict().values(), resumed.state_dict().values()))
    assert losses_full == losses_res and torch.load(tmp_path / "b.pt", weights_only=True)["step"] == 12
    with pytest.raises(CheckpointError, match="different data or settings"):
        train_diffusion(lat, z, y, s, cfg, dev, 3, str(tmp_path / "b.pt"), "another run")
    (tmp_path / "c.pt").write_bytes(b"truncated")
    with pytest.raises(CheckpointError, match="cannot read the resume file"):
        train_diffusion(lat, z, y, s, cfg, dev, 3, str(tmp_path / "c.pt"), "fp")


def test_fit_interrupted_during_diffusion_resumes_to_the_same_generator(extractor, tmp_path, monkeypatch):
    imgs, t, s = make_arrays(96, seed=7)
    tr, va = split_dataset(ImageDataset.from_arrays(imgs, t, s), (0.75, 0.25), seed=0)
    make = lambda rd: FairSyntheticGenerator("fairness", latent=tiny_cfg(gen_steps=10, resume_every=3, resume_dir=rd, enc_epochs=2),
                                             fairness=FairnessConfig(), extractor=extractor, device="cpu")
    ref = make(None); ref.fit(tr, validation_data=va)                                 # uninterrupted, no resume files
    rd = str(tmp_path / "resume")
    real_train = latent_mod.train_diffusion
    monkeypatch.setattr(latent_mod, "train_diffusion", functools.partial(real_train, _stop_after=5))
    with pytest.raises(KeyboardInterrupt):
        make(rd).fit(tr, validation_data=va)                                           # crashes during diffusion training
    assert sorted(os.listdir(rd)) == ["diffusion_resume.pt", "prepared.pt"]
    monkeypatch.setattr(latent_mod, "train_diffusion", real_train)
    g = make(rd); g.fit(tr, validation_data=va)                                        # new session: prepared stage loaded, diffusion resumed
    assert torch.equal(g.generate(GC)[0], ref.generate(GC)[0])
    assert all(torch.equal(a, b) for a, b in zip(g.latent.encoder.state_dict().values(), ref.latent.encoder.state_dict().values()))
    # a different run must not silently reuse these files
    other = FairSyntheticGenerator("fairness", latent=tiny_cfg(gen_steps=10, resume_dir=rd, enc_epochs=3), fairness=FairnessConfig(),
                                   extractor=extractor, device="cpu")
    with pytest.raises(CheckpointError, match="different data or settings"):
        other.fit(tr, validation_data=va)


def test_fit_crashing_in_the_vae_latent_step_keeps_features_and_encoders(extractor, tmp_path, monkeypatch):
    imgs, t, s = make_arrays(96, seed=7)
    tr, va = split_dataset(ImageDataset.from_arrays(imgs, t, s), (0.75, 0.25), seed=0)
    make = lambda rd: FairSyntheticGenerator("fairness", latent=tiny_cfg(gen_steps=6, resume_dir=rd, enc_epochs=2),
                                             fairness=FairnessConfig(), extractor=extractor, device="cpu")
    ref = make(None); ref.fit(tr, validation_data=va)
    rd = str(tmp_path / "resume")
    real_bank, real_enc = latent_mod.vae_latent_bank, latent_mod.train_fair_encoder

    def oom(*a, **k):
        raise torch.cuda.OutOfMemoryError("simulated")
    monkeypatch.setattr(latent_mod, "vae_latent_bank", oom)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        make(rd).fit(tr, validation_data=va)
    st = torch.load(os.path.join(rd, "prepared.pt"), weights_only=True)
    assert "enc" in st and "lat" not in st                                             # encoders saved, latents not yet
    monkeypatch.setattr(latent_mod, "vae_latent_bank", real_bank)
    monkeypatch.setattr(latent_mod, "train_fair_encoder", lambda *a, **k: pytest.fail("encoders must be reloaded, not retrained"))
    g = make(rd); g.fit(tr, validation_data=va)
    assert "lat" in torch.load(os.path.join(rd, "prepared.pt"), weights_only=True)
    assert torch.equal(g.generate(GC)[0], ref.generate(GC)[0])


def test_vae_calls_are_chunked_by_resolution_and_halved_on_out_of_memory():
    from fair_private_synthetic_images.diffusion import run_chunked, vae_batch_for
    assert (vae_batch_for(128), vae_batch_for(256), vae_batch_for(512), vae_batch_for(2048)) == (64, 16, 4, 1)
    seen = []

    def fn(x):                                                                         # "GPU" that fits at most 3 images per call
        seen.append(len(x))
        if len(x) > 3:
            raise torch.cuda.OutOfMemoryError("simulated")
        return x * 2
    x = torch.arange(20.).view(20, 1)
    assert torch.equal(run_chunked(fn, x, 16), x * 2)
    assert seen[:3] == [16, 8, 4] and max(seen[3:]) == 2                               # 16 -> 8 -> 4 -> 2, then stays at 2
    with pytest.raises(torch.cuda.OutOfMemoryError):
        run_chunked(lambda x: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("x")), x, 2)
