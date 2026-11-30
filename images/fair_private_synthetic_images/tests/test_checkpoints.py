import json
import os

import numpy as np
import pytest
import torch
import torch.nn as nn

from fair_private_synthetic_images import CheckpointError, FairSyntheticGenerator, GenerationConfig
from fair_private_synthetic_images.models import CondLatentDiffusion
from conftest import fair_gen, make_extractor, tiny_cfg

GC = GenerationConfig(num_images=24, composition="group_balanced", seed=1, ddim_steps=2, sample_batch=8, quality_filter=False)


def test_roundtrip_generates_identical_images(fitted, tmp_path):
    g, _, _ = fitted
    a, ma = g.generate(GC)
    g.save(str(tmp_path / "ck"))
    assert sorted(os.listdir(tmp_path / "ck")) == ["latent.json", "latent.pt", "manifest.json"]
    g2 = FairSyntheticGenerator.load(str(tmp_path / "ck"), extractor=g.extractor, device="cpu")
    b, mb = g2.generate(GC)
    assert g2.is_fitted and torch.equal(a, b) and ma.equals(mb)
    assert g2.latent.lam_fair == g.latent.lam_fair and g2.latent.target_names == g.latent.target_names
    man = json.load(open(tmp_path / "ck" / "manifest.json"))
    assert man["format_version"] == 2 and man["mode"] == "fairness" and man["extractor_spec"]["class"] == "HFDualStreamExtractor"
    assert man["fairness_config"]["lam_fair"] == 10.0 and man["fit_report"]["stages"]["latent"]["encoder"]
    assert json.load(open(tmp_path / "ck" / "latent.json"))["fit_summary"]["encoder"]


def test_roundtrip_preserves_gate_machinery(fitted, tmp_path):
    g, _, _ = fitted
    g.save(str(tmp_path / "ck"))
    g2 = FairSyntheticGenerator.load(str(tmp_path / "ck"), extractor=g.extractor, device="cpu")
    assert (g.latent.assets.val_nn_sim == g2.latent.assets.val_nn_sim).all()
    assert g.latent.assets.memorization_threshold(99) == g2.latent.assets.memorization_threshold(99)
    x = np.random.default_rng(0).normal(size=(20, g.latent.assets.probe_target.coef.shape[0])).astype(np.float32)  # full feature vectors
    assert (g.latent.assets.probe_target.predict(x) == g2.latent.assets.probe_target.predict(x)).all()
    gc = GenerationConfig(num_images=16, ddim_steps=2, sample_batch=8, seed=2, shortfall_policy="report", max_topup_rounds=0)
    g.generate(gc); g2.generate(gc)
    assert g.last_report.funnel.equals(g2.last_report.funnel)   # same gates -> same funnel counts


def test_mismatching_extractor_is_refused(fitted, tmp_path):
    g, _, _ = fitted
    g.save(str(tmp_path / "ck"))
    other = make_extractor(blocks=2)  # different latent downsample
    with pytest.raises(CheckpointError, match="does not match"):
        FairSyntheticGenerator.load(str(tmp_path / "ck"), extractor=other, device="cpu")


def test_missing_and_unsupported_checkpoints(fitted, tmp_path):
    g, _, _ = fitted
    with pytest.raises(CheckpointError, match="not found"):
        FairSyntheticGenerator.load(str(tmp_path / "nothing"), extractor=g.extractor)
    g.save(str(tmp_path / "ck"))
    meta = json.load(open(tmp_path / "ck" / "manifest.json")); meta["format_version"] = 99
    json.dump(meta, open(tmp_path / "ck" / "manifest.json", "w"))
    with pytest.raises(CheckpointError, match="format_version"):
        FairSyntheticGenerator.load(str(tmp_path / "ck"), extractor=g.extractor)


def test_corrupt_or_unrelated_weights_are_reported(fitted, tmp_path):
    g, _, _ = fitted
    g.save(str(tmp_path / "ck"))
    (tmp_path / "ck" / "latent.pt").write_bytes(b"garbage")
    with pytest.raises(CheckpointError, match="cannot read"):
        FairSyntheticGenerator.load(str(tmp_path / "ck"), extractor=g.extractor)
    g.save(str(tmp_path / "ck2"))
    meta = json.load(open(tmp_path / "ck2" / "latent.json")); meta["latent_config"]["gen_channels"] = [32, 64]   # config says another architecture
    json.dump(meta, open(tmp_path / "ck2" / "latent.json", "w"))
    with pytest.raises(CheckpointError, match="do not fit"):
        FairSyntheticGenerator.load(str(tmp_path / "ck2"), extractor=g.extractor)


def test_saving_an_unfitted_generator_fails(extractor, tmp_path):
    with pytest.raises(CheckpointError, match="not been fitted"):
        fair_gen(extractor).save(str(tmp_path / "x"))


def test_checkpoint_dir_in_config_saves_on_fit(extractor, tmp_path):
    from conftest import make_arrays
    from fair_private_synthetic_images import ImageDataset
    imgs, t, s = make_arrays(64)
    g = fair_gen(extractor, checkpoint_dir=str(tmp_path / "auto"), gen_steps=2, enc_epochs=1)
    g.fit(ImageDataset.from_arrays(imgs, t, s))
    assert os.path.isfile(tmp_path / "auto" / "latent.pt") and os.path.isfile(tmp_path / "auto" / "manifest.json")


class NotebookCondLatentDiffusion(nn.Module):
    """Verbatim re-implementation of the notebook's `CondLatentDiffusion` (Cell 10) with its constants made arguments.
    Used ONLY to compare state-dict layouts; it is not a real notebook checkpoint."""
    def __init__(self, z_dim, latent_res, channels, layers_per_block, norm_groups, use_s=True):
        super().__init__()
        from diffusers import UNet2DModel
        self.use_s = use_s
        emb_dim = channels[0] * 4
        self.unet = UNet2DModel(sample_size=latent_res, in_channels=4, out_channels=4, block_out_channels=channels, layers_per_block=layers_per_block,
                                norm_num_groups=norm_groups, down_block_types=("DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D")[:len(channels)] if len(channels) == 3 else ("DownBlock2D", "AttnDownBlock2D"),
                                up_block_types=("AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D") if len(channels) == 3 else ("AttnUpBlock2D", "UpBlock2D"),
                                class_embed_type="identity")
        self.y_emb = nn.Embedding(3, 64)
        self.s_emb = nn.Embedding(3, 64)
        self.z_null = nn.Parameter(torch.zeros(z_dim))
        self.cond_mlp = nn.Sequential(nn.Linear(z_dim + 128, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))


@pytest.mark.parametrize("channels", [(16, 32), (32, 64, 64)])
def test_generator_state_dict_layout_matches_notebook_class_replica(channels):
    ours = CondLatentDiffusion(12, 8, 4, channels, 1, 4)
    ref = NotebookCondLatentDiffusion(12, 8, channels, 1, 4)
    a, b = {k: tuple(v.shape) for k, v in ours.state_dict().items()}, {k: tuple(v.shape) for k, v in ref.state_dict().items()}
    assert a == b
    ours.load_state_dict(ref.state_dict(), strict=True)  # a notebook-style state dict loads without any key mapping


def test_format_1_checkpoint_written_by_release_0_1_0_loads_and_regenerates_identically():
    """tests/data/v1_checkpoint was written by fair-synthetic-images 0.1.0 (the previous, fairness-only release) with the tiny test
    extractor; v1_expected_images.pt are the images 0.1.0 generated from it."""
    here = os.path.join(os.path.dirname(__file__), "data")
    g = FairSyntheticGenerator.load(os.path.join(here, "v1_checkpoint"), extractor=make_extractor(), device="cpu")
    assert g.mode == "fairness" and g.latent.lam_fair == 10.0 and g.latent.lam_eo == 3.0
    im, _ = g.generate(GenerationConfig(num_images=8, composition="group_balanced", seed=1, ddim_steps=2, sample_batch=8, quality_filter=False))
    assert torch.equal(im, torch.load(os.path.join(here, "v1_expected_images.pt"), weights_only=True))
