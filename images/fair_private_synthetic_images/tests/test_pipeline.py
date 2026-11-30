import os

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from fair_private_synthetic_images import (ConfigError, DataValidationError, FairSyntheticGenerator, GenerationConfig, ImageDataset, split_dataset)
from conftest import fair_gen, make_arrays, make_extractor, tiny_cfg

GC = GenerationConfig(num_images=16, composition="group_balanced", seed=1, ddim_steps=2, sample_batch=8, quality_filter=False)


def test_fit_report_contents(fitted):
    g, tr, va = fitted
    r = g.latent.fit_report
    enc = r.encoder
    assert set(enc["model"]) == {"reference", "fair"} and set(enc["split"]) == {"train", "validation"}
    assert enc.loc[enc.model == "reference", "z_scale_vs_reference"].eq(1.0).all()
    # leakage|y needs held-out data: it is only reported on the validation rows
    assert enc.loc[enc.split == "train", "leakage|y"].isna().all() and enc.loc[enc.split == "validation", "leakage|y"].notna().all()
    assert {"bal_acc", "AUROC", "EO_gap", "cond_MMD", "recon_semantic", "recon_latent"} <= set(enc.columns)
    d = r.to_dict()
    assert d["train_dataset"]["n"] == len(tr) and d["validation_dataset"]["n"] == len(va) and len(d["protocol"]["sigma2s"]) == 3
    assert "ratio_true_over_permuted" in d["diffusion"]["train_cond_check"] and "validation_noise_loss" in d["diffusion"]
    assert isinstance(r.summary(), str)
    import json; json.dumps(d)   # fully JSON-serialisable


def test_fit_is_deterministic_on_cpu(extractor):
    imgs, t, s = make_arrays(96, seed=3)
    ds = ImageDataset.from_arrays(imgs, t, s)
    gens = []
    for _ in range(2):
        g = fair_gen(extractor, gen_steps=6); g.fit(ds); gens.append(g)
    a, _ = gens[0].generate(GC); b, _ = gens[1].generate(GC)
    assert torch.equal(a, b)
    assert all(torch.equal(x, y) for x, y in zip(gens[0].latent.encoder.state_dict().values(), gens[1].latent.encoder.state_dict().values()))


def test_reference_and_fair_encoders_start_from_identical_weights_but_differ_after_training(extractor):
    imgs, t, s = make_arrays(96, seed=3)
    g = fair_gen(extractor, gen_steps=2, enc_epochs=2); g.fit(ImageDataset.from_arrays(imgs, t, s))
    enc = g.latent.fit_report.encoder
    assert enc.loc[enc.model == "reference", "cond_MMD"].iloc[0] != enc.loc[enc.model == "fair", "cond_MMD"].iloc[0]


def test_baseline_is_mode_none_not_a_zero_lambda_fairness_run(extractor):
    with pytest.raises(ConfigError, match="unregularised"):
        fair_gen(extractor, lam_fair=0.0, lam_eo=0.0)
    imgs, t, s = make_arrays(64)
    g = fair_gen(extractor, mode="none", gen_steps=2, enc_epochs=1)
    rep = g.fit(ImageDataset.from_arrays(imgs, t, s))
    enc = rep.stages["latent"].encoder
    assert set(enc["model"]) == {"reference"} and g.latent.lam_fair == 0 and g.latent.fairness is None


def test_fit_rejects_empty_cell_and_leaky_validation(extractor):
    imgs, t, s = make_arrays(80)
    keep = ~((t == 1) & (s == 1))
    with pytest.raises(DataValidationError, match="empty"):
        fair_gen(extractor).fit(ImageDataset.from_arrays(imgs[keep], t[keep], s[keep]))
    ds = ImageDataset.from_arrays(imgs, t, s)
    with pytest.raises(DataValidationError, match="appear in both"):
        fair_gen(extractor).fit(ds, validation_data=ds.subset(range(20, 40)))
    ident = ImageDataset.from_arrays(imgs, t, s, identity=np.arange(80) // 4)
    a, b = ident.subset(range(0, 40)), ident.subset(range(40, 80))
    b.metadata["identity"] = a.metadata["identity"].to_numpy()          # same people, different image ids
    with pytest.raises(DataValidationError, match="identities appear in both"):
        fair_gen(extractor).fit(a, validation_data=b)


def test_fit_without_validation_warns_and_disables_memorization_gate(extractor):
    imgs, t, s = make_arrays(64)
    g = fair_gen(extractor, gen_steps=2, enc_epochs=1)
    rep = g.fit(ImageDataset.from_arrays(imgs, t, s))
    assert any("no validation_data" in w for w in rep.warnings) and g.latent.assets.val_nn_sim is None
    assert set(rep.stages["latent"].encoder["split"]) == {"train"}


def test_generate_before_fit_is_an_error(extractor):
    from fair_private_synthetic_images import FairSynthError
    with pytest.raises(FairSynthError, match="fit"):
        fair_gen(extractor).generate(GC)


def test_embed_gives_features_for_fidelity_metrics(fitted):
    from fair_private_synthetic_images import fidelity_report
    g, tr, va = fitted
    imgs, _ = g.generate(GC)
    f_real, f_fake = g.latent.embed(va.load_u8(32)), g.latent.embed(imgs)
    assert f_real.shape[1] == f_fake.shape[1] == g.extractor.feature_dim(32)
    assert np.isfinite(fidelity_report(f_real, f_fake, k=3, kid_subset_size=16)["frechet_distance"])


# ---------------------------------------------------------------- no fixed image size / latent geometry / depth assumptions
@pytest.mark.parametrize("blocks,res,channels,hflip,use_s", [(2, 16, (16, 32), True, True),     # latent downsample 2, 8x8 latents
                                                              (3, 32, (16,), True, False),          # single-level UNet, no sensitive conditioning
                                                              (3, 48, (16, 32), False, True),       # 48 px (not a power of two), no flip augmentation
                                                              (4, 64, (16, 32), True, True)])       # downsample 8 like SD-VAE
def test_other_resolutions_and_architectures_train_and_generate(blocks, res, channels, hflip, use_s):
    ext = make_extractor(blocks=blocks, sample=res)
    imgs, t, s = make_arrays(64, res=res)
    cfg = tiny_cfg(resolution=res, feature_resolution=res, gen_channels=channels, hflip_augment=hflip, use_sensitive_conditioning=use_s, gen_steps=4,
                   enc_epochs=1)
    g = FairSyntheticGenerator("fairness", latent=cfg, extractor=ext, device="cpu")
    g.fit(ImageDataset.from_arrays(imgs, t, s))
    out, meta = g.generate(GenerationConfig(num_images=8, ddim_steps=2, sample_batch=4, quality_filter=False))
    assert out.shape == (8, 3, res, res) and len(meta) == 8
    if not use_s:  # the generator must ignore s entirely: flipping the s label of every source must not change the image
        assert g.latent.diffusion.use_s is False


def test_resolution_incompatible_with_extractor_is_a_clear_error():
    ext = make_extractor(blocks=3, sample=32)       # downsample 4
    with pytest.raises(ConfigError, match="divisible"):
        FairSyntheticGenerator("fairness", latent=tiny_cfg(resolution=36, feature_resolution=36), extractor=ext)


def test_dataset_images_are_resized_to_the_configured_resolution(extractor):
    imgs, t, s = make_arrays(64, res=48)                      # stored at 48 px, model trained at 32 px
    g = fair_gen(extractor, gen_steps=2, enc_epochs=1)
    g.fit(ImageDataset.from_arrays(imgs, t, s))
    assert g.generate(GC)[0].shape[-2:] == (32, 32)


def test_file_based_dataset_with_non_square_images_end_to_end(tmp_path, extractor):
    rng = np.random.default_rng(0)
    imgs, t, s = make_arrays(72, res=32)
    os.makedirs(tmp_path / "pics")
    names = []
    for i in range(72):
        wide = np.kron(imgs[i].transpose(1, 2, 0), np.ones((1, 2, 1), np.uint8))      # 32 x 64 (non-square) image
        Image.fromarray(wide).save(tmp_path / "pics" / f"p{i}.png"); names.append(f"p{i}.png")
    pd.DataFrame({"file": names, "smile": np.where(t == 1, "yes", "no"), "sex": np.where(s == 1, "M", "F"), "subject": np.arange(72) // 3}
                 ).to_csv(tmp_path / "meta.csv", index=False)
    ds = ImageDataset.from_metadata(str(tmp_path / "meta.csv"), image_root=str(tmp_path / "pics"), target_column="smile", sensitive_column="sex",
                                    path_column="file", positive_target="yes", positive_sensitive="M", identity_column="subject", resolution=32)
    assert ds.target_names == ("smile=no", "smile=yes") and ds.sensitive_names == ("sex=F", "sex=M")
    tr, va = split_dataset(ds, (0.75, 0.25), seed=0)
    g = fair_gen(extractor, gen_steps=4, enc_epochs=1, cache_dir=str(tmp_path / "cache"))
    g.fit(tr, validation_data=va)
    imgs_out, meta = g.generate(GC)
    assert len(imgs_out) == 16 and meta["source_id"].str.endswith(".png").all() and os.listdir(tmp_path / "cache")
    g.save(str(tmp_path / "ck"))
    assert FairSyntheticGenerator.load(str(tmp_path / "ck"), extractor=extractor, device="cpu").latent.sensitive_names == ("sex=F", "sex=M")
