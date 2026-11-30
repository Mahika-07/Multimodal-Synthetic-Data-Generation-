"""The four operating modes end to end on toy models (CPU, seconds). They check behaviour and invariants of each mode and of the
privacy -> fairness hand-off. Images and metrics are meaningless here."""
import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

from fair_private_synthetic_images import (ConfigError, DataValidationError, DatasetConfig, FairnessConfig, FairSynthError, FairSyntheticGenerator,
                                   GenerationConfig, ImageDataset, IntegrationConfig, LatentConfig, PrivacyConfig)
from fair_private_synthetic_images.toy import ToyDecoder, ToyImageEncoder, make_identity_arrays, make_identity_dataset, toy_dual_stream_extractor
from conftest import tiny_cfg

PRIV = dict(epochs=6, batch=64, min_group_size=3, device="cpu")
LGEN = GenerationConfig(num_images=16, seed=3, ddim_steps=2, sample_batch=16, quality_filter=False)


def priv_gen(ds=None, **kw):
    return FairSyntheticGenerator("privacy", ds if ds is not None else make_identity_dataset(), privacy=PrivacyConfig(**{**PRIV, **kw}),
                                  semantic_encoder=ToyImageEncoder(), decoder=ToyDecoder(), device="cpu")


@pytest.fixture(scope="module")
def privacy_fitted():
    g = priv_gen()
    g.fit()
    return g


@pytest.fixture(scope="module")
def pf_fitted():
    g = FairSyntheticGenerator("privacy_fairness", make_identity_dataset(), latent=tiny_cfg(), fairness=FairnessConfig(),
                               privacy=PrivacyConfig(**PRIV), extractor=toy_dual_stream_extractor(), semantic_encoder=ToyImageEncoder(),
                               decoder=ToyDecoder(), integration=IntegrationConfig(on_label_mismatch="warn"), device="cpu")
    g.fit()
    return g


# ================================================================================================ mode "none"
def test_none_with_pretrained_decoder_has_no_training_and_no_protection():
    g = FairSyntheticGenerator("none", make_identity_dataset(), backend="pretrained_decoder", decoder=ToyDecoder(), device="cpu")
    rep = g.fit()
    assert "no protection" in rep.stages["pretrained_decoder"]["note"] and g.privacy is None and g.latent is None
    imgs, meta = g.generate(GenerationConfig(num_images=20, seed=0))
    assert imgs.shape == (20, 3, 32, 32) and "source_id" in meta.columns
    assert np.bincount(meta["group"], minlength=4).tolist() == g.last_report.quota.tolist()       # natural composition, exact
    with pytest.raises(ConfigError, match="fairness composition control"):
        g.generate(GenerationConfig(composition="group_balanced"))


def test_none_with_latent_diffusion_uses_the_unregularised_encoder(extractor):
    from conftest import make_arrays
    imgs, t, s = make_arrays(80)
    g = FairSyntheticGenerator("none", backend="latent_diffusion", latent=tiny_cfg(gen_steps=2, enc_epochs=1), extractor=extractor, device="cpu")
    g.fit(ImageDataset.from_arrays(imgs, t, s))
    assert g.latent.fairness is None and g.latent.lam_fair == 0 and g.latent.lam_eo == 0
    out, meta = g.generate(GenerationConfig(num_images=12, ddim_steps=2, sample_batch=12))
    r = g.last_report
    assert r.plan.mode == "natural" and r.gates_active["verify_labels"] is False and len(out) == 12


# ================================================================================================ mode "privacy"
def test_privacy_requires_identities_and_explains_why():
    imgs, meta = make_identity_arrays()
    ds = ImageDataset.from_arrays(imgs, meta["has_disk"], {"tint": meta["tint"]}, positive_target="yes", positive_sensitive="red")
    with pytest.raises(DataValidationError, match="re-identification"):
        priv_gen(ds).fit()


def test_privacy_small_identities_raise_or_drop():
    ds = make_identity_dataset(n_ids=24, per_id=8)
    keep = np.flatnonzero(~((pd.Series(ds.identity) == "person_000").to_numpy() & (np.arange(len(ds)) % 8 >= 3)))
    small = ds.subset(keep)                                                   # person_000 keeps 3 images
    with pytest.raises(DataValidationError, match="min_images_per_identity"):
        priv_gen(small, min_images_per_identity=5).fit(small)
    g = priv_gen(small, min_images_per_identity=5, small_identities="drop")
    rep = g.fit(small)
    assert any("dropped" in w for w in rep.warnings) and "person_000" not in set(g.splits["train"].identity)


def test_privacy_unknown_or_inconsistent_columns_are_errors():
    with pytest.raises(ConfigError, match="not label columns"):
        priv_gen(preserve_columns=["has_disk", "age"]).fit()
    with pytest.raises(ConfigError, match="target column"):
        priv_gen(preserve_columns=["tint", "stripe"], match_columns=["tint"]).fit()      # v3 selection scores the target's AUROC


def test_privacy_generation_releases_no_source_ids(privacy_fitted):
    g = privacy_fitted
    rep = g.fit_report.stages["privacy"]
    assert rep["preserve_columns"] == ["has_disk", "tint", "stripe"] and rep["match_columns"] == ["has_disk", "tint"]
    imgs, meta = g.generate(GenerationConfig(num_images=21, seed=5))
    assert imgs.shape == (21, 3, 32, 32) and imgs.dtype == torch.uint8
    assert not {"source_id", "source_index", "image_id", "identity"} & set(meta.columns)
    assert {"guard_ok", "sim_to_source", "max_sim_to_train"} <= set(meta.columns)
    audit = g.last_report.audit_map
    assert len(audit) == 21 and {"real_source_image_id", "real_source_identity", "nearest_train_id"} <= set(audit.columns)
    # labels are the SOURCE's labels; the new identity is never the source's own identity
    tr = g.splits["train"]
    src = audit["real_source_index"].to_numpy()
    assert (meta["has_disk"].to_numpy() == tr.target[src]).all() and (meta["tint"].to_numpy() == tr.sensitive[src]).all()
    assert np.bincount(meta["group"], minlength=4).tolist() == g.last_report.quota.tolist()
    a, _ = g.generate(GenerationConfig(num_images=21, seed=5))
    assert torch.equal(a, imgs)


def test_privacy_anonymize_api(privacy_fitted):
    g = privacy_fitted
    x = g.splits["test"].load_u8(32)[:4]
    outs = g.anonymize(x, samples_per_image=2, seed=1)
    assert len(outs) == 2 and outs[0].shape == (4, 3, 32, 32) and not torch.equal(outs[0], outs[1])
    assert g.oracle_check(x).shape == (4, 3, 32, 32)


def test_privacy_checkpoint_roundtrip_and_component_checks(privacy_fitted, tmp_path):
    g = privacy_fitted
    a, ma = g.generate(GenerationConfig(num_images=12, seed=2))
    g.save(str(tmp_path / "ck"))
    assert sorted(os.listdir(tmp_path / "ck")) == ["manifest.json", "privacy.pt"]
    man = json.load(open(tmp_path / "ck" / "manifest.json"))
    assert man["mode"] == "privacy" and man["privacy_config"]["seed"] == 42 and man["privacy_stage"]["encoder_spec"]["class"] == "ToyImageEncoder"
    g2 = FairSyntheticGenerator.load(str(tmp_path / "ck"), semantic_encoder=ToyImageEncoder(), decoder=ToyDecoder(), device="cpu")
    b, mb = g2.generate(GenerationConfig(num_images=12, seed=2))
    assert torch.equal(a, b) and ma.equals(mb)
    from fair_private_synthetic_images import CheckpointError
    with pytest.raises(CheckpointError, match="does not match"):
        FairSyntheticGenerator.load(str(tmp_path / "ck"), semantic_encoder=ToyImageEncoder(seed=9), decoder=ToyDecoder())
    with pytest.raises(CheckpointError, match="pass it to load"):
        FairSyntheticGenerator.load(str(tmp_path / "ck"), decoder=ToyDecoder())


def test_privacy_mode_from_files_with_dataset_config(tmp_path):
    from PIL import Image
    imgs, meta = make_identity_arrays(n_ids=16, per_id=6)
    os.makedirs(tmp_path / "img")
    for im, f in zip(imgs, meta["file"]):
        Image.fromarray(im.transpose(1, 2, 0)).save(tmp_path / "img" / f)
    meta.to_csv(tmp_path / "meta.csv", index=False)
    dc = DatasetConfig(image_root=str(tmp_path / "img"), metadata_path=str(tmp_path / "meta.csv"), path_column="file", target_column="has_disk",
                       sensitive_columns=["tint"], attribute_columns=["stripe"], identity_column="subject",
                       positive_values={"has_disk": "yes", "tint": "red"}, validation_fraction=0.0, test_fraction=0.25)
    g = FairSyntheticGenerator("privacy", dc, privacy=PrivacyConfig(**PRIV, image_resolution=32), semantic_encoder=ToyImageEncoder(),
                               decoder=ToyDecoder(), device="cpu")
    rep = g.fit()
    assert set(rep.data["splits"]) == {"train", "test"} and rep.stages["privacy"]["n_identities"] == len(set(g.splits["train"].identity))
    assert set(g.splits["train"].identity).isdisjoint(set(g.splits["test"].identity))


# ================================================================================================ mode "fairness"
def test_fairness_mode_needs_exactly_one_sensitive_attribute(extractor):
    imgs, meta = make_identity_arrays()
    ds = ImageDataset.from_arrays(imgs, meta["has_disk"], {"tint": meta["tint"], "stripe": meta["stripe"]}, positive_target="yes",
                                  positive_sensitive="red")
    g = FairSyntheticGenerator("fairness", latent=tiny_cfg(), extractor=extractor, device="cpu")
    with pytest.raises(DataValidationError, match="exactly ONE"):
        g.fit(ds)


def test_fairness_mode_defaults_to_group_balanced_with_gates(fitted):
    g, _, _ = fitted
    g.generate(GenerationConfig(num_images=12, ddim_steps=2, sample_batch=12, max_topup_rounds=0))
    r = g.last_report
    assert r.plan.mode == "group_balanced" and r.gates_active["verify_labels"] is True and r.quota.tolist() == [3, 3, 3, 3]


# ================================================================================================ mode "privacy_fairness"
def test_privacy_fairness_rejects_unpreserved_fairness_labels():
    g = FairSyntheticGenerator("privacy_fairness", make_identity_dataset(), latent=tiny_cfg(), privacy=PrivacyConfig(**PRIV, preserve_columns=["has_disk", "stripe"],
                               match_columns=["has_disk"]), extractor=toy_dual_stream_extractor(), semantic_encoder=ToyImageEncoder(), decoder=ToyDecoder())
    with pytest.raises(ConfigError, match="sensitive attribute 'tint' is not in PrivacyConfig.preserve_columns"):
        g.fit()


def test_privacy_fairness_label_check_raises_when_labels_are_not_preserved():
    wrong = lambda u8: np.tile([[0.9, 0.1]], (len(u8), 1))      # an auditor claiming every image is (target=1, sensitive=0)
    g = FairSyntheticGenerator("privacy_fairness", make_identity_dataset(), latent=tiny_cfg(), privacy=PrivacyConfig(**PRIV),
                               extractor=toy_dual_stream_extractor(), semantic_encoder=ToyImageEncoder(), decoder=ToyDecoder(), label_auditor=wrong)
    with pytest.raises(FairSynthError, match="changes the labels"):
        g.fit()
    c = g.fit_report.compatibility
    assert c["label_check_passed"] is False and c["label_auditor_independent"] is True and g.latent is None   # fairness stage never trained


def test_privacy_fairness_trains_the_fairness_stage_only_on_anonymised_images(pf_fitted):
    g = pf_fitted
    c = g.fit_report.compatibility
    assert c["sensitive_preserved"] and c["sensitive_anonymised"] is False and "label_agreement_anonymised" in c
    assert all(i.startswith("anon_train_") for i in g.latent.assets.train_ids)            # no real image ever reached the fairness stage
    real_ids = set(g.splits["train"].ids)
    assert not real_ids & set(g.latent.assets.train_ids)
    anon = g.splits["anonymised_train"]
    assert len(anon) == len(g.splits["train"]) and (anon.target == g.splits["train"].target).all()
    assert set(anon.identity) == set(g.splits["train"].identity)                          # source identity kept only for split disjointness
    assert {"privacy", "fairness_on_anonymised"} <= set(g.fit_report.stages)


def test_privacy_fairness_generation_is_composition_controlled_and_releases_no_ids(pf_fitted):
    g = pf_fitted
    imgs, meta = g.generate(LGEN)
    r = g.last_report
    assert r.plan.mode == "group_balanced" and np.bincount(meta["group"], minlength=4).tolist() == [4, 4, 4, 4]
    assert "source_id" not in meta.columns and "source_index" not in meta.columns
    a = r.audit_map
    assert set(a["real_source_image_id"]) <= set(g.splits["train"].ids) and len(a) == len(meta)


def test_privacy_fairness_checkpoint_roundtrip(pf_fitted, tmp_path):
    g = pf_fitted
    a, ma = g.generate(LGEN)
    g.save(str(tmp_path / "ck"))
    assert {"manifest.json", "latent.json", "latent.pt", "privacy.pt", "anon_audit.csv"} == set(os.listdir(tmp_path / "ck"))
    g2 = FairSyntheticGenerator.load(str(tmp_path / "ck"), extractor=g.extractor, semantic_encoder=ToyImageEncoder(), decoder=ToyDecoder(), device="cpu")
    b, mb = g2.generate(LGEN)
    assert torch.equal(a, b) and ma.equals(mb) and g2.last_report.audit_map.equals(g.last_report.audit_map)


def test_privacy_split_model_can_be_initialised_from_a_notebook_style_file(privacy_fitted, tmp_path):
    g = privacy_fitted
    sd = g.privacy.splitter.state_dict()
    torch.save({"splitter": sd, "PRESERVE_ATTRS": ["has_disk", "tint", "stripe"], "best_epoch": 5, "X_MU": np.zeros(3, np.float32)},
               tmp_path / "split_model.pt")                                      # the CelebA notebook's file layout
    g2 = priv_gen(init_splitter_from=str(tmp_path / "split_model.pt"))
    rep = g2.fit()
    assert rep.stages["privacy"]["split_model_best"]["imported"] is True
    assert all(torch.equal(v, g2.privacy.splitter.state_dict()[k]) for k, v in sd.items())
    torch.save({"splitter": sd, "PRESERVE_ATTRS": ["tint", "has_disk", "stripe"]}, tmp_path / "other_order.pt")
    from fair_private_synthetic_images import CheckpointError
    with pytest.raises(CheckpointError, match="preserves"):
        priv_gen(init_splitter_from=str(tmp_path / "other_order.pt")).fit()


# ================================================================================================ rare-class generation (target_class)
def _no_sensitive_dataset(n=96, seed=0, p_pos=0.2):
    from conftest import make_arrays
    imgs, t, _ = make_arrays(n, seed=seed)
    t = (np.random.default_rng(seed).random(n) < p_pos).astype(int)
    t[:3] = 1
    return ImageDataset.from_arrays(imgs, t, None)


def test_none_latent_diffusion_without_sensitive_attribute_and_rare_class_only(extractor):
    tr, va = _no_sensitive_dataset(96, 0), _no_sensitive_dataset(32, 1)
    va.metadata["image_id"] = [f"v{i}" for i in range(len(va))]
    g = FairSyntheticGenerator("none", backend="latent_diffusion", latent=tiny_cfg(gen_steps=2, enc_epochs=1), extractor=extractor, device="cpu")
    rep = g.fit(tr, validation_data=va)
    assert any("no sensitive attribute" in w for w in rep.warnings) and not tr.has_sensitive
    imgs, meta = g.generate(GenerationConfig(num_images=10, ddim_steps=2, sample_batch=10, target_class=1))
    assert len(imgs) == 10 and (meta["target"] == 1).all() and (tr.target[meta["source_index"]] == 1).all()
    assert g.last_report.quota.tolist() == [0, 0, 10, 0]
    # quality gates can be switched on explicitly in mode none; the constant 'sensitive' verifier never rejects
    g.generate(GenerationConfig(num_images=6, ddim_steps=2, sample_batch=6, target_class=1, quality_filter=True, max_topup_rounds=0))
    f = g.last_report.funnel
    assert g.last_report.gates_active["verify_labels"] and f.loc["t0_s0", "generated"] == 0 and f.loc["t1_s0", "generated"] > 0


def test_fairness_mode_still_requires_a_sensitive_attribute(extractor):
    with pytest.raises(DataValidationError, match="exactly ONE"):
        FairSyntheticGenerator("fairness", latent=tiny_cfg(), extractor=extractor, device="cpu").fit(_no_sensitive_dataset())


def test_target_class_with_the_pretrained_decoder_and_config_rules():
    g = FairSyntheticGenerator("none", make_identity_dataset(), backend="pretrained_decoder", decoder=ToyDecoder(), device="cpu")
    g.fit()
    _, meta = g.generate(GenerationConfig(num_images=15, seed=0, target_class=1))
    assert (meta["has_disk"] == 1).all() and g.last_report.quota[[0, 1]].sum() == 0
    with pytest.raises(ConfigError, match="target_class"):
        GenerationConfig(target_class=1, composition="group_balanced").resolved("fairness", "latent_diffusion")
    assert GenerationConfig(target_class=1).resolved("fairness", "latent_diffusion").composition == "natural"
    with pytest.raises(ConfigError, match="target_class must be"):
        GenerationConfig(target_class=2).validate()


def test_counterfactual_generation_good_sources_with_the_defective_label(extractor):
    tr, va = _no_sensitive_dataset(96, 0), _no_sensitive_dataset(32, 1)
    va.metadata["image_id"] = [f"v{i}" for i in range(len(va))]
    g = FairSyntheticGenerator("none", backend="latent_diffusion", latent=tiny_cfg(gen_steps=2, enc_epochs=1), extractor=extractor, device="cpu")
    g.fit(tr, validation_data=va)
    imgs, meta = g.generate(GenerationConfig(num_images=8, ddim_steps=2, sample_batch=8, target_class=1, source_class=0))
    assert len(imgs) == 8 and (meta["target"] == 1).all() and (meta["source_target"] == 0).all()
    assert (tr.target[meta["source_index"]] == 0).all() and g.last_report.quota.tolist() == [0, 0, 8, 0]
    assert any("COUNTERFACTUAL" in n for n in g.last_report.notes)
    # with the label verifier on, the gate judges the INTENDED label (1), not the source's (0)
    g.generate(GenerationConfig(num_images=4, ddim_steps=2, sample_batch=8, target_class=1, source_class=0, quality_filter=True, max_topup_rounds=0))
    assert g.last_report.funnel.loc["t0_s0", "generated"] == 0 and g.last_report.funnel.loc["t1_s0", "generated"] > 0
    ev = g.evaluate((imgs, meta), test_data=va, train_data=tr, n_boot=5, run=["quality"])
    assert any("class-matched" in k for k in ev.sections.get("quality", {})) or "quality" in ev.skipped


def test_counterfactual_is_refused_outside_mode_none_latent():
    for mode, backend in (("fairness", "latent_diffusion"), ("privacy_fairness", "latent_diffusion"), ("none", "pretrained_decoder")):
        with pytest.raises(ConfigError, match="source_class"):
            GenerationConfig(target_class=1, source_class=0).resolved(mode, backend)
    with pytest.raises(ConfigError, match="needs target_class"):
        GenerationConfig(source_class=0).resolved("none", "latent_diffusion")
