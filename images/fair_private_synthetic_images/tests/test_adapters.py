"""CelebA / ISIC adapters (examples) on SYNTHETIC files that mimic the two annotation formats. Real CelebA / ISIC data is NOT used."""
import os

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from fair_private_synthetic_images import FairSyntheticGenerator, PrivacyConfig
from fair_private_synthetic_images.toy import ToyDecoder, ToyImageEncoder


def test_celeba_adapter_on_synthetic_celeba_shaped_files(tmp_path):
    import celeba_adapter as ca
    rng = np.random.default_rng(0)
    n = 90
    names = [f"{i + 1:06d}.jpg" for i in range(n)]
    os.makedirs(tmp_path / "img")
    for nm in names:
        Image.fromarray(rng.integers(0, 255, (218, 178, 3), dtype=np.uint8)).save(tmp_path / "img" / nm)
    part = np.r_[np.zeros(60, int), np.ones(15, int), np.full(15, 2)]
    ident = np.r_[np.arange(60) // 3, 100 + np.arange(15) // 3, 200 + np.arange(15) // 3]
    ident[60] = ident[0]                                       # one val image shares a person with train: the adapter must drop it
    attrs = {a: np.where(rng.random(n) < .5, 1, -1) for a in ca.PRIVACY_PRESERVE}
    attrs["Smiling"][:4], attrs["Male"][:4] = [-1, -1, 1, 1], [-1, 1, -1, 1]
    attrs["Smiling"][60:64], attrs["Male"][60:64] = [-1, -1, 1, 1], [-1, 1, -1, 1]
    pd.DataFrame({"image_id": names, **attrs}).to_csv(tmp_path / "attr.csv", index=False)
    pd.DataFrame({"image_id": names, "partition": part}).to_csv(tmp_path / "part.csv", index=False)
    with open(tmp_path / "identity.txt", "w") as f:
        f.writelines(f"{nm} {i}\n" for nm, i in zip(names, ident))
    tr, va = ca.load_celeba_splits(str(tmp_path / "attr.csv"), str(tmp_path / "img"), str(tmp_path / "part.csv"), str(tmp_path / "identity.txt"),
                                   attributes=["Young"], resolution=16)
    assert len(tr) == 60 and len(va) == 14 and "000061.jpg" not in va.ids
    assert tr.target_names == ("not Smiling", "Smiling") and tr.label_columns == ["Smiling", "Male", "Young"]
    assert tr.load_u8().shape == (60, 3, 16, 16)                                    # 218x178 -> centre 178 crop -> resize
    meta = ca.celeba_metadata(str(tmp_path / "attr.csv"), str(tmp_path / "img"), identity_path=str(tmp_path / "identity.txt"),
                              attributes=ca.PRIVACY_PRESERVE)
    ds = ca.celeba_dataset_config(meta, str(tmp_path / "img"), attributes=["Eyeglasses", "Young", "Blond_Hair"]).load(resolution=16)
    assert ds.label_columns == ["Smiling", "Male", "Eyeglasses", "Young", "Blond_Hair"] and ds.identity is not None
    cfg = ca.celeba_privacy_config()
    assert cfg.selection == "v2" and list(cfg.match_columns) == ca.PRIVACY_MATCH
    with pytest.raises(ValueError, match="not found"):
        ca.celeba_metadata(str(tmp_path / "attr.csv"), str(tmp_path / "img"), attributes=["Nope"])
    with open(tmp_path / "attr.txt", "w") as f:            # official whitespace-separated layout
        f.write(f"{n}\nSmiling Male\n")
        f.writelines(f"{nm} {a} {b}\n" for nm, a, b in zip(names, attrs["Smiling"], attrs["Male"]))
    assert (ca.celeba_metadata(str(tmp_path / "attr.txt"), str(tmp_path / "img"))["Smiling"] == attrs["Smiling"]).all()


def _isic_files(tmp_path, n_pat=16, per=6):
    rng = np.random.default_rng(1)
    rows = []
    os.makedirs(tmp_path / "jpg")
    for p in range(n_pat):
        sex = "female" if p % 2 else "male"
        for k in range(per):
            name = f"ISIC_{p:03d}{k:02d}"
            rows.append({"image_name": name, "patient_id": f"IP_{p:04d}", "sex": sex, "age_approx": 45 + 10 * (p % 3),
                         "anatom_site_general_challenge": ["torso", "lower extremity", "upper extremity", "head/neck", np.nan][k % 5],
                         "target": int(k == 0 and p % 3 == 0), "tfrecord": -1 if (p == 0 and k == per - 1) else 0})
            Image.fromarray(rng.integers(0, 255, (40, 40, 3), dtype=np.uint8)).save(tmp_path / "jpg" / f"{name}.jpg")
    rows.append({"image_name": "ISIC_nosex", "patient_id": "IP_9999", "sex": np.nan, "age_approx": 50, "anatom_site_general_challenge": "torso",
                 "target": 0, "tfrecord": 0})
    pd.DataFrame(rows).to_csv(tmp_path / "train.csv", index=False)


def test_isic_adapter_on_synthetic_isic_shaped_files(tmp_path):
    import isic_adapter as ia
    _isic_files(tmp_path)
    meta = ia.isic_metadata(str(tmp_path / "train.csv"), str(tmp_path / "jpg"))
    assert len(meta) == 16 * 6 - 1                                       # duplicate (tfrecord -1) and missing-sex rows removed
    assert set(meta.columns) == {"path", "patient_id", "melanoma", "female", "age60", *ia.SITES}
    assert meta.loc[meta["path"] == "ISIC_00000.jpg", "melanoma"].item() == 1 and meta["site_torso"].sum() > 0
    capped = ia.cap_images_per_patient(meta, max_images=3)
    assert capped.groupby("patient_id").size().max() <= 3 and capped["melanoma"].sum() == meta["melanoma"].sum()   # melanomas always kept
    dc = ia.isic_dataset_config(meta, str(tmp_path / "jpg"))
    ds = dc.load(resolution=32)
    assert ds.label_columns == ["melanoma", "female", "age60", *ia.SITES] and ds.identity_counts().size == 16
    pc = ia.isic_privacy_config(min_group_size=2, epochs=3, batch=32, device="cpu", image_resolution=32)
    assert list(pc.identity_any_columns) == ["melanoma"] and pc.selection == "v3"
    g = FairSyntheticGenerator("privacy", dc, privacy=pc, semantic_encoder=ToyImageEncoder(), decoder=ToyDecoder(), device="cpu")
    rep = g.fit()
    assert rep.stages["privacy"]["match_columns"] == ["melanoma", "female", "age60"]
