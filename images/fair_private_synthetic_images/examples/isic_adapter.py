"""ISIC 2020 ADAPTER (example, optional): maps the SIIM-ISIC 2020 ``train.csv`` (as in the Kaggle release
``cdeotte/jpeg-melanoma-256x256``) onto the generic interfaces, with the ISIC notebook's settings. Nothing in the library imports it.

Reads LOCAL files only (no Kaggle credentials, no downloads): ``train.csv`` and the folder of ``<image_name>.jpg`` files.
ISIC 2020 is CC BY-NC 4.0 (non-commercial use only).

Notebook choices reproduced (all overridable):
  * duplicates (tfrecord == -1) and rows without sex / age are dropped
  * labels: melanoma (target), female, age60 (= age_approx >= 60), body-site one-hots (torso, lower / upper extremity, head/neck)
  * privacy unit = PATIENT (patient_id); new patients match melanoma status (identity-level "any melanoma photo") / sex / age band
  * PrivacyConfig.isic_v3, KandinskyDecoder(20 steps, export 256 px), ResNet-50 + metric-head re-identification attacker
  * optional cap of 40 photos per patient that always keeps the patient's melanoma photos (``cap_images_per_patient``)
For the FAIRNESS modes choose ONE sensitive column (e.g. ``sensitive=["female"]``); privacy can preserve both female and age60.
"""
from __future__ import annotations

import os
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from fair_private_synthetic_images import DatasetConfig, KandinskyDecoder, MetricHeadAttacker, PrivacyConfig

SITES = {"site_torso": "torso", "site_lower_ext": "lower extremity", "site_upper_ext": "upper extremity", "site_head_neck": "head/neck"}


def isic_metadata(train_csv: str, image_dir: Optional[str] = None, check_files: bool = True) -> pd.DataFrame:
    meta = pd.read_csv(train_csv)
    needed = {"image_name", "patient_id", "sex", "age_approx", "anatom_site_general_challenge", "target"}
    if not needed <= set(meta.columns):
        raise ValueError(f"{train_csv} lacks ISIC 2020 columns {sorted(needed - set(meta.columns))}")
    if "tfrecord" in meta.columns:
        meta = meta[meta["tfrecord"] != -1]                # duplicate photos in this release
    meta = meta[meta["sex"].notna() & meta["age_approx"].notna()].copy()
    site = meta["anatom_site_general_challenge"].fillna("unknown")
    out = pd.DataFrame({"path": meta["image_name"].astype(str) + ".jpg", "patient_id": meta["patient_id"].astype(str),
                        "melanoma": meta["target"].astype(int), "female": (meta["sex"] == "female").astype(int),
                        "age60": (meta["age_approx"] >= 60).astype(int)})
    for col, value in SITES.items():
        out[col] = (site == value).astype(int).to_numpy()
    if check_files and image_dir is not None:
        exists = out["path"].map(lambda p: os.path.isfile(os.path.join(image_dir, p)))
        out = out[exists.to_numpy()]
    return out.reset_index(drop=True)


def cap_images_per_patient(meta: pd.DataFrame, max_images: int = 40, seed: int = 42) -> pd.DataFrame:
    """ISIC notebook: prolific patients are subsampled to ``max_images`` photos; their melanoma photos are always kept."""
    rng = np.random.RandomState(seed)
    keep = []
    for _, idx in meta.groupby("patient_id").indices.items():
        idx = rng.permutation(idx)
        mel = idx[meta["melanoma"].to_numpy()[idx] == 1]
        ben = idx[meta["melanoma"].to_numpy()[idx] == 0][:max(0, max_images - len(mel))]
        keep += list(mel) + list(ben)
    return meta.iloc[np.sort(keep)].reset_index(drop=True)


def isic_dataset_config(meta: pd.DataFrame, image_dir: str, sensitive: Sequence[str] = ("female", "age60"), sites: bool = True, **kw) -> DatasetConfig:
    return DatasetConfig(image_root=image_dir, metadata_path=meta, path_column="path", target_column="melanoma", sensitive_columns=list(sensitive),
                         attribute_columns=list(SITES) if sites else [], identity_column="patient_id", **kw)


def isic_privacy_config(sensitive: Sequence[str] = ("female", "age60"), **overrides) -> PrivacyConfig:
    return PrivacyConfig.isic_v3(**{"identity_any_columns": ["melanoma"], "match_columns": ["melanoma", *sensitive], **overrides})


def isic_decoder(**kw) -> KandinskyDecoder:
    return KandinskyDecoder(**{"num_inference_steps": 20, "export_size": 256, **kw})


def isic_attacker(epochs: int = 40) -> MetricHeadAttacker:
    """ResNet-50 (ImageNet) features + CosFace metric head trained on the training patients (downloads torchvision weights)."""
    from fair_private_synthetic_images import TorchvisionResNetEmbedder
    return MetricHeadAttacker(TorchvisionResNetEmbedder(), "ResNet-50 metric head", independent=True, epochs=epochs)
