"""Build and load a CUSTOM dataset through the generic interfaces (no CelebA / ISIC, no downloads).

Writes a small image folder + metadata.csv of synthetic "people" (identity = a colour field; target = a bright disk; sensitive = a red tint,
identity-level and correlated with the target; extra attribute = a stripe), then shows the three ways of feeding data to the library:

    1. DatasetConfig + metadata CSV (what train.py uses)
    2. an image directory with class sub-folders (target only)
    3. any map-style torch Dataset returning (image, {label: value})

    python examples/custom_dataset.py --out work/custom
"""
import argparse
import os

import numpy as np
from PIL import Image

from fair_private_synthetic_images import DatasetConfig, ImageDataset, setup_logging, split_dataset
from fair_private_synthetic_images.toy import make_identity_arrays


def make_folder(out: str, n_ids: int = 30, per_id: int = 8, res: int = 48, seed: int = 0) -> str:
    imgs, meta = make_identity_arrays(n_ids, per_id, res, seed)
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    for im, f in zip(imgs, meta["file"]):
        Image.fromarray(im.transpose(1, 2, 0)).save(os.path.join(out, "images", f))
    path = os.path.join(out, "metadata.csv")
    meta.to_csv(path, index=False)
    for t in ("yes", "no"):                                   # the same images in a class-folder layout (target only)
        os.makedirs(os.path.join(out, "by_class", t), exist_ok=True)
    for im, f, t in zip(imgs, meta["file"], meta["has_disk"]):
        Image.fromarray(im.transpose(1, 2, 0)).save(os.path.join(out, "by_class", t, f))
    return path


def dataset_config(out: str) -> DatasetConfig:
    return DatasetConfig(image_root=os.path.join(out, "images"), metadata_path=os.path.join(out, "metadata.csv"), path_column="file",
                         target_column="has_disk", sensitive_columns=["tint"], attribute_columns=["stripe"], identity_column="subject",
                         positive_values={"has_disk": "yes", "tint": "red"})   # strings need an explicit positive value; 0/1, -1/+1 are inferred


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="work/custom"); ap.add_argument("--ids", type=int, default=30)
    a = ap.parse_args()
    setup_logging("WARNING")
    make_folder(a.out, a.ids)
    ds = dataset_config(a.out).load(resolution=32)
    rep = ds.validate()
    print("1) metadata:", len(ds), "images,", ds.identity_counts().size, "identities, labels", ds.label_columns,
          "| counts [target x sensitive]", rep.counts.tolist(), "| label gap %.2f" % rep.label_gap)
    train, val, test = split_dataset(ds, (0.7, 0.15, 0.15), seed=0)          # whole identities go to exactly one split
    print("   identity-disjoint split:", len(train), len(val), len(test), "| shared identities:",
          len(set(train.identity) & set(test.identity)) + len(set(train.identity) & set(val.identity)))
    folder = DatasetConfig(image_root=os.path.join(a.out, "by_class"), layout="class_folders", positive_values={"target": "yes"}).load(32)
    print("2) class folders:", len(folder), "images, target names", folder.target_names, "(no sensitive / identity labels: fairness and "
          "privacy modes would refuse this dataset)")

    class MyDataset:                                                       # stands in for any torch Dataset you already have
        def __init__(self, base): self.base = base
        def __len__(self): return 24
        def __getitem__(self, i):
            x, t, s = self.base[i]
            return x, {"label": t, "group": s, "person": str(self.base.identity[i])}
    wrapped = ImageDataset.from_torch_dataset(MyDataset(ds), "label", ["group"], "person", resolution=32)
    print("3) torch Dataset:", len(wrapped), "images, labels", wrapped.label_columns, "identity", wrapped.identity is not None)
