"""CelebA ADAPTER (example, optional): maps CelebA's annotation files onto the generic interfaces. Nothing in the library imports it.

Reads LOCAL files only (never downloads, no Kaggle credentials):
  * list_attr_celeba.csv (Kaggle: image_id + 40 attributes in -1/+1) or the official whitespace-separated list_attr_celeba.txt
  * list_eval_partition.csv (image_id, partition 0/1/2)            [optional]
  * identity_CelebA.txt ("<image>.jpg <identity>" per line)        [needed for privacy and identity-disjoint splits]
  * the folder with the .jpg images (178 x 218; the notebooks used the 178 x 178 centre square)

Notebook settings reproduced here as presets (choose any binary attributes instead):
  fairness notebook  target Smiling, sensitive Male
  privacy notebook   preserved Smiling / Eyeglasses / Young / Blond_Hair / Male; new identities match Male / Young / Blond_Hair;
                     PrivacyConfig.celeba_v2; FaceNet (VGGFace2) as the independent face-recognition attacker
Experiment-specific selection logic of the notebooks (controlled-bias subsets, 100-person evaluation sampling) is not reproduced.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from fair_private_synthetic_images import DatasetConfig, ImageDataset, PrivacyConfig, assert_disjoint
from fair_private_synthetic_images.evaluation.privacy import IdentityAttacker

PRIVACY_PRESERVE = ["Smiling", "Eyeglasses", "Young", "Blond_Hair", "Male"]
PRIVACY_MATCH = ["Male", "Young", "Blond_Hair"]


def read_attr_table(attr_path: str) -> pd.DataFrame:
    if attr_path.endswith(".csv"):
        return pd.read_csv(attr_path)
    df = pd.read_csv(attr_path, sep=r"\s+", skiprows=1, engine="python")   # line 1 = count, line 2 = names, then "<image> v1 v2 ..."
    return df.reset_index().rename(columns={"index": "image_id"})


def celeba_metadata(attr_path: str, image_dir: str, partition_path: Optional[str] = None, identity_path: Optional[str] = None,
                    attributes: Sequence[str] = ("Smiling", "Male")) -> pd.DataFrame:
    """One row per image: ``path`` + the requested attribute columns (values -1/+1, inferred as binary by the library)
    [+ ``identity`` and ``partition`` when the files are given]."""
    df = read_attr_table(attr_path)
    missing = [c for c in ("image_id", *attributes) if c not in df.columns]
    if missing:
        raise ValueError(f"{missing} not found in {attr_path}; available attributes: {list(df.columns)[:12]}...")
    out = pd.DataFrame({"path": df["image_id"].astype(str), **{a: df[a].to_numpy() for a in attributes}})
    if partition_path:
        part = pd.read_csv(partition_path, sep=None, engine="python")
        part.columns = ["image_id", "partition"][:len(part.columns)]
        out["partition"] = out["path"].map(dict(zip(part["image_id"], part["partition"])))
        if out["partition"].isna().any():
            raise ValueError("some images have no partition entry")
    if identity_path:
        ident = pd.read_csv(identity_path, sep=r"\s+", header=None, names=["image_id", "identity"], engine="python")
        out["identity"] = out["path"].map(dict(zip(ident["image_id"], ident["identity"])))
        if out["identity"].isna().any():
            raise ValueError("some images have no identity annotation")
    return out


def enforce_identity_disjoint(meta: pd.DataFrame) -> pd.DataFrame:
    """Official-partition priority: val/test images of people who also appear in a higher-priority split are dropped."""
    train_people = set(meta.loc[meta.partition == 0, "identity"])
    drop = (meta.partition != 0) & meta["identity"].isin(train_people)
    val_people = set(meta.loc[(meta.partition == 1) & ~drop, "identity"])
    drop |= (meta.partition == 2) & meta["identity"].isin(val_people)
    return meta[~drop].reset_index(drop=True)


def celeba_dataset_config(meta: pd.DataFrame, image_dir: str, target: str = "Smiling", sensitive: Sequence[str] = ("Male",),
                          attributes: Sequence[str] = (), **kw) -> DatasetConfig:
    return DatasetConfig(image_root=image_dir, metadata_path=meta, path_column="path", target_column=target, sensitive_columns=list(sensitive),
                         attribute_columns=list(attributes), identity_column="identity" if "identity" in meta.columns else None, center_crop=178, **kw)


def celeba_privacy_config(**overrides) -> PrivacyConfig:
    """The CelebA privacy notebook's settings (use with target='Smiling', sensitive=['Male'], attributes=['Eyeglasses','Young','Blond_Hair'])."""
    return PrivacyConfig.celeba_v2(**{"preserve_columns": PRIVACY_PRESERVE, "match_columns": PRIVACY_MATCH, **overrides})


def load_celeba_splits(attr_path: str, image_dir: str, partition_path: str, identity_path: Optional[str] = None, target_attr: str = "Smiling",
                       sensitive_attr: str = "Male", attributes: Sequence[str] = (), n_train: Optional[int] = None, n_val: Optional[int] = None,
                       seed: int = 0, resolution: int = 128) -> Tuple[ImageDataset, ImageDataset]:
    """(train, validation) from the official partitions (optionally sub-sampled), identity-disjoint when identities are given."""
    meta = celeba_metadata(attr_path, image_dir, partition_path, identity_path, (target_attr, sensitive_attr, *attributes))
    if identity_path:
        meta = enforce_identity_disjoint(meta)
    parts = []
    for p, n in ((0, n_train), (1, n_val)):
        m = meta[meta.partition == p]
        parts.append(m.sample(n, random_state=seed) if n and n < len(m) else m)
    out = []
    for p in parts:
        ds = ImageDataset.from_metadata(p.reset_index(drop=True), image_root=image_dir, target_column=target_attr, sensitive_columns=[sensitive_attr],
                                        attribute_columns=list(attributes), path_column="path", identity_column="identity" if identity_path else None,
                                        resolution=resolution, center_crop=178, target_names=(f"not {target_attr}", target_attr),
                                        sensitive_names=(f"not {sensitive_attr}", sensitive_attr))
        out.append(ds)
    assert_disjoint(train=out[0], validation=out[1])
    return out[0], out[1]


class FaceNetAttacker(IdentityAttacker):
    """The CelebA notebook's independent attacker: MTCNN face detection + FaceNet (InceptionResnetV1, VGGFace2), unit-norm embeddings,
    central-crop fallback when no face is found. Needs ``pip install facenet-pytorch --no-deps`` and downloads its weights.
    NOT exercised by this repository's tests (no network / weights in the build environment)."""
    name, independent = "FaceNet (VGGFace2)", True

    def __init__(self, device: Optional[str] = None):
        import torch
        from facenet_pytorch import MTCNN, InceptionResnetV1
        self.torch, self.device = torch, torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.mtcnn = MTCNN(image_size=160, margin=20, select_largest=True, post_process=True, device=self.device)
        self.net = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)
        self.detected = None

    def embed(self, images_u8):
        import torchvision.transforms.functional as TF
        from PIL import Image
        torch, faces, found = self.torch, [], []
        for x in images_u8:
            im = Image.fromarray(x.permute(1, 2, 0).numpy())
            try:
                f = self.mtcnn(im)
            except Exception:  # noqa: BLE001 - notebook behaviour: any detector failure -> fallback crop
                f = None
            found.append(f is not None)
            if f is None:
                w, h = im.size
                crop = im.crop((int(0.14 * w), int(0.20 * h), int(0.86 * w), int(0.92 * h))).resize((160, 160), Image.BILINEAR)
                f = (TF.to_tensor(crop) * 255 - 127.5) / 128.0
            faces.append(f.cpu().float())
        with torch.no_grad():
            E = torch.cat([self.net(torch.stack(faces[i:i + 64]).to(self.device)).float().cpu() for i in range(0, len(faces), 64)])
        self.detected = np.array(found)
        return torch.nn.functional.normalize(E, dim=1).numpy()
