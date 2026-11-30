"""Generic image-dataset interface: metadata (CSV / DataFrame) or in-memory arrays -> validated binary (target, sensitive) dataset.

Nothing here knows about any particular dataset. Datasets are described by a table with one row per image:

    path column       relative (to ``image_root``) or absolute file path
    target column     binary label Y (the attribute downstream classifiers should predict)
    sensitive columns binary protected attribute(s) S (fairness modes: exactly one; privacy: any number, may be none)
    [identity column] subject / identity / patient id (required for privacy; used for identity-disjoint splits)
    [attribute cols]  further binary attributes the privacy mechanism should preserve
    [any other columns are kept in ``dataset.metadata``]

Conventions used everywhere in the library:  target = 1 and sensitive = 1 are the "positive" values you choose via
``positive_target`` / ``positive_sensitive``;  cell (group) index  g = 2 * target + sensitive.
Only BINARY label columns are supported; anything else is rejected with an error (one-hot encode categorical attributes yourself).
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .utils import DataValidationError, logger

CELLS = (0, 1, 2, 3)  # g = 2 * target + sensitive


def cell_index(target, sensitive):
    return 2 * np.asarray(target, dtype=int) + np.asarray(sensitive, dtype=int)


def cell_name(g: int, target_names=("target=0", "target=1"), sensitive_names=("s=0", "s=1")) -> str:
    t, s = divmod(int(g), 2)
    return f"{target_names[t]} | {sensitive_names[s]}"


# ------------------------------------------------------------------------------------------------ label normalisation
def to_binary(values: pd.Series, name: str, positive=None, kind: str = "target") -> Tuple[np.ndarray, tuple]:
    """Map a column to {0, 1}. Returns (array, (value_for_0, value_for_1)). Rejects missing values and anything that is not binary."""
    if values.isna().any():
        bad = values.index[values.isna()][:5].tolist()
        raise DataValidationError(f"column {name!r} has {int(values.isna().sum())} missing labels (first rows: {bad}). "
                                  "Drop or fill them explicitly; the library will not guess labels.")
    uniq = pd.unique(values)
    if len(uniq) > 2:
        raise DataValidationError(f"column {name!r} has {len(uniq)} distinct values {list(uniq)[:6]}; only BINARY attributes are supported "
                                  "(multiclass targets / multi-group sensitive attributes are not implemented).")
    if len(uniq) < 2:
        raise DataValidationError(f"column {name!r} has a single value {list(uniq)}; both classes/groups must be present.")
    if positive is not None:
        if positive not in set(uniq.tolist()):
            raise DataValidationError(f"positive value {positive!r} for column {name!r} does not occur in the data (values: {list(uniq)})")
        arr = (values == positive).to_numpy().astype(int)
        neg = [u for u in uniq if u != positive][0]
        return arr, (neg, positive)
    u = set(uniq.tolist())
    if u <= {0, 1} or u <= {False, True}:
        return values.to_numpy().astype(int), (0, 1)
    if u <= {-1, 1}:
        return (values.to_numpy() == 1).astype(int), (-1, 1)
    raise DataValidationError(f"cannot infer which value of column {name!r} ({sorted(map(str, u))}) is the positive class (1). "
                              f"Pass positive_values={{{name!r}: <value meaning 1>}} explicitly.")


@dataclass
class DatasetReport:
    n: int
    counts: np.ndarray                 # (2, 2) images per [target, sensitive]
    warnings: List[str] = field(default_factory=list)

    @property
    def prevalence(self) -> float:           # P(target = 1)
        return float(self.counts[1].sum() / self.n)

    @property
    def sensitive_share(self) -> float:      # P(sensitive = 1)
        return float(self.counts[:, 1].sum() / self.n)

    @property
    def label_gap(self) -> float:            # |P(Y=1 | S=1) - P(Y=1 | S=0)|
        p = [self.counts[1, s] / max(self.counts[:, s].sum(), 1) for s in (0, 1)]
        return float(abs(p[1] - p[0]))

    def to_dict(self) -> dict:
        return {"n": self.n, "counts_target_by_sensitive": self.counts.tolist(), "P(target=1)": self.prevalence,
                "P(sensitive=1)": self.sensitive_share, "label_gap": self.label_gap, "warnings": list(self.warnings)}


class ImageDataset(Dataset):
    """Validated image dataset. Build it with :meth:`from_metadata` (files on disk), :meth:`from_arrays` (in memory),
    :meth:`from_class_folders` (``root/<target value>/*``) or :meth:`from_torch_dataset` (any map-style torch Dataset).

    Label columns kept in ``metadata``: ``target`` (binary), ``sensitive`` (= the FIRST sensitive column, or 0 if there is none),
    ``identity`` (if given), and ``bin:<name>`` for every binary label column (target, all sensitive columns, all attribute columns).
    """

    def __init__(self, metadata: pd.DataFrame, image_root: Optional[str] = None, images_u8: Optional[torch.Tensor] = None,
                 resolution: int = 128, center_crop: Optional[int] = None,
                 target_names: Sequence[str] = ("target=0", "target=1"), sensitive_names: Sequence[str] = ("s=0", "s=1"),
                 value_maps: Optional[dict] = None, target_column: str = "target", sensitive_columns: Sequence[str] = ("sensitive",),
                 attribute_columns: Sequence[str] = ()):
        needed = {"image_id", "target", "sensitive"}
        if not needed <= set(metadata.columns):
            raise DataValidationError(f"metadata needs columns {sorted(needed)}")
        if images_u8 is None and "path" not in metadata.columns:
            raise DataValidationError("a file-based dataset needs a 'path' column")
        if images_u8 is not None and len(images_u8) != len(metadata):
            raise DataValidationError("images_u8 and metadata have different lengths")
        self.metadata = metadata.reset_index(drop=True)
        self.image_root, self._images_u8 = image_root, images_u8
        self.resolution, self.center_crop = int(resolution), center_crop
        self.target_names, self.sensitive_names = tuple(target_names), tuple(sensitive_names)
        self.value_maps = value_maps or {}
        self.target_column, self.sensitive_columns = target_column, tuple(sensitive_columns)
        self.attribute_columns = tuple(attribute_columns)
        for c in (self.target_column, *self.sensitive_columns, *self.attribute_columns):
            if f"bin:{c}" not in self.metadata.columns:
                self.metadata[f"bin:{c}"] = (self.metadata["target"] if c == self.target_column else
                                             self.metadata["sensitive"] if self.sensitive_columns and c == self.sensitive_columns[0] else None)
                if self.metadata[f"bin:{c}"].isna().any():
                    raise DataValidationError(f"no binary values stored for column {c!r}")

    # ---------------------------------------------------------------- construction
    @classmethod
    def from_metadata(cls, metadata_path: Union[str, os.PathLike, pd.DataFrame, None] = None, image_root: Optional[str] = None,
                      target_column: str = "target", sensitive_columns: Union[str, Sequence[str], None] = None, path_column: str = "path",
                      identity_column: Optional[str] = None, attribute_columns: Sequence[str] = (), positive_values: Optional[dict] = None,
                      target_names: Optional[Sequence[str]] = None, sensitive_names: Optional[Sequence[str]] = None,
                      resolution: int = 128, center_crop: Optional[int] = None, check_files: bool = True,
                      metadata: Optional[pd.DataFrame] = None, sensitive_column: Optional[str] = None,
                      positive_target=None, positive_sensitive=None) -> "ImageDataset":
        """Read a metadata table (CSV path or DataFrame). ``sensitive_column`` / ``positive_target`` / ``positive_sensitive`` are
        single-attribute shorthands for ``sensitive_columns=[...]`` / ``positive_values={...}``."""
        src = metadata if metadata is not None else metadata_path
        if src is None:
            raise DataValidationError("pass metadata_path (CSV) or a DataFrame")
        df = src.copy() if isinstance(src, pd.DataFrame) else pd.read_csv(src)
        sens = _as_list(sensitive_columns) + ([sensitive_column] if sensitive_column else [])
        attrs = list(attribute_columns)
        pos = dict(positive_values or {})
        if positive_target is not None:
            pos[target_column] = positive_target
        if positive_sensitive is not None:
            if not sens:
                raise DataValidationError("positive_sensitive given but no sensitive column")
            pos[sens[0]] = positive_sensitive
        unknown_pos = set(pos) - {target_column, *sens, *attrs}
        if unknown_pos:
            raise DataValidationError(f"positive_values given for columns that are not label columns: {sorted(unknown_pos)}")
        for col in [path_column, target_column, *sens, *attrs] + ([identity_column] if identity_column else []):
            if col not in df.columns:
                raise DataValidationError(f"column {col!r} not found in metadata (columns: {list(df.columns)[:20]})")
        if df[path_column].isna().any():
            raise DataValidationError(f"{int(df[path_column].isna().sum())} rows have no image path")
        if df[path_column].duplicated().any():
            logger.warning("%d duplicated image paths in metadata", int(df[path_column].duplicated().sum()))
        if identity_column and df[identity_column].isna().any():
            raise DataValidationError(f"identity column {identity_column!r} has {int(df[identity_column].isna().sum())} missing values")
        meta = df.copy()  # all user columns are kept as extra metadata
        vmaps = {}
        for col, kind in [(target_column, "target")] + [(c, "sensitive") for c in sens] + [(c, "attribute") for c in attrs]:
            arr, vals = to_binary(df[col], col, pos.get(col), kind)
            meta[f"bin:{col}"], vmaps[col] = arr, vals
        paths = df[path_column].astype(str)
        full = paths if image_root is None else paths.map(lambda p: p if os.path.isabs(p) else os.path.join(image_root, p))
        if check_files:
            missing = [p for p in full if not os.path.isfile(p)]
            if missing:
                raise DataValidationError(f"{len(missing)} of {len(full)} image files do not exist (first: {missing[:5]}). "
                                          "Check `image_root` and the path column.")
        meta["image_id"] = paths.to_numpy()
        meta["path"] = full.to_numpy()
        meta["target"] = meta[f"bin:{target_column}"]
        meta["sensitive"] = meta[f"bin:{sens[0]}"] if sens else 0
        if identity_column:
            meta["identity"] = df[identity_column].to_numpy()
        tv = vmaps[target_column]
        sv = vmaps[sens[0]] if sens else (0, 1)
        return cls(meta, image_root=image_root, resolution=resolution, center_crop=center_crop,
                   target_names=target_names or (f"{target_column}={tv[0]}", f"{target_column}={tv[1]}"),
                   sensitive_names=sensitive_names or ((f"{sens[0]}={sv[0]}", f"{sens[0]}={sv[1]}") if sens else ("s=0", "s=1")),
                   value_maps={"target": tv, "sensitive": sv, **vmaps}, target_column=target_column, sensitive_columns=sens,
                   attribute_columns=attrs)

    @classmethod
    def from_arrays(cls, images, target, sensitive=None, identity=None, ids: Optional[Sequence[str]] = None, resolution: Optional[int] = None,
                    extra: Optional[pd.DataFrame] = None, attributes: Optional[Dict[str, Sequence]] = None, target_column: str = "target",
                    sensitive_column: str = "sensitive", **kw) -> "ImageDataset":
        """In-memory dataset. ``images``: uint8 array/tensor (N, 3, H, W) or (N, H, W, 3). target / sensitive / attributes: binary arrays
        (0/1 or -1/+1). ``sensitive`` may be None (privacy / mode "none" only) or a dict {column: values} for several sensitive attributes."""
        x = torch.as_tensor(np.asarray(images))
        if x.ndim != 4:
            raise DataValidationError("images must be a 4-D array (N, 3, H, W) or (N, H, W, 3)")
        if x.shape[1] != 3 and x.shape[-1] == 3:
            x = x.permute(0, 3, 1, 2)
        if x.shape[1] != 3:
            raise DataValidationError(f"images must have 3 channels, got shape {tuple(x.shape)}")
        if x.dtype != torch.uint8:
            raise DataValidationError(f"images must be uint8 in [0, 255], got {x.dtype}")
        n = len(x)
        sens = {} if sensitive is None else (dict(sensitive) if isinstance(sensitive, dict) else {sensitive_column: sensitive})
        attrs = dict(attributes or {})
        pos_t, pos_s = kw.pop("positive_target", None), kw.pop("positive_sensitive", None)
        meta = pd.DataFrame({"image_id": list(ids) if ids is not None else [f"array_{i}" for i in range(n)]})
        vmaps = {}
        for j, (col, vals, kind) in enumerate([(target_column, target, "target")] + [(c, v, "sensitive") for c, v in sens.items()] +
                                              [(c, v, "attribute") for c, v in attrs.items()]):
            if len(vals) != n:
                raise DataValidationError(f"{kind} {col!r} has {len(vals)} values for {n} images (labels and images must have the same length)")
            pos = pos_t if kind == "target" else (pos_s if kind == "sensitive" and col == next(iter(sens), None) else None)
            arr, vm = to_binary(pd.Series(np.asarray(vals)), col, pos, kind)
            meta[f"bin:{col}"], vmaps[col] = arr, vm
            if kind == "attribute" or (kind == "sensitive" and col != next(iter(sens))):
                meta[col] = np.asarray(vals)
        meta["target"] = meta[f"bin:{target_column}"]
        meta["sensitive"] = meta[f"bin:{next(iter(sens))}"] if sens else 0
        if identity is not None:
            if len(identity) != n:
                raise DataValidationError("identity has a different length than images")
            if pd.isna(pd.Series(np.asarray(identity, dtype=object))).any():
                raise DataValidationError("identity has missing values")
            meta["identity"] = np.asarray(identity)
        if extra is not None:
            for c in extra.columns:
                meta[c] = extra[c].to_numpy()
        sv = vmaps[next(iter(sens))] if sens else (0, 1)
        return cls(meta, images_u8=x.contiguous(), resolution=resolution or x.shape[-1],
                   value_maps={"target": vmaps[target_column], "sensitive": sv, **vmaps}, target_column=target_column,
                   sensitive_columns=list(sens), attribute_columns=list(attrs), **kw)

    @classmethod
    def from_class_folders(cls, root: str, positive_target=None, extensions=(".png", ".jpg", ".jpeg", ".bmp", ".webp"), **kw) -> "ImageDataset":
        """``root/<value>/<image>``: exactly two sub-folders, the folder name is the (binary) target. No sensitive / identity labels."""
        if not os.path.isdir(root):
            raise DataValidationError(f"image folder {root!r} does not exist")
        classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
        if len(classes) != 2:
            raise DataValidationError(f"class-folder layout needs exactly 2 sub-folders (binary target), found {classes}")
        rows = [{"path": os.path.join(c, f), "target": c} for c in classes for f in sorted(os.listdir(os.path.join(root, c)))
                if f.lower().endswith(tuple(extensions))]
        if not rows:
            raise DataValidationError(f"no images with extensions {extensions} under {root!r}")
        return cls.from_metadata(pd.DataFrame(rows), image_root=root, target_column="target", path_column="path",
                                 positive_values={"target": positive_target} if positive_target is not None else None, **kw)

    @classmethod
    def from_torch_dataset(cls, dataset, target_key: str = "target", sensitive_keys: Sequence[str] = (), identity_key: Optional[str] = None,
                           attribute_keys: Sequence[str] = (), resolution: int = 128, center_crop: Optional[int] = None,
                           positive_values: Optional[dict] = None) -> "ImageDataset":
        """Wrap any map-style torch Dataset whose items are ``(image, labels)`` with ``labels`` a dict. ``image``: PIL image, uint8 HWC/CHW
        array, or float CHW tensor in [0, 1]. Images are centre-square-cropped, resized to ``resolution`` and held in memory."""
        from PIL import Image
        imgs, rows = [], []
        for i in range(len(dataset)):
            item = dataset[i]
            if not (isinstance(item, (tuple, list)) and len(item) == 2 and isinstance(item[1], dict)):
                raise DataValidationError("from_torch_dataset expects items (image, {label_name: value, ...})")
            im, lab = item
            if isinstance(im, Image.Image):
                arr = np.array(im.convert("RGB"))
            else:
                t = torch.as_tensor(np.asarray(im))
                if t.dtype.is_floating_point:
                    t = (t.clamp(0, 1) * 255).round().to(torch.uint8)
                arr = t.numpy() if t.shape[-1] == 3 else t.permute(1, 2, 0).numpy()
            imgs.append(torch.from_numpy(np.array(_pil_prepare(Image.fromarray(arr.astype(np.uint8)), resolution, center_crop))).permute(2, 0, 1))
            rows.append(lab)
        lab = pd.DataFrame(rows)
        for k in [target_key, *sensitive_keys, *attribute_keys] + ([identity_key] if identity_key else []):
            if k not in lab.columns:
                raise DataValidationError(f"label key {k!r} missing from the dataset items (keys: {list(lab.columns)})")
        pos = positive_values or {}
        return cls.from_arrays(torch.stack(imgs), lab[target_key].to_numpy(),
                               {k: lab[k].to_numpy() for k in sensitive_keys} or None,
                               identity=lab[identity_key].to_numpy() if identity_key else None,
                               attributes={k: lab[k].to_numpy() for k in attribute_keys}, target_column=target_key,
                               positive_target=pos.get(target_key), positive_sensitive=pos.get(sensitive_keys[0]) if sensitive_keys else None,
                               resolution=resolution)

    # ---------------------------------------------------------------- basic access
    def __len__(self) -> int:
        return len(self.metadata)

    @property
    def target(self) -> np.ndarray:
        return self.metadata["target"].to_numpy().astype(int)

    @property
    def sensitive(self) -> np.ndarray:
        return self.metadata["sensitive"].to_numpy().astype(int)

    @property
    def has_sensitive(self) -> bool:
        return len(self.sensitive_columns) > 0

    @property
    def group(self) -> np.ndarray:
        return cell_index(self.target, self.sensitive)

    @property
    def identity(self) -> Optional[np.ndarray]:
        return self.metadata["identity"].to_numpy() if "identity" in self.metadata.columns else None

    @property
    def ids(self) -> List[str]:
        return self.metadata["image_id"].tolist()

    @property
    def label_columns(self) -> List[str]:
        return [self.target_column, *self.sensitive_columns, *self.attribute_columns]

    def binary(self, columns: Sequence[str]) -> np.ndarray:
        """(N, len(columns)) 0/1 matrix of the named label columns (target / sensitive / attribute column names)."""
        missing = [c for c in columns if f"bin:{c}" not in self.metadata.columns]
        if missing:
            raise DataValidationError(f"unknown label column(s) {missing}; known: {self.label_columns}")
        return self.metadata[[f"bin:{c}" for c in columns]].to_numpy().astype(np.int64).reshape(len(self), len(columns))

    def subset(self, indices) -> "ImageDataset":
        idx = np.asarray(indices, dtype=int)
        return ImageDataset(self.metadata.iloc[idx], self.image_root, None if self._images_u8 is None else self._images_u8[torch.as_tensor(idx)],
                            self.resolution, self.center_crop, self.target_names, self.sensitive_names, self.value_maps,
                            self.target_column, self.sensitive_columns, self.attribute_columns)

    def __getitem__(self, i: int):
        img = self.load_u8(self.resolution, self.center_crop, indices=[i])[0].float() / 255
        return img, int(self.target[i]), int(self.sensitive[i])

    # ---------------------------------------------------------------- validation
    def validate(self, min_group_count: int = 10, fair_per_group: Optional[int] = None, require_all_cells: bool = True) -> DatasetReport:
        """Count (target, sensitive) cells. With ``require_all_cells`` (fairness / latent-diffusion stack) every cell must be non-empty
        (the conditional MMD / EO terms and balanced composition are undefined otherwise); warns about small cells and strong imbalance."""
        counts = np.zeros((2, 2), dtype=int)
        np.add.at(counts, (self.target, self.sensitive), 1)
        rep = DatasetReport(n=len(self), counts=counts)
        if counts[0].sum() == 0 or counts[1].sum() == 0:
            raise DataValidationError(f"only one target class present: counts per class {counts.sum(1).tolist()}")
        if require_all_cells:
            if not self.has_sensitive:
                raise DataValidationError("this stage needs a binary sensitive attribute (DatasetConfig.sensitive_columns), none was given")
            empty = [cell_name(2 * t + s, self.target_names, self.sensitive_names) for t in (0, 1) for s in (0, 1) if counts[t, s] == 0]
            if empty:
                raise DataValidationError(f"empty (target, sensitive) group(s): {empty}. All four cells need images: the conditional MMD, the "
                                          f"equalized-odds penalty and group-balanced composition are undefined otherwise. Counts [target x sensitive]: {counts.tolist()}")
        cells = [(t, s) for t in (0, 1) for s in ((0, 1) if self.has_sensitive else (0,))]
        small = {cell_name(2 * t + s, self.target_names, self.sensitive_names): int(counts[t, s]) for t, s in cells if counts[t, s] < min_group_count}
        if small:
            rep.warnings.append(f"very small groups (< {min_group_count} images): {small}; per-group estimates will be noisy")
        if fair_per_group is not None:
            under = {cell_name(2 * t + s, self.target_names, self.sensitive_names): int(counts[t, s]) for t, s in cells if counts[t, s] < fair_per_group}
            if under:
                rep.warnings.append(f"groups smaller than fair_per_group={fair_per_group} are sampled WITH replacement in the estimation batch: {under}")
        if min(rep.prevalence, 1 - rep.prevalence) < 0.05:
            rep.warnings.append(f"strong class imbalance: P(target=1) = {rep.prevalence:.3f}")
        if self.has_sensitive and min(rep.sensitive_share, 1 - rep.sensitive_share) < 0.05:
            rep.warnings.append(f"strongly unbalanced sensitive attribute: P(sensitive=1) = {rep.sensitive_share:.3f}")
        for w in rep.warnings:
            logger.warning(w)
        return rep

    def identity_counts(self) -> pd.Series:
        if self.identity is None:
            raise DataValidationError("the dataset has no identity column")
        return pd.Series(self.identity).value_counts()

    # ---------------------------------------------------------------- pixels
    def load_u8(self, resolution: Optional[int] = None, center_crop: Optional[int] = None, cache_dir: Optional[str] = None,
                indices: Optional[Sequence[int]] = None) -> torch.Tensor:
        """All (or selected) images as a uint8 tensor (N, 3, R, R): [optional centre crop to ``center_crop``] -> centre square crop to the
        shorter side -> bilinear resize to R. Cached on disk if ``cache_dir`` is given (whole dataset only)."""
        res = int(resolution or self.resolution)
        crop = self.center_crop if center_crop is None else center_crop
        idx = np.arange(len(self)) if indices is None else np.asarray(indices, dtype=int)
        if self._images_u8 is not None:
            return _prepare_tensor(self._images_u8[torch.as_tensor(idx)], res, crop)
        cache_path = None
        if cache_dir and indices is None:
            os.makedirs(cache_dir, exist_ok=True)
            key = hashlib.md5(("|".join(self.metadata["path"].astype(str)) + f"|{res}|{crop}").encode()).hexdigest()[:16]
            cache_path = os.path.join(cache_dir, f"u8_{key}.pt")
            if os.path.exists(cache_path):
                return torch.load(cache_path, weights_only=True)
        from PIL import Image
        out = []
        for p in self.metadata["path"].iloc[idx]:
            try:
                with Image.open(p) as im:
                    out.append(torch.from_numpy(np.array(_pil_prepare(im.convert("RGB"), res, crop))).permute(2, 0, 1))
            except DataValidationError:
                raise
            except Exception as e:  # unreadable / corrupt file
                raise DataValidationError(f"cannot read image {p!r}: {type(e).__name__}: {e}") from e
        x = torch.stack(out) if out else torch.zeros((0, 3, res, res), dtype=torch.uint8)
        if cache_path:
            torch.save(x, cache_path)
        return x


def _as_list(x) -> list:
    if x is None:
        return []
    return [x] if isinstance(x, str) else list(x)


def _pil_prepare(im, res: int, crop: Optional[int]):
    from PIL import Image
    w, h = im.size
    if crop is not None:
        if crop > min(w, h):
            raise DataValidationError(f"center_crop={crop} is larger than an image of size {w}x{h}")
        side = crop
    else:
        side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    im = im.crop((left, top, left + side, top + side))
    return im if side == res else im.resize((res, res), Image.BILINEAR)


def _prepare_tensor(x: torch.Tensor, res: int, crop: Optional[int]) -> torch.Tensor:
    _, _, h, w = x.shape
    side = crop if crop is not None else min(h, w)
    if side > min(h, w):
        raise DataValidationError(f"center_crop={crop} is larger than an image of size {w}x{h}")
    top, left = (h - side) // 2, (w - side) // 2
    x = x[:, :, top:top + side, left:left + side]
    if side != res:
        x = torch.nn.functional.interpolate(x.float(), size=(res, res), mode="bilinear", align_corners=False, antialias=True).round().clamp(0, 255).to(torch.uint8)
    return x.contiguous()


# ------------------------------------------------------------------------------------------------ splits
def split_dataset(dataset: ImageDataset, fractions: Sequence[float] = (0.7, 0.15, 0.15), seed: int = 0,
                  group_by_identity: bool = True) -> Tuple[ImageDataset, ...]:
    """Split into len(fractions) disjoint datasets (e.g. train / validation / test).

    * If the dataset has an ``identity`` column and ``group_by_identity`` is True, whole identities are assigned to one split, so no person
      appears in two splits (identity-disjoint). Identities are stratified by (any image target-positive, majority sensitive value);
      image-level cell balance is then only approximate.
    * Otherwise the split is stratified by (target, sensitive) cell.
    The result is verified with :func:`assert_disjoint` before it is returned."""
    fr = np.asarray(fractions, dtype=float)
    if (fr <= 0).any() or abs(fr.sum() - 1) > 1e-6 or len(fr) < 2:
        raise DataValidationError("fractions must be >= 2 positive numbers summing to 1")
    n, rng = len(dataset), np.random.default_rng(seed)
    ident = dataset.identity if group_by_identity else None
    assign = np.full(n, -1, dtype=int)
    if ident is not None:
        uniq = pd.unique(ident)
        if len(uniq) < len(fr):
            raise DataValidationError(f"only {len(uniq)} identities for {len(fr)} splits")
        # identity-level stratum (any image target-positive, majority sensitive), as the ISIC notebook stratified patients by melanoma
        # status: keeps every split populated with all identity types. Within a stratum, identities are assigned greedily by image count.
        df = pd.DataFrame({"id": ident, "t": dataset.target, "s": dataset.sensitive})
        per = df.groupby("id", sort=False).agg(n=("t", "size"), t=("t", "max"), s=("s", "mean"))
        per["stratum"] = 2 * per["t"] + (per["s"] >= 0.5).astype(int)
        owner = {}
        for _, grp in per.groupby("stratum"):
            ids = grp.index.to_numpy()[rng.permutation(len(grp))]
            target_n, filled = fr * grp["n"].sum(), np.zeros(len(fr))
            for u in ids:
                k = int(np.argmax((target_n - filled) / target_n))
                owner[u] = k
                filled[k] += per.at[u, "n"]
        assign = np.array([owner[u] for u in ident])
    else:
        g = dataset.group
        for c in CELLS:
            ix = rng.permutation(np.flatnonzero(g == c))
            cuts = (np.cumsum(fr)[:-1] * len(ix)).round().astype(int)
            for k, part in enumerate(np.split(ix, cuts)):
                assign[part] = k
    parts = [dataset.subset(np.flatnonzero(assign == k)) for k in range(len(fr))]
    if any(len(p) == 0 for p in parts):
        raise DataValidationError("a split came out empty; use larger data or different fractions")
    assert_disjoint(**{f"split{k}": p for k, p in enumerate(parts)})
    return tuple(parts)


def assert_disjoint(**named: ImageDataset) -> None:
    """Raise if any image id (and, when present, any identity) occurs in more than one of the named datasets."""
    names = list(named)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = set(named[a].ids) & set(named[b].ids)
            if shared:
                raise DataValidationError(f"{len(shared)} images appear in both {a} and {b} (e.g. {sorted(shared)[:3]})")
            ia, ib = named[a].identity, named[b].identity
            if ia is not None and ib is not None:
                shared_id = set(ia.tolist()) & set(ib.tolist())
                if shared_id:
                    raise DataValidationError(f"{len(shared_id)} identities appear in both {a} and {b} (identity leakage), e.g. {sorted(shared_id)[:3]}")
