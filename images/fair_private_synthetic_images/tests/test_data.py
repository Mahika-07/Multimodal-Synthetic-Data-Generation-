import os
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from fair_private_synthetic_images import ImageDataset, DataValidationError, split_dataset, assert_disjoint
from fair_private_synthetic_images.data import to_binary, cell_index
from conftest import make_arrays


def write_images(root, n, size=(40, 30), seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(root, exist_ok=True)
    names = []
    for i in range(n):
        name = f"img_{i:03d}.png"
        Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(os.path.join(root, name))
        names.append(name)
    return names


def make_meta(names, seed=0):
    rng = np.random.default_rng(seed)
    n = len(names)
    t, s = rng.integers(0, 2, n), rng.integers(0, 2, n)
    t[:4], s[:4] = [0, 0, 1, 1], [0, 1, 0, 1]
    return pd.DataFrame({"file": names, "label": t, "group": s, "person": np.arange(n) // 3, "extra": "x"})


def test_from_metadata_csv_roundtrip_and_loading(tmp_path):
    names = write_images(tmp_path / "imgs", 24)
    meta = make_meta(names)
    meta.to_csv(tmp_path / "meta.csv", index=False)
    ds = ImageDataset.from_metadata(str(tmp_path / "meta.csv"), image_root=str(tmp_path / "imgs"), target_column="label", sensitive_column="group",
                                    path_column="file", identity_column="person", resolution=16)
    assert len(ds) == 24 and set(ds.target) == {0, 1} and ds.identity is not None and "extra" in ds.metadata.columns
    x = ds.load_u8()
    assert x.shape == (24, 3, 16, 16) and x.dtype.is_floating_point is False
    img, t, s = ds[0]
    assert img.shape == (3, 16, 16) and 0 <= float(img.max()) <= 1 and t == int(ds.target[0])


def test_center_crop_and_cache(tmp_path):
    names = write_images(tmp_path / "imgs", 6, size=(50, 40))
    ds = ImageDataset.from_metadata(metadata=make_meta(names), image_root=str(tmp_path / "imgs"), target_column="label", sensitive_column="group",
                                    path_column="file", resolution=20, center_crop=30)
    a = ds.load_u8(cache_dir=str(tmp_path / "cache"))
    b = ds.load_u8(cache_dir=str(tmp_path / "cache"))  # second call reads the cache
    assert a.shape == (6, 3, 20, 20) and bool((a == b).all()) and len(os.listdir(tmp_path / "cache")) == 1
    too_big = ImageDataset.from_metadata(metadata=make_meta(names), image_root=str(tmp_path / "imgs"), target_column="label", sensitive_column="group",
                                         path_column="file", resolution=20, center_crop=64)
    with pytest.raises(DataValidationError, match="larger than"):
        too_big.load_u8()


def test_label_encodings():
    assert to_binary(pd.Series([0, 1, 1, 0]), "t")[0].tolist() == [0, 1, 1, 0]
    arr, vals = to_binary(pd.Series([-1, 1, 1, -1]), "t")
    assert arr.tolist() == [0, 1, 1, 0] and vals == (-1, 1)
    arr, vals = to_binary(pd.Series(["no", "yes", "yes"]), "t", positive="yes")
    assert arr.tolist() == [0, 1, 1] and vals == ("no", "yes")
    with pytest.raises(DataValidationError, match="positive"):
        to_binary(pd.Series(["a", "b"]), "t")  # cannot guess which is positive


def test_missing_labels_multiclass_single_class_rejected():
    with pytest.raises(DataValidationError, match="missing labels"):
        to_binary(pd.Series([0, 1, np.nan]), "t")
    with pytest.raises(DataValidationError, match="BINARY"):
        to_binary(pd.Series([0, 1, 2, 1]), "t")
    with pytest.raises(DataValidationError, match="single value"):
        to_binary(pd.Series([1, 1, 1]), "t")
    with pytest.raises(DataValidationError, match="does not occur"):
        to_binary(pd.Series([0, 1]), "t", positive=7)


def test_missing_files_and_columns_reported(tmp_path):
    names = write_images(tmp_path / "imgs", 6)
    meta = make_meta(names)
    meta.loc[2, "file"] = "does_not_exist.png"
    with pytest.raises(DataValidationError, match="do not exist"):
        ImageDataset.from_metadata(metadata=meta, image_root=str(tmp_path / "imgs"), target_column="label", sensitive_column="group", path_column="file")
    with pytest.raises(DataValidationError, match="not found in metadata"):
        ImageDataset.from_metadata(metadata=meta, image_root=str(tmp_path / "imgs"), target_column="nope", sensitive_column="group", path_column="file")
    # opt-out of the file check (e.g. files appear later) works
    ImageDataset.from_metadata(metadata=meta, image_root=str(tmp_path / "imgs"), target_column="label", sensitive_column="group", path_column="file",
                               check_files=False)


def test_corrupt_image_error(tmp_path):
    names = write_images(tmp_path / "imgs", 5)
    (tmp_path / "imgs" / names[1]).write_bytes(b"not an image")
    ds = ImageDataset.from_metadata(metadata=make_meta(names), image_root=str(tmp_path / "imgs"), target_column="label", sensitive_column="group",
                                    path_column="file", resolution=16)
    with pytest.raises(DataValidationError, match="cannot read image"):
        ds.load_u8()


def test_validate_counts_empty_small_and_imbalance(arrays_dataset):
    rep = arrays_dataset.validate(min_group_count=2)
    assert rep.counts.sum() == len(arrays_dataset) and rep.n == len(arrays_dataset)
    assert 0 <= rep.label_gap <= 1 and "counts_target_by_sensitive" in rep.to_dict()
    imgs, t, s = make_arrays(40)
    keep = ~((t == 1) & (s == 1))  # remove one entire cell
    ds = ImageDataset.from_arrays(imgs[keep], t[keep], s[keep])
    with pytest.raises(DataValidationError, match="empty"):
        ds.validate()
    imgs, t, s = make_arrays(40)
    t[4:] = 0; t[:4] = [0, 0, 1, 1]  # only one positive-target image per sensitive group -> small cells and strong imbalance
    small = ImageDataset.from_arrays(imgs, t, s).validate(min_group_count=5, fair_per_group=8)
    assert any("very small groups" in w for w in small.warnings) and any("WITH replacement" in w for w in small.warnings)


def test_from_arrays_validation():
    imgs, t, s = make_arrays(10)
    with pytest.raises(DataValidationError, match="uint8"):
        ImageDataset.from_arrays(imgs.astype(np.float32), t, s)
    with pytest.raises(DataValidationError, match="same length"):
        ImageDataset.from_arrays(imgs, t[:5], s)
    with pytest.raises(DataValidationError, match="4-D"):
        ImageDataset.from_arrays(imgs[0], t, s)
    ds = ImageDataset.from_arrays(imgs.transpose(0, 2, 3, 1), t, s)  # NHWC accepted
    assert ds.load_u8().shape == (10, 3, 32, 32)
    assert ds.load_u8(resolution=16).shape == (10, 3, 16, 16)  # different resolution than stored


def test_identity_disjoint_split():
    imgs, t, s = make_arrays(120)
    ident = np.arange(120) // 4  # 30 identities x 4 images
    ds = ImageDataset.from_arrays(imgs, t, s, identity=ident)
    a, b, c = split_dataset(ds, (0.6, 0.2, 0.2), seed=3)
    assert len(a) + len(b) + len(c) == 120
    for x, y in ((a, b), (a, c), (b, c)):
        assert not set(x.identity) & set(y.identity)
    assert_disjoint(a=a, b=b, c=c)


def test_stratified_split_keeps_cells_and_is_deterministic():
    imgs, t, s = make_arrays(200)
    ds = ImageDataset.from_arrays(imgs, t, s)
    a1, b1 = split_dataset(ds, (0.7, 0.3), seed=5)
    a2, b2 = split_dataset(ds, (0.7, 0.3), seed=5)
    assert a1.ids == a2.ids and b1.ids == b2.ids
    for g in range(4):
        n_g = int((ds.group == g).sum())
        assert abs((a1.group == g).sum() - round(0.7 * n_g)) <= 1
    with pytest.raises(DataValidationError):
        split_dataset(ds, (0.5, 0.6))


def test_assert_disjoint_detects_leakage():
    imgs, t, s = make_arrays(40)
    ds = ImageDataset.from_arrays(imgs, t, s, identity=np.arange(40) // 2)
    with pytest.raises(DataValidationError, match="images appear in both"):
        assert_disjoint(train=ds.subset(range(0, 20)), test=ds.subset(range(10, 30)))
    # different image ids but the same person -> identity leakage is caught
    x = ds.subset(range(0, 20)); y = ds.subset(range(20, 40))
    y.metadata["identity"] = x.metadata["identity"].to_numpy()[:20]
    with pytest.raises(DataValidationError, match="identities appear in both"):
        assert_disjoint(train=x, test=y)


def test_cell_index_convention():
    assert cell_index([0, 0, 1, 1], [0, 1, 0, 1]).tolist() == [0, 1, 2, 3]
