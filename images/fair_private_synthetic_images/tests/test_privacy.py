"""Privacy transformation and split-model machinery (toy models; invariants, not privacy results)."""
import numpy as np
import pytest
import torch

from fair_private_synthetic_images import CheckpointError, PrivacyConfig
from fair_private_synthetic_images.models import LatentSplitter
from fair_private_synthetic_images.privacy import (FeatureStats, IdentityModel, TorchLinearProbe, add_utility_noise, import_notebook_splitter,
                                           per_identity_fit_mask, pos_weight_for)


def test_utility_noise_scales_each_channel_separately():
    torch.manual_seed(0)
    z = torch.zeros(20000, 10)
    out = add_utility_noise(z, 0.5, 2.0, attr_dim=4)
    assert out[:, :4].std().item() == pytest.approx(0.5, rel=0.05) and out[:, 4:].std().item() == pytest.approx(2.0, rel=0.05)
    g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
    assert torch.equal(add_utility_noise(z[:5], 1.0, 1.0, 4, g1), add_utility_noise(z[:5], 1.0, 1.0, 4, g2))   # seeded = reproducible
    per = add_utility_noise(torch.zeros(3, 10), torch.tensor([[0.0], [1.0], [0.0]]), 0.0, 4, torch.Generator().manual_seed(0))
    assert per[0].abs().sum() == 0 and per[1, :4].abs().sum() > 0 and per[:, 4:].abs().sum() == 0               # per-sample levels


def test_per_identity_fit_mask_follows_the_notebook_rule():
    ident = np.repeat(["a", "b", "c", "d"], [2, 5, 10, 3])
    fit = per_identity_fit_mask(ident, 0.2, 0)
    for u, n in zip("abcd", [2, 5, 10, 3]):
        n_val = (~fit[ident == u]).sum()
        assert n_val == min(max(1, round(0.2 * n)), n - 1) and fit[ident == u].sum() >= 1
    assert (fit == per_identity_fit_mask(ident, 0.2, 0)).all() and not (fit == per_identity_fit_mask(ident, 0.2, 1)).all()


def test_pos_weight_and_probe_state():
    Y = np.array([[1, 0], [0, 0], [0, 0], [0, 1]] * 5)
    w = pos_weight_for(Y, 25.0, "cpu")
    assert w.tolist() == pytest.approx([3.0, 3.0]) and pos_weight_for(Y, 1.0, "cpu") is None
    assert pos_weight_for(np.array([[1], [0]] + [[0]] * 98), 25.0, "cpu").item() == 25.0           # capped
    X = np.random.default_rng(0).normal(size=(40, 5)).astype(np.float32)
    torch.manual_seed(0)
    p = TorchLinearProbe(3).fit(X, np.arange(40) % 3)
    q = TorchLinearProbe.from_state(p.state())
    assert np.allclose(p.scores(X), q.scores(X)) and (p.predict(X) == q.predict(X)).all()


def _identity_model(n_id=8, per=6, d=16, seed=0, **cfg_kw):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(n_id), per)
    zs = torch.nn.functional.normalize(torch.as_tensor(rng.normal(size=(n_id, d))[y] + 0.3 * rng.normal(size=(len(y), d)), dtype=torch.float32), dim=1)
    zu = torch.as_tensor(rng.normal(size=(len(y), 12)), dtype=torch.float32)
    A = np.stack([rng.random(len(y)) < .5, (np.arange(len(y)) // per) % 2], 1).astype(np.int64)    # col 1 is identity-level
    fit = per_identity_fit_mask(y, 0.2, 0)
    cfg = PrivacyConfig(attr_dim=4, z_util_dim=12, min_group_size=2, **cfg_kw)
    torch.manual_seed(0)
    return IdentityModel.build(zs, zu, A, y, fit, ["t", "g"], ["t", "g"], ["t"], cfg), zs, zu, A, y


def test_identity_model_groups_guards_and_determinism():
    im, zs, zu, A, y = _identity_model()
    assert im.prototypes.shape == (8, 16) and torch.allclose(im.prototypes.norm(dim=1), torch.ones(8))
    # 't' aggregated with "any" -> every identity that has a positive image is positive; 'g' by majority
    assert im.proto_attrs[:, 0].tolist() == [int(A[y == c, 0].max()) for c in range(8)] and im.proto_attrs[:, 1].tolist() == [c % 2 for c in range(8)]
    level, members = im.resolve_group(np.array([1, 0]), exclude_id=0)
    assert 0 not in members and (im.proto_attrs[members, :level] == np.array([1, 0])[:level]).all()
    lvl0, all_ = im.resolve_group(np.array([1, 1]), match=False)
    assert lvl0 == 0 and len(all_) == 8
    a = im.transform(zs[:10], zu[:10], exclude=y[:10], seed=3, return_info=True, src_attrs=A[:10])
    b = im.transform(zs[:10], zu[:10], exclude=y[:10], seed=3, return_info=True, src_attrs=A[:10])
    c = im.transform(zs[:10], zu[:10], exclude=y[:10], seed=4, return_info=True, src_attrs=A[:10])
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and not torch.equal(a[0], c[0])
    info = a[2]
    assert torch.allclose(a[0].norm(dim=1), torch.ones(10))                          # new identities live on the unit sphere
    ok = info["guard_ok"]
    assert (info["sim_to_source"][ok] <= im.source_sim_limit + 1e-6).all() and (info["max_sim_to_train"][ok] <= im.train_sim_limit + 1e-6).all()
    assert set(info) == {"guard_ok", "sim_to_source", "max_sim_to_train", "nearest_train_id", "group_level", "group_size"}


def test_noise_only_keeps_identity_code_and_replacement_changes_it():
    im, zs, zu, A, y = _identity_model()
    s1, u1 = im.transform(zs[:5], zu[:5], replace_identity=False, seed=0)
    assert torch.equal(s1, zs[:5]) and not torch.equal(u1, zu[:5])
    s2, _ = im.transform(zs[:5], zu[:5], seed=0, src_attrs=A[:5])
    assert not torch.allclose(s2, zs[:5])


def test_match_attributes_from_labels_or_predicted():
    im, zs, zu, A, y = _identity_model()
    assert (im.match_attrs_for(zu[:6], A[:6]) == A[:6]).all()
    assert im.match_attrs_for(zu[:6]).shape == (6, 2)


def test_identity_model_state_roundtrip():
    im, zs, zu, A, y = _identity_model()
    im2 = IdentityModel.from_state(im.state(), im.cfg)
    a, b = im.transform(zs[:7], zu[:7], seed=1), im2.transform(zs[:7], zu[:7], seed=1)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and im2.source_sim_limit == im.source_sim_limit


def test_feature_stats_split_input_modes():
    Z, C = np.random.default_rng(0).normal(size=(20, 6)).astype(np.float32), np.random.default_rng(1).normal(size=(20, 4)).astype(np.float32)
    st = FeatureStats.compute(Z, C, np.ones(20, bool), torch.zeros(1, 4))
    assert st.split_input(Z, C, "semantic").shape == (20, 6) and st.split_input(Z, C, "semantic+condition").shape == (20, 10)
    assert np.allclose(st.split_input(Z, C, "semantic").mean(0), 0, atol=1e-5)
    st2 = FeatureStats.from_state(st.state())
    assert np.allclose(st2.split_input(Z, C, "semantic+condition"), st.split_input(Z, C, "semantic+condition"))


def test_import_notebook_splitter_checks_keys_and_shapes(tmp_path):
    sp = LatentSplitter(10, 6, 5, 3, 16, 12, 4)
    torch.save({"splitter": sp.state_dict(), "best_epoch": 3, "X_MU": np.zeros(10, np.float32), "history": [{"epoch": 1, "rec": 0.5}]},
               tmp_path / "split_model.pt")
    sd, extra = import_notebook_splitter(str(tmp_path / "split_model.pt"), LatentSplitter(10, 6, 5, 3, 16, 12, 4))
    assert set(sd) == set(sp.state_dict()) and extra["best_epoch"] == 3
    with pytest.raises(CheckpointError, match="shapes"):
        import_notebook_splitter(str(tmp_path / "split_model.pt"), LatentSplitter(11, 6, 5, 3, 16, 12, 4))
    torch.save({"weights": sp.state_dict()}, tmp_path / "other.pt")
    with pytest.raises(CheckpointError, match="no 'splitter'"):
        import_notebook_splitter(str(tmp_path / "other.pt"), sp)

    class Evil:
        def __reduce__(self):
            return (print, ("should never run",))
    torch.save({"splitter": sp.state_dict(), "x": Evil()}, tmp_path / "evil.pt")
    with pytest.raises(CheckpointError, match="restricted"):          # arbitrary objects are refused, not unpickled
        import_notebook_splitter(str(tmp_path / "evil.pt"), sp)
