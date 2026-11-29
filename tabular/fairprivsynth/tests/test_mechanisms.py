"""Four operating modes; verify disabling a mechanism really disables it."""

import numpy as np
import pytest
import torch

from fairprivsynth import FairPrivSynthesizer
from fairprivsynth.fairness import conditional_mmd_loss, grad_reverse, hsic_loss, pairwise_mmd
from fairprivsynth.privacy import TabularPrivacyModule


@pytest.mark.parametrize("mode", ["none", "fairness", "privacy", "both"])
def test_mode_runs_and_samples(mode, sample_split, spec, fast):
    syn = FairPrivSynthesizer(spec, mode=mode, **fast).fit(sample_split.train)
    out = syn.sample(120, seed=3)
    assert out.shape[0] == 120 and set(out.columns) == set(sample_split.train.columns)
    assert set(out["approved"]) <= {"yes", "no"} and set(out["sex"]) <= {"Male", "Female"}
    assert syn.mode == mode


def _head_weights(syn):
    return [p.detach().clone() for p in syn.model.s_head.parameters()]


def test_fairness_disabled_really_disables(sample_split, spec, fast):
    off = FairPrivSynthesizer(spec, mode="none", **fast).fit(sample_split.train)
    on = FairPrivSynthesizer(spec, mode="fairness", **fast).fit(sample_split.train)
    assert off.history["fairness_active"] is False and off.history["fairness_terms_computed"] == 0
    assert on.history["fairness_active"] is True and on.history["fairness_terms_computed"] > 0
    # the adversary head of the 'off' model is untouched: identical to a freshly-initialised model with the same seed
    torch.manual_seed(off.config.seed)
    from fairprivsynth.models.vae import FairVAE

    fresh = FairVAE(**off.model.init_kwargs)
    for a, b in zip(off.model.s_head.parameters(), fresh.s_head.parameters()):
        assert torch.equal(a.detach(), b.detach())
    assert any(
        not torch.equal(a, b) for a, b in zip(_head_weights(on), [p.detach() for p in fresh.s_head.parameters()])
    )


def test_privacy_disabled_really_disables(sample_split, spec, fast):
    syn = FairPrivSynthesizer(spec, mode="fairness", **fast).fit(sample_split.train)
    assert syn.bank.privatized is False and "z_private" not in syn.artifacts
    p = FairPrivSynthesizer(spec, mode="privacy", **fast).fit(sample_split.train)
    assert p.bank.privatized is True and not np.allclose(p.bank.z, p.artifacts["z_raw"])


def test_zero_noise_equals_raw_latents(sample_split, spec, fast):
    syn = FairPrivSynthesizer(spec, mode="none", **fast).fit(sample_split.train)
    v = syn.with_privacy_noise(0.0)
    assert np.allclose(v.bank.z, syn.bank.z)
    v2 = syn.with_privacy_noise(0.5)
    assert not np.allclose(v2.bank.z, syn.bank.z)


def test_noise_module_reproducible_and_scales(sample_split):
    z = np.random.default_rng(0).normal(size=(200, 5))
    a, _ = TabularPrivacyModule(10, 0.1).apply_bounded_noise(z, np.random.default_rng(1))
    b, _ = TabularPrivacyModule(10, 0.1).apply_bounded_noise(z, np.random.default_rng(1))
    c, _ = TabularPrivacyModule(10, 0.4).apply_bounded_noise(z, np.random.default_rng(1))
    assert np.array_equal(a, b)
    assert np.linalg.norm(c - z) > 3 * np.linalg.norm(a - z)


def test_reproducible_sampling_and_fit(sample_split, spec, fast):
    s1 = FairPrivSynthesizer(spec, mode="both", **fast).fit(sample_split.train).sample(50, seed=5)
    s2 = FairPrivSynthesizer(spec, mode="both", **fast).fit(sample_split.train).sample(50, seed=5)
    assert s1.equals(s2)


def test_fairness_loss_primitives():
    torch.manual_seed(0)
    z = torch.randn(200, 4)
    s = torch.randint(0, 2, (200,))
    assert float(pairwise_mmd(z[:100], z[100:])) < 0.1
    assert float(pairwise_mmd(z[:100], z[100:] + 3)) > 0.5
    assert float(hsic_loss(z, s)) < float(hsic_loss(z + 3 * s.float().unsqueeze(1), s))
    y = torch.randint(0, 2, (200,))
    assert float(conditional_mmd_loss(z, s, y)) >= 0
    x = torch.ones(3, requires_grad=True)
    grad_reverse(x, 2.0).sum().backward()
    assert torch.allclose(x.grad, -2 * torch.ones(3))


def test_save_load_roundtrip(tmp_path, sample_split, spec, fast):
    syn = FairPrivSynthesizer(spec, mode="both", **fast).fit(sample_split.train)
    syn.save(str(tmp_path / "m"))
    loaded = FairPrivSynthesizer.load(str(tmp_path / "m"))
    assert loaded.mode == "both" and loaded.bank.privatized
    assert syn.sample(40, seed=9).equals(loaded.sample(40, seed=9))
    rep = loaded.evaluate(sample_split.test, train_df=sample_split.train)
    assert "membership_inference" in rep.privacy["empirical"]
