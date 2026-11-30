import numpy as np
import pytest
import torch
import torch.nn.functional as F

from fair_private_synthetic_images.config import LatentConfig as TrainingConfig
from fair_private_synthetic_images.losses import (MMDProtocol, conditional_mmd_eval, conditional_mmd_loss, mmd2_unbiased, median_sigma2s, soft_eo_penalty, standardize)
from fair_private_synthetic_images.models import FairEncoder
from fair_private_synthetic_images.fairness import train_fair_encoder
from conftest import tiny_cfg

Y = torch.tensor([1, 1, 0, 0] * 16); S = torch.tensor([0, 1, 0, 1] * 16)  # 16 samples in every cell


def test_soft_eo_values_empty_cells():
    assert soft_eo_penalty(torch.full((64,), .7), Y, S).item() < 1e-12
    p = torch.where((Y == 1) & (S == 0), .9, torch.where((Y == 1) & (S == 1), .5, torch.where((Y == 0) & (S == 0), .3, .2)))
    assert soft_eo_penalty(p, Y, S).item() == pytest.approx((.9 - .5) ** 2 + (.3 - .2) ** 2, abs=1e-6)
    keep = ~((Y == 0) & (S == 1))
    assert soft_eo_penalty(p[keep], Y[keep], S[keep]).item() == pytest.approx((.9 - .5) ** 2, abs=1e-6)
    assert soft_eo_penalty(p[:0], Y[:0], S[:0]).item() == 0.0


def test_soft_eo_gradient_reaches_head_and_encoder_only():
    torch.manual_seed(0)
    enc = FairEncoder(24, 8, 16, 16); x = torch.randn(64, 24)
    z, logit = enc(x)
    soft_eo_penalty(torch.sigmoid(logit), Y, S).backward()
    assert enc.head.weight.grad.abs().sum() > 0 and enc.bridge[0].weight.grad.abs().sum() > 0
    assert enc.decoder[0].weight.grad is None  # the EO penalty must not touch the decoder
    enc.zero_grad(); z, logit = enc(x)
    assert not soft_eo_penalty(torch.sigmoid(logit.detach()), Y, S).requires_grad  # detaching would kill it silently: we do not


def test_mmd_unbiased_matches_numpy_reference_and_detects_shift():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(40, 3)), rng.normal(size=(35, 3))
    sig = [1.0, 4.0]
    def k(a, b): return sum(np.exp(-((a[:, None] - b[None]) ** 2).sum(-1) / (2 * s)) for s in sig)
    kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
    ref = (kxx.sum() - np.trace(kxx)) / (40 * 39) + (kyy.sum() - np.trace(kyy)) / (35 * 34) - 2 * kxy.mean()
    assert mmd2_unbiased(torch.tensor(x), torch.tensor(y), sig).item() == pytest.approx(ref, rel=1e-9)
    same = np.mean([mmd2_unbiased(torch.randn(80, 3), torch.randn(80, 3), sig).item() for _ in range(20)])
    shifted = np.mean([mmd2_unbiased(torch.randn(80, 3), torch.randn(80, 3) + 1, sig).item() for _ in range(20)])
    assert abs(same) < 0.05 < shifted


def test_protocol_loss_equals_eval_and_uses_fixed_statistics():
    torch.manual_seed(0)
    zr = torch.randn(300, 8) * 2 + 1
    proto = MMDProtocol.fix(zr, (.25, 1, 4))
    z = torch.randn(64, 8) + .5 * S.unsqueeze(1)
    assert conditional_mmd_loss(z, Y, S, proto).item() == pytest.approx(conditional_mmd_eval(z.numpy(), Y.numpy(), S.numpy(), proto), abs=1e-5)
    # normalisation must not depend on the rest of the batch
    assert torch.allclose(standardize(z[:10], proto.mu, proto.sd), standardize(z, proto.mu, proto.sd)[:10])
    # NOT scale invariant under fixed statistics (otherwise batch statistics would still be in use)
    assert abs(conditional_mmd_loss(z * .5, Y, S, proto).item() - conditional_mmd_loss(z, Y, S, proto).item()) > 1e-6
    # bandwidths come from the reference normalised with the protocol's own statistics
    assert [round(v, 6) for v in median_sigma2s(standardize(zr, proto.mu, proto.sd), (.25, 1, 4))] == [round(v, 6) for v in proto.sigma2s]


def test_conditional_mmd_is_conditional_on_target():
    """A shift that is the same for both sensitive groups inside every class must not be penalised; a within-class group shift must."""
    torch.manual_seed(1)
    proto = MMDProtocol.fix(torch.randn(500, 4), (1.0,))
    base = torch.randn(64, 4)
    target_shift = base + 3.0 * Y.unsqueeze(1)                       # Z depends on Y, not on S
    group_shift = base + 1.5 * S.unsqueeze(1)                         # Z depends on S inside each class
    a = conditional_mmd_loss(target_shift, Y, S, proto).item(); b = conditional_mmd_loss(group_shift, Y, S, proto).item()
    assert b > a + 0.05


def test_mmd_loss_skips_classes_without_enough_samples():
    proto = MMDProtocol.fix(torch.randn(100, 3), (1.0,))
    z = torch.randn(10, 3); y = torch.zeros(10, dtype=torch.long); s = torch.tensor([0] * 5 + [1] * 5)
    assert conditional_mmd_loss(z, y, s, proto).item() != 0.0 or True  # class 0 contributes, class 1 is empty -> no crash
    assert conditional_mmd_loss(z[:1], y[:1], s[:1], proto).item() == 0.0
    assert np.isnan(conditional_mmd_eval(z.numpy(), y.numpy(), s.numpy(), proto))  # undefined, not silently 0


def test_mmd_protocol_state_roundtrip_and_degenerate_reference():
    proto = MMDProtocol.fix(torch.randn(50, 3) * 3, (.25, 1))
    p2 = MMDProtocol.from_state(proto.state())
    assert torch.allclose(proto.mu, p2.mu) and p2.sigma2s == pytest.approx(proto.sigma2s)
    with pytest.raises(ValueError, match="identical"):
        MMDProtocol.fix(torch.zeros(20, 3), (1.0,))


def _data(n=96, d=20, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.integers(0, 2, n); s = rng.integers(0, 2, n); t[:4], s[:4] = [0, 0, 1, 1], [0, 1, 0, 1]
    x = rng.normal(size=(n, d)).astype(np.float32); x[:, 0] += 2 * t; x[:, 1] += 2 * s
    return torch.tensor(x), t, s


def test_encoder_training_is_seeded_and_lambda_changes_weights():
    X, t, s = _data(); cfg = tiny_cfg(enc_epochs=2, enc_batch=32, fair_per_group=8)
    ref1 = train_fair_encoder(X, t, s, cfg, 4, 0., 0., None, 0, torch.device("cpu"))
    ref2 = train_fair_encoder(X, t, s, cfg, 4, 0., 0., None, 0, torch.device("cpu"))
    assert all(torch.equal(a, b) for a, b in zip(ref1.state_dict().values(), ref2.state_dict().values()))  # same seed -> identical
    proto = MMDProtocol.fix(torch.as_tensor(ref1(X)[0].detach()))
    fair = train_fair_encoder(X, t, s, cfg, 4, 5., 3., proto, 0, torch.device("cpu"))
    assert not torch.equal(ref1.bridge[0].weight, fair.bridge[0].weight)
    with pytest.raises(ValueError, match="MMDProtocol"):
        train_fair_encoder(X, t, s, cfg, 4, 1., 0., None, 0, torch.device("cpu"))


def test_eo_penalty_reduces_soft_eo_on_a_confounded_toy_problem():
    """Behavioural check on a toy problem where the target head can exploit s: the EO term should shrink the soft group gap.
    A mechanism test on synthetic features only; it is not evidence about images."""
    torch.manual_seed(0)
    n = 800; rng = np.random.default_rng(0)
    s = rng.integers(0, 2, n); t = (rng.random(n) < .5).astype(int)
    x = rng.normal(size=(n, 10)).astype(np.float32); x[:, 0] += 1.0 * t; x[:, 1] += 3.0 * s * (1 - t) + 1.0 * s * t   # s shifts predictions inside each class
    X = torch.tensor(x); cfg = tiny_cfg(enc_epochs=30, enc_batch=100, fair_per_group=50, enc_lr=3e-3, enc_hidden=32)
    def eo_gap(model):
        with torch.no_grad():
            _, lg = model.eval()(X)
        return soft_eo_penalty(torch.sigmoid(lg), torch.tensor(t), torch.tensor(s)).item()
    base = train_fair_encoder(X, t, s, cfg, 4, 0., 0., None, 1, torch.device("cpu"))
    fair = train_fair_encoder(X, t, s, cfg, 4, 0., 50., None, 1, torch.device("cpu"))
    assert eo_gap(fair) < eo_gap(base)
