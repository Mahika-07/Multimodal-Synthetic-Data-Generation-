import subprocess
import sys
import textwrap

import pytest
import torch

from fair_private_synthetic_images.encoders import HFDualStreamExtractor
from fair_private_synthetic_images.models import CondLatentDiffusion, FairEncoder
from conftest import make_extractor


def _inputs(b=4, z_dim=6, res=8):
    g = torch.Generator().manual_seed(0)
    return (torch.randn(b, 4, res, res, generator=g), torch.tensor([10] * b), torch.randn(b, z_dim, generator=g),
            torch.tensor([0, 1, 0, 1][:b]), torch.tensor([0, 0, 1, 1][:b]))


def _unet(use_s=True):
    torch.manual_seed(0)
    return CondLatentDiffusion(6, 8, 4, (16, 32), 1, 4, use_s=use_s).eval()


def test_conditions_matter_when_not_dropped_and_are_ignored_when_dropped():
    m = _unet(); x, t, z, y, s = _inputs()
    keep, drop = torch.zeros(4, dtype=torch.bool), torch.ones(4, dtype=torch.bool)
    with torch.no_grad():
        base = m(x, t, z, y, s, keep)
        assert not torch.allclose(base, m(x, t, z + 1, y, s, keep), atol=1e-6)        # z is used
        assert not torch.allclose(base, m(x, t, z, 1 - y, s, keep), atol=1e-6)        # y is used
        assert not torch.allclose(base, m(x, t, z, y, 1 - s, keep), atol=1e-6)        # s is used
        d = m(x, t, z, y, s, drop)
        assert torch.allclose(d, m(x, t, z * 7, 1 - y, 1 - s, drop), atol=1e-6)       # dropped condition = null token: nothing leaks through


def test_generator_without_sensitive_conditioning_ignores_s():
    m = _unet(use_s=False); x, t, z, y, s = _inputs()
    keep = torch.zeros(4, dtype=torch.bool)
    with torch.no_grad():
        assert torch.allclose(m(x, t, z, y, s, keep), m(x, t, z, y, 1 - s, keep), atol=1e-6)
        assert not torch.allclose(m(x, t, z, y, s, keep), m(x, t, z + 1, y, s, keep), atol=1e-6)


def test_fair_encoder_has_no_adversary_and_s_enters_only_the_decoder():
    torch.manual_seed(0)
    enc = FairEncoder(20, 8, 16, 12).eval()
    assert not any(k.startswith("adv") for k in enc.state_dict())
    x = torch.randn(5, 20)
    z, logit = enc(x)
    assert z.shape == (5, 8) and logit.shape == (5,)
    s0, s1 = torch.zeros(5, dtype=torch.long), torch.ones(5, dtype=torch.long)
    assert not torch.allclose(enc.reconstruct(z, s0), enc.reconstruct(z, s1))
    z2, logit2 = enc(x)                                    # target head and z do not depend on s
    assert torch.equal(z, z2) and torch.equal(logit, logit2)


def test_extractor_dimension_bookkeeping_and_spec():
    for blocks, res in ((2, 16), (3, 32), (4, 64)):
        e = make_extractor(blocks=blocks, sample=res)
        x = torch.rand(2, 3, res, res)
        f = e(x)
        assert f.shape == (2, e.feature_dim(res)) and e.latent_downsample == 2 ** (blocks - 1)
        assert e.encode_latents(x).shape == (2, 4, res // e.latent_downsample, res // e.latent_downsample)
        assert e.decode_latents(e.encode_latents(x)).shape == (2, 3, res, res)
        assert not any(p.requires_grad for p in e.parameters()) and not f.requires_grad
    spec = make_extractor().spec()
    assert spec["vae_id"] == spec["dino_id"] == "custom"        # user-supplied modules are never mislabelled as the pretrained checkpoints


def test_import_needs_no_diffusers_transformers_or_network():
    code = textwrap.dedent("""
        import sys, socket
        for m in ('diffusers', 'transformers', 'torchvision', 'facenet_pytorch'):
            sys.modules[m] = None                                                # importing any of them would raise ImportError
        def no_net(*a, **k): raise RuntimeError('network used on import')
        socket.socket.connect = no_net; socket.create_connection = no_net
        import fair_synthetic_images as f
        ds = f.ImageDataset.from_arrays(__import__('numpy').zeros((4, 3, 8, 8), 'uint8'), [0, 0, 1, 1], [0, 1, 0, 1])
        assert f.composition_quota('group_balanced', 10, [1, 1, 1, 1]).sum() == 10
        assert f.fairness_metrics([0, 1], [0, 1], [0, 1])['accuracy'] == 1.0
        import fair_synthetic_images.privacy, fair_synthetic_images.evaluation.privacy, fair_synthetic_images.toy   # also import-clean
        g = f.FairSyntheticGenerator('privacy_fairness')                         # building a facade loads no model
        print('ok')
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr


def test_missing_optional_dependency_gives_a_clear_import_error_only_when_used():
    code = textwrap.dedent("""
        import sys
        sys.modules['diffusers'] = None
        import fair_synthetic_images as f
        try:
            f.models.CondLatentDiffusion(4, 8, 4, (16, 32), 1, 4)
        except ImportError as e:
            print('ImportError'); sys.exit(0)
        sys.exit(1)
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0 and "ImportError" in r.stdout, r.stderr
