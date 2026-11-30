"""Helpers shared by the example scripts (NOT part of the library).

``--tiny`` everywhere = the random / linear stand-ins of ``fair_synthetic_images.toy`` and tiny configs: a CPU smoke test of the plumbing.
The images it produces are noise-like and every number it prints is meaningless. Without ``--tiny`` the reference pretrained models are
built (downloads: SD-VAE + DINOv2 for the latent stack, DINOv2 + Kandinsky 2.2 for the privacy stack) and a GPU is realistically needed.
"""
import json
import os

import pandas as pd

from fair_private_synthetic_images import ImageDataset, LatentConfig, PrivacyConfig

TINY_LATENT = dict(resolution=32, feature_resolution=32, emb_dim=8, enc_epochs=3, enc_batch=32, enc_hidden=32, dec_hidden=16, fair_per_group=8,
                   gen_channels=(16, 32), gen_layers_per_block=1, gen_norm_groups=4, gen_steps=40, gen_batch=16, gen_warmup=5, log_every=10,
                   device="cpu", amp=False)
TINY_PRIVACY = dict(epochs=6, batch=64, min_group_size=3, device="cpu", image_resolution=32)


def components(mode: str, backend: str, tiny: bool) -> dict:
    """The frozen components a mode needs (and nothing else: the library rejects unused ones)."""
    uses_latent = backend == "latent_diffusion" or mode in ("fairness", "privacy_fairness")
    uses_privacy = mode in ("privacy", "privacy_fairness")
    uses_decoder = uses_privacy or backend == "pretrained_decoder"
    out = {}
    if tiny:
        from fair_private_synthetic_images.toy import ToyDecoder, ToyImageEncoder, toy_dual_stream_extractor
        if uses_latent:
            out["extractor"] = toy_dual_stream_extractor()
        if uses_privacy:
            out["semantic_encoder"] = ToyImageEncoder()
        if uses_decoder:
            out["decoder"] = ToyDecoder()
        return out
    from fair_private_synthetic_images import HFDinoEncoder, HFDualStreamExtractor, KandinskyDecoder
    if uses_latent:
        out["extractor"] = HFDualStreamExtractor()
    if uses_privacy:
        out["semantic_encoder"] = HFDinoEncoder()
    if uses_decoder:
        out["decoder"] = KandinskyDecoder()
    return out


def configs(mode: str, backend: str, tiny: bool, privacy_preset: str = "isic_v3", **privacy_kw) -> dict:
    out = {}
    if backend == "latent_diffusion" or mode in ("fairness", "privacy_fairness"):
        out["latent"] = LatentConfig(**TINY_LATENT) if tiny else LatentConfig()
    if mode in ("privacy", "privacy_fairness"):
        preset = getattr(PrivacyConfig, privacy_preset)
        out["privacy"] = preset(**{**(TINY_PRIVACY if tiny else {}), **privacy_kw})
    return out


def save_split(ds: ImageDataset, path: str):
    ds.metadata.to_csv(path, index=False)


def save_run_info(out: str, ds: ImageDataset, mode: str, backend: str, tiny: bool):
    json.dump({"mode": mode, "backend": backend, "tiny": tiny, "target_column": ds.target_column, "sensitive_columns": list(ds.sensitive_columns),
               "attribute_columns": list(ds.attribute_columns), "target_names": list(ds.target_names), "sensitive_names": list(ds.sensitive_names),
               "center_crop": ds.center_crop}, open(os.path.join(out, "run_info.json"), "w"), indent=2)


def load_split(run: str, name: str) -> ImageDataset:
    """Re-open a split persisted by train.py (file-based datasets: the 'path' column holds full paths)."""
    info = json.load(open(os.path.join(run, "run_info.json")))
    m = pd.read_csv(os.path.join(run, f"split_{name}.csv"))
    return ImageDataset(m, None, resolution=32, center_crop=info["center_crop"], target_names=info["target_names"],
                        sensitive_names=info["sensitive_names"], target_column=info["target_column"],
                        sensitive_columns=info["sensitive_columns"], attribute_columns=info["attribute_columns"])
