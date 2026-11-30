"""Checkpoints: a directory with a human-readable ``manifest.json`` and tensor-only weight files (loaded with ``weights_only=True``).

    manifest.json        format_version, library version, mode, backend, all configs (dataset, latent, fairness, privacy, integration),
                         seeds and preprocessing, component specs (extractor / semantic encoder / decoder), split sizes, fit report
    latent.json + .pt    latent-diffusion stage (modes none/latent_diffusion, fairness, privacy_fairness). Same content as format 1.
    privacy.pt           split model, standardisation statistics, identity model, per-image training codes
    decoder_bank.pt      mode none/pretrained_decoder: real embeddings of the training images
    anon_audit.csv       privacy_fairness: anonymised training image -> real source (AUDIT ONLY: it is a re-identification key)

Frozen pretrained components are NOT stored: you pass them to ``load`` and their ``spec()`` must equal the stored one.
CONFIDENTIALITY: every checkpoint contains information derived from the training images (conditioning bank, prototypes of training
identities, per-image codes). Treat it like the training data; it is not a releasable artefact.

Compatibility: format 2 (this version) and format 1 (the previous fairness-only release; loaded as mode "fairness" or "none") are read.
The notebooks' own checkpoints cannot be loaded as generators (they lack the conditioning banks / identity models). A privacy notebook's
``split_model*.pt`` can initialise the split model via ``PrivacyConfig(init_splitter_from=...)`` after a shape check.
"""
from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np
import pandas as pd
import torch

from .utils import CheckpointError

FORMAT_VERSION = 2
MANIFEST = "manifest.json"


def _dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def save(gen, path: str) -> str:
    from . import __version__
    if not gen.is_fitted:
        raise CheckpointError("nothing to save: the generator has not been fitted")
    os.makedirs(path, exist_ok=True)
    m = {"format_version": FORMAT_VERSION, "library_version": __version__, "mode": gen.mode, "backend": gen.backend,
         "dataset_config": gen.dataset.to_dict() if hasattr(gen.dataset, "to_dict") else None,
         "latent_config": gen.latent_config.to_dict() if gen.latent_config else None,
         "fairness_config": gen.fairness_config.to_dict() if gen.fairness_config else None,
         "privacy_config": gen.privacy_config.to_dict() if gen.privacy_config else None,
         "integration_config": gen.integration_config.to_dict() if gen.integration_config else None,
         "data": gen.data_info, "fit_report": gen.fit_report.to_dict() if gen.fit_report else None,
         "confidential": "derived from the training data; do not release"}
    if gen.latent is not None:
        _dump(gen.latent.meta(), os.path.join(path, "latent.json"))
        torch.save(gen.latent.state(), os.path.join(path, "latent.pt"))
        m["extractor_spec"] = gen.latent.extractor.spec()
    if gen.privacy is not None:
        e = gen.privacy
        m["privacy_stage"] = {"preserve": e.preserve, "match": e.match, "any_cols": e.any_cols, "target_column": e.target_column,
                              "n_in": int(e.splitter.enc_s[0].in_features), "n_clip": int(e.splitter.bridge[-1].out_features),
                              "encoder_spec": e.encoder.spec(), "decoder_spec": e.decoder.spec(), "has_sensitive": bool(e.has_sensitive)}
        torch.save({"engine": e.state(), "train_ids": list(map(str, e.train_ids)), "train_identity": list(map(str, e.train_identity)),
                    "group": torch.as_tensor(e.group)}, os.path.join(path, "privacy.pt"))
    if gen.decoder_bank is not None:
        b = gen.decoder_bank
        m["decoder_bank"] = {"label_columns": list(b["label_columns"]), "has_sensitive": bool(b["has_sensitive"]), "decoder_spec": gen.decoder.spec()}
        torch.save({"embeddings": torch.as_tensor(b["embeddings"]), "target": torch.as_tensor(b["target"]), "sensitive": torch.as_tensor(b["sensitive"]),
                    "labels": torch.as_tensor(b["labels"]), "ids": list(map(str, b["ids"]))}, os.path.join(path, "decoder_bank.pt"))
    if gen.anon_audit is not None:
        gen.anon_audit.to_csv(os.path.join(path, "anon_audit.csv"), index=False)
    _dump(m, os.path.join(path, MANIFEST))
    return path


def _torch_load(p):
    if not os.path.isfile(p):
        raise CheckpointError(f"checkpoint file not found: {p}")
    try:
        return torch.load(p, map_location="cpu", weights_only=True)
    except Exception as e:
        raise CheckpointError(f"cannot read {p}: {type(e).__name__}: {e}") from e


def _check_spec(name, want, comp):
    if comp is None:
        raise CheckpointError(f"this checkpoint needs the {name} it was trained with (spec {want}); pass it to load()")
    got = comp.spec()
    if got != want:
        raise CheckpointError(f"the supplied {name} does not match the one used for training.\n  checkpoint: {want}\n  supplied:   {got}")


def load(path: str, extractor=None, semantic_encoder=None, decoder=None, device: Optional[str] = None):
    from .config import DatasetConfig, FairnessConfig, IntegrationConfig, LatentConfig, PrivacyConfig
    from .latent import LatentGenerator
    from .pipeline import FairSyntheticGenerator
    from .utils import resolve_device
    if not os.path.isdir(path):
        raise CheckpointError(f"checkpoint directory not found: {path}")
    if not os.path.isfile(os.path.join(path, MANIFEST)) and os.path.isfile(os.path.join(path, "config.json")):
        return _load_v1(path, extractor, device)
    if not os.path.isfile(os.path.join(path, MANIFEST)):
        raise CheckpointError(f"{path} contains neither {MANIFEST} (format 2) nor config.json (format 1)")
    with open(os.path.join(path, MANIFEST)) as f:
        m = json.load(f)
    if m.get("format_version") != FORMAT_VERSION:
        raise CheckpointError(f"unsupported checkpoint format_version {m.get('format_version')!r} (this library reads 1 and {FORMAT_VERSION})")
    mode = m["mode"]
    kw = {}
    if m.get("latent_config"):
        kw["latent"] = LatentConfig.from_dict(m["latent_config"])
    if m.get("fairness_config"):
        kw["fairness"] = FairnessConfig.from_dict(m["fairness_config"])
    if m.get("privacy_config"):
        kw["privacy"] = PrivacyConfig.from_dict(m["privacy_config"])
    if m.get("integration_config"):
        kw["integration"] = IntegrationConfig.from_dict(m["integration_config"])
    if mode == "none":
        kw["backend"] = m["backend"]
    uses_latent = "latent" in kw
    gen = FairSyntheticGenerator(mode, None, extractor=extractor if uses_latent else None,
                                 semantic_encoder=semantic_encoder if "privacy" in kw else None,
                                 decoder=decoder if ("privacy" in kw or m["backend"] == "pretrained_decoder") else None, device=device or "auto", **kw)
    gen.device = resolve_device(device or "auto")
    gen.data_info = m.get("data", {})
    if uses_latent:
        _check_spec("feature extractor", m["extractor_spec"], extractor)
        with open(os.path.join(path, "latent.json")) as f:
            lm = json.load(f)
        gen.latent = LatentGenerator.from_state(lm, _torch_load(os.path.join(path, "latent.pt")), extractor, device)
        gen.extractor = extractor
    if "privacy_stage" in m:
        from .privacy import PrivacyEngine
        ps = m["privacy_stage"]
        _check_spec("semantic encoder", ps["encoder_spec"], semantic_encoder)
        _check_spec("decoder", ps["decoder_spec"], decoder)
        w = _torch_load(os.path.join(path, "privacy.pt"))
        eng = PrivacyEngine(gen.privacy_config, semantic_encoder, decoder, ps["preserve"], ps["match"], ps["any_cols"], ps["target_column"], gen.device)
        eng.load_state(w["engine"], ps["n_in"], ps["n_clip"])
        eng.train_ids, eng.train_identity = np.asarray(w["train_ids"], dtype=object), np.asarray(w["train_identity"], dtype=object)
        eng.group, eng.has_sensitive, eng.label_columns = w["group"].numpy(), ps["has_sensitive"], list(ps["preserve"])
        gen.privacy = eng
    if "decoder_bank" in m:
        db = m["decoder_bank"]
        _check_spec("decoder", db["decoder_spec"], decoder)
        w = _torch_load(os.path.join(path, "decoder_bank.pt"))
        gen.decoder_bank = {"embeddings": w["embeddings"].numpy(), "target": w["target"].numpy(), "sensitive": w["sensitive"].numpy(),
                            "labels": w["labels"].numpy(), "ids": np.asarray(w["ids"], dtype=object), "label_columns": db["label_columns"],
                            "has_sensitive": db["has_sensitive"]}
    if os.path.isfile(os.path.join(path, "anon_audit.csv")):
        gen.anon_audit = pd.read_csv(os.path.join(path, "anon_audit.csv"))
    gen.loaded_fit_report = m.get("fit_report")
    return gen


def _load_v1(path: str, extractor, device):
    """Format 1 = the previous fairness-only release (config.json + weights.pt with a single ``training_config``)."""
    from .config import FairnessConfig, LatentConfig
    from .latent import LatentGenerator
    from .pipeline import FairSyntheticGenerator
    from .utils import resolve_device
    with open(os.path.join(path, "config.json")) as f:
        meta = json.load(f)
    if meta.get("format_version") != 1:
        raise CheckpointError(f"unsupported checkpoint format_version {meta.get('format_version')!r}")
    tc = dict(meta["training_config"])
    fair = {k: tc.pop(k) for k in ("lam_fair", "lam_eo", "mmd_factors") if k in tc}
    center_crop = tc.pop("center_crop", None)        # moved to DatasetConfig in format 2 (only used when loading training images)
    for k in ("checkpoint_dir", "output_dir"):
        tc.pop(k, None)
    lc = LatentConfig.from_dict(tc)
    fc = FairnessConfig.from_dict(fair) if (fair.get("lam_fair", 0) > 0 or fair.get("lam_eo", 0) > 0) else None
    mode = "fairness" if fc else "none"
    gen = FairSyntheticGenerator(mode, None, backend="latent_diffusion" if mode == "none" else None, latent=lc, fairness=fc, extractor=extractor)
    gen.device = resolve_device(device or "auto")
    meta2 = dict(meta, latent_config=lc.to_dict(), fairness_config=fc.to_dict() if fc else None)
    if extractor is None:
        raise CheckpointError("this checkpoint needs the feature extractor it was trained with; pass extractor=")
    gen.latent = LatentGenerator.from_state(meta2, _torch_load(os.path.join(path, "weights.pt")), extractor, device)
    gen.extractor = extractor
    gen.data_info = {"loaded_from_format": 1, "training_center_crop": center_crop}
    return gen
