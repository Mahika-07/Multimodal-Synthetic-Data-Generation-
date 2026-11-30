"""Fit any of the four modes on a metadata-described dataset and write a checkpoint + the splits used.

    python examples/train.py --mode privacy_fairness --metadata work/custom/metadata.csv --image-root work/custom/images \
        --path-column file --target-column has_disk --sensitive-columns tint --attribute-columns stripe --identity-column subject \
        --positive has_disk=yes tint=red --out work/run_pf --tiny
    --mode none needs --backend latent_diffusion | pretrained_decoder.  --tiny = toy models on CPU (meaningless images / numbers).
    Without --tiny: pretrained models are downloaded; the defaults are the notebooks' (latent: 128 px, 12000 diffusion steps;
    privacy: --privacy-preset isic_v3 (default) or celeba_v2).
"""
import argparse
import json
import os

from _common import components, configs, save_run_info, save_split
from fair_private_synthetic_images import DatasetConfig, FairnessConfig, FairSyntheticGenerator, IntegrationConfig, setup_logging

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["none", "privacy", "fairness", "privacy_fairness"])
ap.add_argument("--backend", default=None, choices=[None, "latent_diffusion", "pretrained_decoder"])
ap.add_argument("--metadata", required=True); ap.add_argument("--image-root", default=None); ap.add_argument("--path-column", default="path")
ap.add_argument("--target-column", default="target"); ap.add_argument("--sensitive-columns", nargs="*", default=[])
ap.add_argument("--attribute-columns", nargs="*", default=[]); ap.add_argument("--identity-column", default=None)
ap.add_argument("--positive", nargs="*", default=[], help="column=value pairs for non-0/1 label columns")
ap.add_argument("--center-crop", type=int, default=None)
ap.add_argument("--lam-fair", type=float, default=10.0); ap.add_argument("--lam-eo", type=float, default=3.0)
ap.add_argument("--privacy-preset", default="isic_v3", choices=["isic_v3", "celeba_v2"])
ap.add_argument("--identity-any-columns", nargs="*", default=[], help="identity-level 'any image positive' columns (ISIC: the target)")
ap.add_argument("--min-label-agreement", type=float, default=0.8); ap.add_argument("--on-label-mismatch", default="raise", choices=["raise", "warn"])
ap.add_argument("--out", default="work/run"); ap.add_argument("--tiny", action="store_true")
a = ap.parse_args()
setup_logging("INFO")

dc = DatasetConfig(image_root=a.image_root, metadata_path=a.metadata, path_column=a.path_column, target_column=a.target_column,
                   sensitive_columns=a.sensitive_columns, attribute_columns=a.attribute_columns, identity_column=a.identity_column,
                   positive_values=dict(kv.split("=", 1) for kv in a.positive), center_crop=a.center_crop)
kw = configs(a.mode, a.backend, a.tiny, a.privacy_preset, identity_any_columns=a.identity_any_columns) if a.mode in ("privacy", "privacy_fairness") \
    else configs(a.mode, a.backend, a.tiny)
if a.mode in ("fairness", "privacy_fairness"):
    kw["fairness"] = FairnessConfig(a.lam_fair, a.lam_eo)
if a.mode == "privacy_fairness":
    kw["integration"] = IntegrationConfig(min_label_agreement=a.min_label_agreement, on_label_mismatch=a.on_label_mismatch)
os.makedirs(a.out, exist_ok=True)
model = FairSyntheticGenerator(a.mode, dc, backend=a.backend, checkpoint_dir=os.path.join(a.out, "checkpoint"), **kw, **components(a.mode, a.backend, a.tiny))
try:
    report = model.fit()
finally:
    if model.fit_report is not None:
        json.dump(model.fit_report.to_dict(), open(os.path.join(a.out, "fit_report.json"), "w"), indent=2)
for name in ("train", "validation", "test"):
    if name in model.splits:
        save_split(model.splits[name], os.path.join(a.out, f"split_{name}.csv"))      # evaluation must use exactly these held-out images
save_run_info(a.out, model.splits["train"], a.mode, model.backend, a.tiny)
print(report.summary())
print("checkpoint:", os.path.join(a.out, "checkpoint"), "| CONFIDENTIAL: it contains information derived from the training images")
