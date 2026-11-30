"""Evaluate a generated set against the UNTOUCHED real test split: privacy, fairness, utility, quality (mode-relevant, or --all).

    python examples/evaluate.py --run work/run_pf --tiny [--all] [--independent-attacker]
--independent-attacker adds a ResNet-50 + metric-head re-identification attacker (ISIC notebook; a backbone the generator does not use;
downloads torchvision weights; with --tiny a differently seeded toy encoder stands in). Without an independent attacker / feature extractor
the report says so: the generator is then partly graded with its own encoders.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image

from _common import components, load_split
from fair_private_synthetic_images import FairSyntheticGenerator, MetricHeadAttacker, setup_logging

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--all", action="store_true"); ap.add_argument("--independent-attacker", action="store_true")
ap.add_argument("--tiny", action="store_true")
a = ap.parse_args()
setup_logging("WARNING")
info = json.load(open(os.path.join(a.run, "run_info.json")))
model = FairSyntheticGenerator.load(os.path.join(a.run, "checkpoint"), device="cpu" if a.tiny else None, **components(info["mode"], info["backend"], a.tiny))
train, test = load_split(a.run, "train"), load_split(a.run, "test")
syn = os.path.join(a.run, "synthetic")
meta = pd.read_csv(os.path.join(syn, "labels.csv"))
images = torch.stack([torch.from_numpy(np.array(Image.open(os.path.join(syn, "images", f)).convert("RGB"))).permute(2, 0, 1) for f in meta["file"]])
audit = pd.read_csv(os.path.join(a.run, "audit_map_DO_NOT_RELEASE.csv"))
kw = {}
if a.independent_attacker:
    if a.tiny:
        from fair_private_synthetic_images.toy import ToyImageEncoder
        enc = ToyImageEncoder(seed=123)
        feat = lambda u8: enc.encode(u8).numpy()
    else:
        from fair_private_synthetic_images import TorchvisionResNetEmbedder
        feat = TorchvisionResNetEmbedder()
    kw["attackers"] = [MetricHeadAttacker(feat, "ResNet-50 metric head" if not a.tiny else "toy metric head", epochs=5 if a.tiny else 40)]
    kw["feature_fn"], kw["feature_fn_independent"] = feat, True
small = dict(num_identities=10, gallery_per_id=2, n_boot=20) if a.tiny else {}
rep = model.evaluate((images, meta.drop(columns=["file"])), test_data=test, train_data=train, run="all" if a.all else "auto", audit_map=audit,
                     **small, **kw)
print(rep.summary())
json.dump(rep.to_dict(), open(os.path.join(a.run, "evaluation.json"), "w"), indent=2, default=str)
print("wrote", os.path.join(a.run, "evaluation.json"))
