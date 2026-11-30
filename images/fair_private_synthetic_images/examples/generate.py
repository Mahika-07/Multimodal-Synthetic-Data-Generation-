"""Load a checkpoint and generate a synthetic set.

    python examples/generate.py --run work/run_pf --n 200 --tiny                 # composition: the mode's default
    python examples/generate.py --run work/run_f --n 200 --composition custom --custom 0_0=1 0_1=1 1_0=2 1_1=4 --tiny
Composition control (natural | sensitive_balanced | group_balanced | custom) exists only in the fairness modes.
Privacy modes: file names are shuffled and carry no source information; the output -> source table is written OUTSIDE the release folder
(``<run>/audit_map_DO_NOT_RELEASE.csv``): it is the re-identification key.
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

from _common import components
from fair_private_synthetic_images import FairSyntheticGenerator, GenerationConfig, setup_logging

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--n", type=int, default=1000); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--composition", default=None); ap.add_argument("--custom", nargs="*", default=None)
ap.add_argument("--policy", default="report", choices=["report", "shrink", "raise"])
ap.add_argument("--no-filter", action="store_true", help="fairness modes: skip the quality gates")
ap.add_argument("--tiny", action="store_true")
a = ap.parse_args()
setup_logging("INFO")
info = json.load(open(os.path.join(a.run, "run_info.json")))
model = FairSyntheticGenerator.load(os.path.join(a.run, "checkpoint"), device="cpu" if a.tiny else None,
                                    **components(info["mode"], info["backend"], a.tiny))
custom = {k: float(v) for k, v in (kv.split("=") for kv in a.custom)} if a.custom else None
gcfg = GenerationConfig(num_images=a.n, seed=a.seed, composition=a.composition, custom_proportions=custom, shortfall_policy=a.policy,
                        quality_filter=False if a.no_filter else None, ddim_steps=4 if a.tiny else 50)
images, meta = model.generate(gcfg)
report = model.last_report
print(report.summary())
out = os.path.join(a.run, "synthetic")
os.makedirs(os.path.join(out, "images"), exist_ok=True)
order = np.random.default_rng(a.seed + 8).permutation(len(meta)) if info["mode"] in ("privacy", "privacy_fairness") else np.arange(len(meta))
files = [""] * len(meta)
for k, j in enumerate(order):
    files[j] = f"synthetic_{k:05d}.png"
    Image.fromarray(images[j].permute(1, 2, 0).numpy()).save(os.path.join(out, "images", files[j]))
meta.assign(file=files).to_csv(os.path.join(out, "labels.csv"), index=False)
report.audit_map.assign(file=files).to_csv(os.path.join(a.run, "audit_map_DO_NOT_RELEASE.csv"), index=False)
if hasattr(report, "to_dict"):
    json.dump(report.to_dict(), open(os.path.join(a.run, "generation_report.json"), "w"), indent=2, default=str)
print(f"wrote {len(files)} images + labels.csv to {out}; audit map (confidential) to {a.run}")
