"""Privacy: the adaptive latent noise, how strong to make it, and how to read the attack results.

    python examples/privacy_mechanisms.py [--out outputs/privacy_mechanisms]

Input: none (offline sample data).

The adaptive latent noise (modes ``privacy`` / ``both``) adds noise to the stored training latents, with a scale
derived from the data. Its effect is measured with attacks: membership inference, attribute inference and the
distance to the closest training record. The script

1. trains one model without noise and writes its run folder;
2. re-noises that model's latent bank at several levels with ``with_privacy_noise`` (no retraining) and writes one
   run folder per level, so the privacy sections of the reports can be compared;
3. trains a model in ``privacy`` mode and adds the built-in privacy-noise trade-off (``noise_levels=``), which
   appears in both reports and as ``visualizations/noise_tradeoff.png``.
"""

from __future__ import annotations

import argparse
import os

from fairprivsynth import DatasetSpec, SynthConfig, run_experiment, save_experiment
from fairprivsynth.datasets import SAMPLE_COLUMN_DESCRIPTIONS, make_sample_dataset
from fairprivsynth.reporting.explanations import fmt_num

ATTACKS = ("mia_auc", "mia_advantage", "aia_member_gap", "tstr_score", "mean_ks")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="outputs/privacy_mechanisms", help="output folder")
    ap.add_argument("--epochs", type=int, default=40, help="training epochs (small for a fast demo)")
    a = ap.parse_args()

    df = make_sample_dataset(n=1200, seed=0)
    spec = DatasetSpec(name="sample", label="approved", sensitive="sex")
    fast = {"training": {"epochs": a.epochs, "auto_size": False}}
    common = dict(holdout_size=0.25, column_descriptions=SAMPLE_COLUMN_DESCRIPTIONS, verbose=False)

    # 1. no noise
    base = run_experiment(df, spec, SynthConfig(mode="none", random_state=3).with_overrides(**fast),
                          out_dir=os.path.join(a.out, "no_noise"), name="No privacy noise", **common)  # fmt: skip
    results = [("no noise", base)]
    # 2. the same model, re-noised at several levels (no retraining)
    for sigma in (0.1, 0.5, 1.0):
        noisy = base.synthesizer.with_privacy_noise(target_sigma=sigma)
        synthetic = noisy.sample(len(base.synthetic), seed=3)
        report = noisy.evaluate(synthetic=synthetic)
        res = save_experiment(noisy, synthetic, report, os.path.join(a.out, f"noise_{sigma:g}"),
                              name=f"Latent noise target_sigma={sigma:g}", data=df,
                              column_descriptions=SAMPLE_COLUMN_DESCRIPTIONS, verbose=False)  # fmt: skip
        results.append((f"target_sigma={sigma:g}", res))
    # 3. privacy mode with the noise trade-off in the reports
    private = run_experiment(df, spec, SynthConfig(mode="privacy", random_state=3).with_overrides(**fast),
                             out_dir=os.path.join(a.out, "privacy_mode"), name="Privacy mode with noise trade-off",
                             noise_levels=[0.0, 0.1, 0.5, 1.0], **common)  # fmt: skip
    results.append(("mode=privacy", private))

    print(f"\n{'run':<20}" + "".join(f"{k:>22}" for k in ATTACKS))
    for name, res in results:
        print(f"{name:<20}" + "".join(f"{fmt_num(res.report.metrics.get(k)):>22}" for k in ATTACKS))
    print("\nrun folders:\n" + "\n".join(f"  {res.out_dir}" for _, res in results))


if __name__ == "__main__":
    main()
