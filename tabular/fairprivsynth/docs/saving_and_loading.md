# Saving and loading models

**Type: guide and reference.** A fitted synthesizer can be saved to a folder and loaded later, in another script or
on another computer with FairPrivSynth installed, to generate more records **without retraining** and without the
original data. Two warnings first:

> * **A saved model is derived from the training data** and must be protected like it ([below](#privacy-a-saved-model-is-derived-from-the-training-data)).
>   To share results, share the synthetic CSV, not the model.
> * **Loading runs code from the folder** (pickle files). Only load folders you created or trust ([below](#security-only-load-trusted-directories)).

```python
from fairprivsynth import DatasetSpec, SynthConfig, TabularSynthesizer, split_data
from fairprivsynth.datasets import make_sample_dataset

df = make_sample_dataset(n=800, seed=0)
spec = DatasetSpec(label="approved", sensitive="sex")
split = split_data(df, spec, val_size=0.0, test_size=0.25, seed=0)

syn = TabularSynthesizer(spec, SynthConfig(mode="both", random_state=0)).fit(split.train)
syn.save("model_dir")

loaded = TabularSynthesizer.load("model_dir")
assert loaded.sample(20, seed=1).equals(syn.sample(20, seed=1))      # same rows on CPU
report = loaded.evaluate(holdout=split.test, train=split.train)
```

## Reusing a saved model without retraining

Every run folder written by `run_experiment` contains `model/`. To generate more data from it, load and sample, or
use `sample_from_saved_model`, which writes a separate sampling folder (`synthetic.csv`, both reports and the
figures that can be computed) and never retrains or modifies the model:

```python
from fairprivsynth import sample_from_saved_model

run = sample_from_saved_model("model_dir", n=200, seed=2, out_dir="sampling_run", verbose=False)
run_eval = sample_from_saved_model("model_dir", n=200, seed=2, out_dir="sampling_run_evaluated",
                                   real_data=split.test, train_data=split.train, verbose=False)
```

Without `real_data` the sampling report contains only checks of the synthetic table itself; metrics that need real
data are listed as not available, never estimated. With `real_data` (records not used for training) the similarity,
usefulness and fairness metrics are computed; the privacy attacks additionally need `train_data`, the original
training records. From the command line: `fairprivsynth resample --model model_dir --n 200`.

## What is written

| File | Content | Format |
|---|---|---|
| `config.json` | the user configuration | JSON |
| `effective_config.json` | the configuration after size tiering | JSON |
| `meta.json` | library version, dataset spec, size tier, fit information, exclusions, training history summary, whether and how the latent bank was noised, environment | JSON |
| `model.pt` | VAE weights and constructor arguments (VAE backend) | PyTorch state dict, loaded with `weights_only=True` |
| `copula_model.joblib` | the copula model including its empirical marginals (copula backend) | pickle |
| `preprocessor.joblib` | the fitted preprocessor (category lists, ranges, quantiles, imputer, scaling) | pickle |
| `label_repair.joblib` | the group classifier of the proxy label repair (if enabled) | pickle |
| `copula_target.joblib` | the chained gradient-boosting target model and residual pool (copula backend, default) | pickle |
| `bank.npz` | the latent bank: one latent code per training record, with that record's label and sensitive value | NumPy |

The training rows themselves are **not** saved. `save(path, include_bank=False)` omits the bank; such a model cannot
sample after loading.

## Security: only load trusted directories

`load` unpickles the `.joblib` files with joblib, and unpickling can execute arbitrary code. Only load model
directories that you created or that come from a source you trust, exactly as you would with any pickle file.

## Privacy: a saved model is derived from the training data

* The latent bank stores a latent code per training record together with the record's **real label and sensitive
  value**. With the adaptive latent noise the codes are noised, but the labels and sensitive values are not. A
  warning is logged when an un-noised bank is saved.
* The preprocessor stores category lists (including rare categories), numeric ranges and quantile grids of the
  training data; the copula stores sorted training values of every column; the label-repair and chained-target models
  are fitted on the training rows.

Treat a saved model directory like the training data: store it with the same access controls and do not publish it
as if it were anonymous.

## Behaviour after loading

* Sampling works as before and is reproducible for a given seed on CPU.
* The training rows are not available, so `evaluate()` needs `holdout=` (rows never used for fitting) and `train=`
  (for the privacy attacks and the real-data reference); `evaluate(original=...)` cannot check disjointness and warns.
* `with_privacy_noise` needs the training rows and is unavailable; `with_generation` works, except that enabling the
  label repair needs the training rows.
* A model saved by a different library version loads with a logged warning.
  Preprocessors saved before 0.5.2 do not support `generation.marginal_calibration`.
