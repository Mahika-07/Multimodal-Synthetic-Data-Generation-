# Generator backends

**Type: concepts, then technical reference.** FairPrivSynth has two generators ("backends"): the **FairVAE**, a
neural network (default), and the **factor Gaussian copula**, a statistical model. This page explains both in plain
terms, compares them, and then gives the exact technical description.

Everything around the generator is shared: preprocessing, the fairness penalties, the stored codes with adaptive
privacy noise, the samplers, the label and sensitive-attribute strategies, the label repair, evaluation,
cross-validation and saving. Only the model in the middle differs. Select it with `model.backend` or with the presets
`variant_config("vae", mode)` / `variant_config("copula", mode)`.

## The FairVAE, intuitively

A **variational autoencoder (VAE)** is a neural network in two halves. The **encoder** reads a record (all its
columns) and compresses it into a short list of numbers, its **code** (also *latent code*; "latent" means hidden).
The **decoder** turns a code back into a full record. Training adjusts both halves until the decoder can rebuild the
training records from their codes, while the codes are kept spread out in a regular, smooth space.

* **How it learns:** by repeatedly encoding and rebuilding the training records and correcting its errors. It also
  learns to predict the target from the code, so the relation between features and outcome is kept. With fairness
  on, an *adversary* network tries to guess the sensitive group from the code, and the encoder is trained to defeat
  it ([fairness.md](fairness.md)).
* **How it generates:** by default it takes the stored code of a real training record (an *anchor*), mixes it with a
  nearby code, adds some noise, and decodes the result (`generation.sampler`; in privacy-only mode the noised stored
  code is decoded directly). The new record is "in the neighbourhood" of real records but not a
  copy.
* **Numbers and categories:** numbers are rebuilt as values; each categorical column is rebuilt as a choice among its
  categories; missing-value indicators as yes/no.
* **The target:** predicted by a small extra network from the code, combined with the anchor's label
  (`generation.label_strategy`).
* **Strengths:** flexible, can represent non-linear relations and interactions between columns, handles
  multi-class targets without a natural order.
* **Limitations:** a neural network needs enough data; on very small tables its results vary between runs. Column
  distributions are approximated rather than matched exactly (`generation.marginal_calibration` can help).
* **Compute:** PyTorch on CPU is enough; a CUDA GPU can speed up large tables. Training time grows with rows ×
  epochs; the tutorial's 1,000 rows train in seconds on a laptop.
* **When to use it:** the default choice, and the better candidate for complex relations or unordered multi-class
  targets.

## The factor Gaussian copula, intuitively

A **Gaussian copula** separates two things: the shape of each column on its own (its *marginal distribution*: which
values occur and how often) and how the columns move together (their *dependence*). It keeps each column's real
distribution exactly, by mapping values through their ranks, and describes the dependence with a table of
correlations, as if all columns were bell-shaped ("Gaussian") underneath.

* **Factors:** rather than one correlation for every pair of columns, a *factor* copula explains the dependence
  through a small number of hidden **factors** (`model.copula_factors`, default 24). Each factor is a pattern that
  several columns follow together, for example "older applicants have higher income and more savings". The
  **factor variance** (`history["factor_variance_explained"]`) is the share of the dependence the factors capture;
  the rest of each column's variation is drawn independently of the other columns.
* **How it learns:** it measures each column's distribution and the correlations between columns on the training
  rows, then fine-tunes its encoder and decoder with the same fairness penalties and training schedule as the VAE.
* **How it generates:** like the VAE, from the stored code of an anchor record plus noise; the decoded values are
  mapped back through each column's real distribution.
* **Numbers and categories:** numbers through their empirical distribution (only values in the observed range, by
  default close to observed values); categories are placed on an axis in a meaningful order (by their average
  target when available) and decoded back to a category.
* **The target, chained gradient boosting:** a copula links the target to the features only through correlations and
  misses threshold effects ("approved if income > X"). By default the copula therefore generates the features, and a
  separate **gradient-boosting model** (a standard prediction model made of many small decision trees), trained on the
  training rows, draws the target from the generated features. See
  [the technical details](#chained-gradient-boosting-target-default).
* **Strengths:** column distributions match the real ones closely; a classical, inspectable statistical model;
  CPU only; with explanations enabled you can read which relationships it kept ([evaluation.md](evaluation.md#explaining-the-results)).
* **Limitations:** can only represent monotone relations ("more A goes with more B"); yes/no columns and categories
  are approximated on an ordered axis, so relationships involving them can be weakened; an unordered multi-class
  target is put on one axis in code order; the chained target model is fitted on the training rows without privacy
  noise ([privacy.md](privacy.md#what-the-noise-does-not-cover)).
* **Compute:** CPU only; its linear encoder and decoder are cheap to train. The saved model contains each column's
  sorted training values, so it grows with the number of rows.
* **When to use it:** when matching each column's distribution matters most, when you want a statistical model, or
  as a comparison for the VAE.

## Practical comparison

| Question | FairVAE (`"vae"`) | Factor copula (`"copula"`) |
|---|---|---|
| Model type | neural network | statistical (Gaussian copula with factors) |
| Single-column distributions | approximated (optionally calibrated) | matched closely |
| Non-linear relations, interactions | can be learned | only monotone relations |
| Unordered multi-class target | handled | approximated on one axis |
| Needs | PyTorch; GPU optional | CPU only |
| Fairness penalties, privacy noise, presets | yes | yes |
| Target generation | the model's target head, combined with the anchor's label | a gradient-boosting model of target given features (default) |

Neither backend is better in general. **Compare both on your data** with cross-validation
([cross_validation.md](cross_validation.md)), for example with `variant_config("vae", mode)` and
`variant_config("copula", mode)`. In the paper's experiments on five benchmark datasets, the `vae` preset with
marginal calibration had the lower mean KS distance (closer single-column distributions) and the `copula` preset the
lower correlation error on four of them; that is evidence about those datasets and settings, not a guarantee for
yours.

## Summary table

| | `"vae"` (default) | `"copula"` |
|---|---|---|
| Model | FairVAE: MLP encoder/decoder, target head, sensitive-attribute adversary | factor Gaussian copula over [features, target] with empirical marginals; linear encoder/decoder |
| Fairness losses | on the latent code | on the copula latent code, same schedule and weights |
| Adaptive latent noise | yes | yes |
| Targets | classification, regression, none | classification, regression, none |
| Synthetic target | label head, combined with the anchor's label by `generation.label_strategy` | by default drawn from a gradient-boosting model of target given features (`model.copula_target`) |
| Device | CUDA if available, else CPU | CPU |
| Saved as | `model.pt` (PyTorch state dict) | `copula_model.joblib` (pickle; contains the empirical marginals) |

## Technical details: FairVAE

* **Encoder**: three `Linear–LayerNorm–SiLU` blocks (with dropout) mapping the encoded features to a latent mean and
  log-variance (clamped to [−8, 8]); `z` is sampled with the reparameterisation trick.
* **Decoder**: four linear layers back to the encoded feature vector. With `model.decoder_conditions_on_s=True` its
  input is `[z, one-hot(s)]`, so features that act as proxies of the sensitive attribute are reconstructed
  consistently with the sensitive value.
* **Target head** `y_head`: predicts the label (or the standardised regression target) from `z`.
* **Sensitive head** `s_head`: predicts the sensitive value from `[z, y]`. With the fairness losses it is an adversary
  behind a gradient-reversal layer.
* Optional **linear SCM layer** over the latent space (`model.use_causal_scm`; an unvalidated ablation switch).

The loss terms and schedules are given in [methodology.md](methodology.md). Network size and training length follow
the size tiers in [configuration.md](configuration.md) unless `training.auto_size=False`.

## Technical details: factor Gaussian copula

1. **Marginals.** Every encoded feature dimension (continuous value, missing indicator, ordinal level, and each
   categorical block as one dimension) and the target are turned into normal scores `u = Φ⁻¹(F(v))` with the
   training empirical CDF. Ties of discrete columns are broken by the randomised distributional transform.
2. **Category order.** A Gaussian copula represents monotone relations only, so categories are placed on their axis
   in order of their mean training target when that mean is meaningful (binary label or regression target), and by
   frequency otherwise. A multiclass target is one axis in the order of its class codes; for multiclass targets
   without a natural order the VAE may represent the data better.
3. **Dependence.** A Ledoit–Wolf shrunk correlation matrix `R` of the normal scores, approximated by its top
   `k = model.copula_factors` principal factors (`u = Λz + ε`, `ε ~ N(0, Ψ)`); `copula_factors=None` gives the
   full-rank copula. The latent code is `z = U W_enc` and the decoder `U_hat = z W_dec + b` (plus a sensitive-attribute
   offset with a conditioned decoder). Before fine-tuning this is exactly the (factor) Gaussian copula.
4. **Fairness fine-tuning.** The linear encoder/decoder are trained with the same loss weights, fairness schedule,
   stratified batches and early-stopping rule as the VAE: reconstruction MSE in normal-score space, a target loss on
   the target coordinate, and the adversary / conditional MMD / HSIC on `z`. The encoder is deterministic, so the
   VAE's consistency term is zero and its KL term becomes a small L2 penalty on `z`.
5. **Decoding.** Decoded scores are re-standardised with constants estimated on the training latents, the unique
   part `ε` is added with a fresh draw (factor model), and the scores are mapped back through the empirical quantile
   functions: a step function for discrete dimensions, linear interpolation for continuous ones, or a kernel-smoothed
   draw with `model.copula_smooth_marginals=True`.

### Chained gradient-boosting target (default)

With `model.copula_target="gradient_boosting"` the target column of each generated table is replaced by a draw from
a model of target given features, fit on the training rows:

* regression: `y = f(x) + r`, with `f` a shallow, regularised histogram gradient-boosting regressor (depth 3,
  200 iterations, learning rate 0.05, at least 10 rows per leaf, L2 1.0) and `r` resampled from `f`'s out-of-fold
  residuals on the training rows; values are clipped to the training range and rounded for an integer target;
* classification: `y ~ Categorical(p(x))` from a gradient-boosting classifier with the same settings.

`f` sees the encoded features, which exclude the sensitive attribute, so labels never depend on it directly (proxies
still act). The step runs after decoding and before the optional label repair. It exists because a Gaussian copula
links the target to the features through one correlation matrix and loses threshold relations.

**Privacy note.** `f` and its residual pool are derived from the training rows and are not covered by the latent
noise. Reports state this. `f` is saved as `copula_target.joblib`.

## Choosing a backend

* You want exact marginals, CPU-only training and a model that is a classical copula before fine-tuning →
  `"copula"`.
* Multiclass targets without a natural order, or strongly non-monotone category effects → prefer `"vae"`.
* Otherwise compare both on your data with `evaluate_cv`.

```python
from fairprivsynth import DatasetSpec, SynthConfig, TabularSynthesizer
from fairprivsynth.datasets import MIXED_SPEC_KW, make_mixed_dataset

df = make_mixed_dataset(n=600, seed=0)
copula = TabularSynthesizer(
    DatasetSpec(**MIXED_SPEC_KW),
    SynthConfig(mode="both", random_state=0).with_overrides(model={"backend": "copula", "copula_factors": 12}),
).fit(df, holdout_size=0.2)
print(copula.history["factor_variance_explained"], copula.sample(5, seed=0))
```
