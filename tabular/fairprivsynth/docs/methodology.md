# Method details

**Type: technical reference for researchers.** For plain-language introductions read [backends.md](backends.md),
[fairness.md](fairness.md) and [privacy.md](privacy.md) first; terms are defined in the [glossary](glossary.md).

This page describes exactly what the code does, step by step, for the default FairVAE backend (the copula backend is
described in [backends.md](backends.md)). The method was extracted from an original research implementation; deliberate
deviations from it are marked **Δ**. Section 9 lists ideas that are **not**
implemented.

## 1. Data preparation

1. **Validation** (`schema.py`): unsupported inputs raise `UnsupportedDataError` (datetime/period/timedelta,
   complex, list/dict cells, ±inf, duplicate or non-string column names, < 10 rows).
2. **Row exclusions**: rows with a missing label or sensitive value are dropped (original `prepare_dataset`) and
   counted in `ExclusionReport`. No other rows are ever dropped.
3. **Roles**: a missing label / sensitive role is replaced internally by a constant sentinel column so the same
   model serves every case (+). Sentinels never appear in outputs.
4. **Type inference** (original rules): bool → categorical; numeric → continuous; object columns that are ≥ 90 %
   numeric (incl. censored values like `>25.8`) → continuous; otherwise categorical. Explicit `DatasetSpec`
   overrides (`categorical`, `numerical`, `ordinal`) win (+). Integer codes stay continuous unless declared or
   `preprocessing.integer_categorical_max_unique` is set (+, off by default to match the original implementation).
5. **Missingness plan**: 0 % → keep; ≤ `high_missing_threshold` (0.60) → keep + indicator; above → drop
   (reported in `ExclusionReport.columns_dropped`). See [data.md](data.md).

## 2. Encoding (`AdaptivePreprocessor`, fit on training rows only)

* Continuous: MICE (`IterativeImputer`, `max_iter=15`) when any value is missing, then standardisation with the
  fit-time mean/std; one binary missing-indicator column per column that had NaN.
* Ordinal: level index / (n_levels − 1) ∈ [0, 1]; level order from `DatasetSpec.ordinal` (+) or sorted values.
* Categorical: one-hot over training categories incl. `__missing__`; an unseen category encodes as an all-zero
  block (Δ: the original mapped it to category 0) and is counted in reports.
* Label: class index (classification) or standardised value (regression). Sensitive: group index.

## 3. FairVAE (`models/vae.py`)

* Encoder: `Linear(d,h)–LayerNorm–SiLU–Dropout ×2, Linear–LayerNorm–SiLU` → `mu`, `logvar` (clamped to [−8, 8]).
* Reparameterisation `z = mu + ε·exp(logvar/2)`; optional `LinearSCM` layer (ablation, off by default).
* Decoder: `Linear(k,h)–LayerNorm–SiLU–Dropout, Linear–LayerNorm–SiLU, Linear–SiLU, Linear(h,d)` (linear output;
  per-type losses below act on logits / values).
* Target head `y_head`: `k→128→64→n_y` (SiLU, dropout 0.2).
* Sensitive adversary `s_head`: input `[z, y_cond]` (`y_cond` = one-hot true label during training, softmax of
  `y_head` otherwise) through a gradient-reversal layer with strength α; `k+|y|→128→64→n_s` (LeakyReLU 0.2).

Defaults: hidden 128, latent 32, dropout 0.10, overridden by the size tier (Tiny < 100 rows, Small < 500,
Medium < 3000, Large) unless `training.auto_size=False`.

## 4. Training objective (`training.py`, `losses.py`)

```
L = w_recon·L_recon + w_clf·L_clf + w_consistency·MSE(z, sg(mu)) + w_kl·KL(q(z|x) || N(0,I))
    [+ λ_adv(t)·CE(s_head(GRL_α([z, y])), s) + λ_mmd(t)·cMMD(mu; s | y) + λ_hsic(t)·HSIC(mu, s)]   fairness only
    [+ w_scm·DAG penalty]                                                                         SCM ablation only
```

* `L_recon`: mean over feature blocks of MSE (continuous, ordinal), cross-entropy (each categorical block),
  BCE-with-logits (missing indicators).
* `L_clf`: class-weighted cross-entropy (weights ∝ 1/class count, normalised to mean 1) or MSE (regression).
* cMMD: mean over target buckets (class, or 5 quantile bins for regression) and group pairs of the biased Gaussian
  MMD² between groups' `mu`; **Δ** one pooled median bandwidth (`fairness.legacy_mmd_bandwidth=True` restores the
  original implementation's per-term bandwidth).
* HSIC: linear-kernel biased HSIC between `mu` and the group (scalar for 2 groups as in the original implementation; **Δ** one-hot
  for > 2).
* Schedule: λ(t) = λ_max · clip((t − warmup)/(T − warmup), 0, 1)², warm-up `min(10, T//4)`; α(t) =
  min(max_alpha, (t+1)/(T//2)·max_alpha).
* Defaults (original): w_recon 1, w_clf 3, w_adv 1, w_mmd 2, w_hsic 1, w_consistency 0.25, w_kl 0.002, w_scm 0.1,
  max_alpha 2, AdamW lr 1e-3, weight decay 1e-5, gradient clip 5, patience 30 (tier-dependent).
* Batches: `WeightedRandomSampler` with weight 1/count of the (target bucket × sensitive group) stratum,
  sampling with replacement, seeded generator.
* Early stopping on validation loss `L_recon + w_clf·L_clf`; best weights restored. **Δ** validation rows come
  from the training data (the original implementation used the held-out fold).

## 5. Privacy mechanism (`privacy/noise.py`)

After training, all training rows are encoded to `mu`. For each latent `z_i`, `d_i` = mean distance to its k
nearest latent neighbours (itself included, as in the original implementation); `s_i = min(d_i, P95(d)) · σ`; `z̃_i = z_i +
N(0, s_i² I)`. Presets per dataset name (heart σ 0.12/k 20, german 0.09/15, cirrhosis 0.15/25,
adult/compas 0.05/10; default 0.05/10). Noise is applied once at fit time (**Δ** the original implementation re-noised per
generation call; repeated independent re-noisings would average out). See [privacy.md](privacy.md).

## 6. Generation (`generation.py`)

1. **Latent bank**: training `mu` (none/fairness) or noised `mu` (privacy/both), with the training labels and
   sensitive values.
2. **Anchors**: `n` indices drawn with replacement, an equal share per non-empty (target bucket × group) cell
   (remainder to the first cells), shuffled.
3. **Latent sampler** (`generation.sampler="auto"` reproduces the original implementation):
   * interpolation (n_bank < 3000): neighbour = random one of the anchor's k−1 nearest bank latents (k = 10);
     `z = a·z_anchor + (1−a)·z_nb`, `a ~ Beta(2,2)`, plus `N(0, (noise_scale·std_j·(1 + ‖z_anchor − z_nb‖))²)`
     per dimension j, clipped to the bank's 1st–99th percentiles;
   * jitter (n_bank ≥ 3000; the original implementation called it "gaussian"): `z_anchor + N(0, (noise_scale·std_j)²)`;
   * anchor (privacy-only mode): the noised anchor latent itself.
4. **Decoding**: decoder output → categorical argmax, continuous un-standardised, ordinal rounded to the nearest
   level. **Δ** by default numeric values are clipped to the training range, integer-valued columns rounded and
   original Python types restored (`generation.enforce_domain=False` reproduces the original implementation). By default the output
   has no missing values: numeric gaps stay imputed and the `__missing__` category is never emitted;
   `generation.restore_missingness=True` re-inserts missing values where the decoded missing indicator fires.
   Optional `generation.marginal_calibration` rank-maps numeric features onto the training distribution.
5. **Labels**: hybrid (default) = model prediction if its softmax confidence ≥ 0.8, else the anchor's label
   (regression: mean of both); classifier = model prediction (privacy-only mode); anchor = anchor's label.
6. **Sensitive attribute**: copied from the anchor (default), or drawn from the training group frequencies, uniformly
   or from P(s | label) (`generation.sensitive_strategy`). Order: label first, then the sensitive value, then
   decoding (the decoder may be conditioned on the sensitive value).
7. **Post-processing** (opt-in): copula backend only, the chained gradient-boosting target ([backends.md](backends.md));
   then the proxy-aware label repair ([fairness.md](fairness.md#proxy-aware-label-repair)).

## 7. Evaluation protocols

* `evaluate(original=df)` after `fit(df, holdout_size=…)`: held-out = rows of `df` not used by `fit`.
* `evaluate_holdout(df)`: one stratified split, fresh model.
* `evaluate_cv(df, n_splits=5)`: one fresh model per fold, preprocessing and early stopping inside the fold.
Metric definitions: [evaluation.md](evaluation.md); protocols: [cross_validation.md](cross_validation.md).

## 8. Opt-in options and the named presets

The `vae` and `copula` presets (`fairprivsynth.variants`, [user_guide.md](user_guide.md#named-variants)) switch on
the following opt-in options. The paper's ablation tests each of them on five datasets
([`research`](../research/README.md)).

| options changed | motivation |
|---|---|
| `generation.anchor_strategy="proportional"` | the original implementation draws an equal number of anchors per (label x group) cell, which rebalances labels and groups (German: 70/30 labels became 45/55) |
| `fairness.ramp_epochs=50`, `training.early_stopping_start_epoch="auto"` | the original implementation ramps fairness weights until the last epoch while early stopping keeps an epoch ~5 checkpoint, so fairness was inactive in the selected model |
| `model.decoder_conditions_on_s=True` | decoder input `[z, one-hot(s)]` (VFAE-style), so proxy features stay consistent with `s` |
| `generation.sensitive_strategy="marginal"` | synthetic `s` drawn from training group frequencies instead of copied from the real anchor |
| `generation.label_repair="proxy"` | post-generation label repair ([fairness.md](fairness.md#proxy-aware-label-repair)) |

`generation.sensitive_strategy="label_conditional"` (draw `s` from training `P(s | label)`, which keeps real base
rates) is available as an option but is not part of either preset.

Generation order with these options: label first, then `s` (copied or sampled), then decode with `s`. The default
(`anchor`, unconditioned decoder) is byte-for-byte identical to earlier releases. Group-calibrated noise
(`privacy.group_calibration`: `manual` / `nn_ratio` / `val_auc`) multiplies each training latent's noise scale by a
per-group factor, searched on training-side data only (it is not part of either preset).

`anchor_strategy="proportional"` allocates anchors to cells by largest-remainder proportional to cell sizes.
`ramp_epochs=R` makes the fairness weights reach full strength at epoch warm-up + R (same quadratic shape).
`early_stopping_start_epoch="auto"` = warm-up + R, applied in every mode (also `none`) so comparisons are paired.

## 9. Possible future work (NOT implemented; each needs its own experiment)

* Early stopping on a loss that includes the fairness terms, or select by a validation fairness/utility trade-off.
* Mixed-type decoder heads (e.g. mode-specific normalisation for multi-modal numeric columns).
* Repeated (seed × fold) CV for tighter estimates on small data.
