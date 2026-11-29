# Reproducibility

**Type: guide.** Training and sampling involve randomness: which rows are held out, how batches are drawn, the noise
added to codes. A **seed** is a number that fixes this randomness, so the same seed gives the same result again. Set it
with `SynthConfig(random_state=42)` (the default is 42) and `sample(n, seed=...)`. Reproducing a result also requires
the same data, configuration, library versions and, for exact equality, a CPU.

## What is deterministic

* `SynthConfig.seed` (alias `random_state`, default 42) seeds Python, NumPy and PyTorch at the start of `fit`, and
  every stochastic component uses an explicitly seeded generator: data splits, the stratified batch sampler, the
  adaptive latent noise, anchors and samplers, the copula's decoding noise, the label repair and the downstream
  evaluation models.
* `sample(n, seed=s)` returns the same rows for the same fitted model and seed. The default sampling seed is
  `seed + 1000`.
* **On CPU**, the same data, configuration, seed and package versions give identical models, samples and metrics.
  This is tested (`tests/test_mechanisms.py`, `tests/test_copula.py`, `tests/test_release_fixes.py`).
* **On CUDA**, runs are seeded but not guaranteed bit-identical (non-deterministic GPU kernels, mixed precision).
  GPU execution is not covered by the tests.
* Results can change across versions of PyTorch, NumPy, pandas or scikit-learn (different random streams or numerical
  routines). Pin versions for long-term reproducibility.

Cross-validation uses seed `random_state + fold` for model, sampling and evaluation in each fold, and records the
splitter, strategy and test indices.

## What every report records

`report.reproducibility` (and the JSON report) contains the package version, the model and evaluation seeds, the fit
information (row counts, split strategy and sizes), the environment (Python, platform, CPU count, versions of NumPy,
pandas, scikit-learn, SciPy, PyTorch and joblib, CUDA availability, device) and a determinism note.
`report.configuration` contains the user configuration, the effective configuration after size tiering and the
resolved sampler and label strategy.

## Checklist for a reproducible study

1. Pin the environment (`pip freeze > requirements-lock.txt`) and record the library version.
2. Save the configuration (`SynthConfig.save_json`) and the dataset spec.
3. Fix seeds, and run several (e.g. 3 seeds × 5 folds) to report variability rather than one number.
4. Run on CPU when bit-for-bit reproducibility matters.
5. Keep the JSON reports: they contain the protocol, seeds, environment and test indices.
