# Benchmark datasets

**Type: reference.** You do not need any of these datasets to use FairPrivSynth on your own data: the
[tutorial](getting_started.md) uses a built-in fictional table. This page is for reproducing research results.

The library itself needs no external data: tests and examples use generated sample tables (`fairprivsynth.datasets`).
The original research used several public benchmark datasets. **None of them is distributed with this repository.**
`fairprivsynth.loaders` can fetch or read them; each has its own license and citation requirements, which you are
responsible for following.

| Name | Loader | Source | License / terms | Cite |
|---|---|---|---|---|
| Adult | `load_adult()` (downloads, needs `ucimlrepo`) | UCI Machine Learning Repository, id 2 | see the UCI dataset page | Becker & Kohavi (1996), Adult, UCI ML Repository, doi:10.24432/C5XW20 |
| German credit | `load_german()` (downloads) or `load_german_file(path)` (local `german.data`) | UCI Statlog (German Credit Data), id 144 | CC BY 4.0 (per UCI) | Hofmann (1994), Statlog (German Credit Data), UCI ML Repository, doi:10.24432/C5NC77 |
| Heart disease (Cleveland) | `load_heart()` (downloads) or `load_heart_file(path)` (local `processed.cleveland.data`) | UCI Heart Disease, id 45 | CC BY 4.0 (per UCI) | Janosi, Steinbrunn, Pfisterer & Detrano (1989), Heart Disease, UCI ML Repository, doi:10.24432/C52P4X |
| Cirrhosis | `load_cirrhosis()` (downloads) | UCI Cirrhosis Patient Survival Prediction, id 878 | see the UCI dataset page | see the UCI dataset page |
| COMPAS | `load_compas()` (downloads from GitHub) | ProPublica, [`compas-analysis`](https://github.com/propublica/compas-analysis), `compas-scores-two-years.csv` | **no license is declared in the repository**; check the reuse terms yourself | Angwin, Larson, Mattu & Kirchner (2016), "Machine Bias", ProPublica |

Verify the license on the source page before using a dataset; the entries above were checked in November 2026 and
may change. Downloads happen only when a loader is called, never on import.

```python
from fairprivsynth.loaders import DATASET_SPECS, load_heart_file

df = load_heart_file("data/heart_cleveland.data")      # a local copy of UCI's processed.cleveland.data
spec = DATASET_SPECS["heart"]                           # DatasetSpec(name="heart", label="target", sensitive="sex", ...)
```

## Ethical considerations

These datasets describe real people and are known to contain historical biases (COMPAS in particular has a large
literature on its measurement problems). They are useful for studying fairness and privacy methods; results on them
do not transfer automatically to other populations or applications. The sensitive attributes used in the benchmarks
(sex, race) are coarse and do not capture the identities of the people concerned.

## Integration tests with real data

`tests/integration/` contains slow tests that check the local-file loaders and reproduce the original research implementation's
Heart protocol. They are skipped unless the files are available:

```bash
export FAIRPRIVSYNTH_HEART=/path/to/processed.cleveland.data
export FAIRPRIVSYNTH_GERMAN=/path/to/german.data
python -m pytest -q tests/integration
```

Alternatively put the files at `data/heart_cleveland.data` and `data/german.data` in the repository root (the `data/`
directory is git-ignored).
