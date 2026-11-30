# fair-private-synthetic-images

A dataset-agnostic library for synthetic image generation **with protections you choose explicitly**:

* **privacy:** latent identity anonymisation. This is an empirical anonymisation evaluated with
  re-identification and memorisation attacks. It is **not differential privacy**: there is no privacy budget and no formal guarantee.
* **fairness:** conditional MMD + soft Equalized-Odds encoder, conditional latent diffusion, composition control
  with default `group_balanced`, quality gates.

| `mode` | privacy | fairness | generator |
|---|---|---|---|
| `"none"` | off | off | `backend="latent_diffusion"`: the fairness stack with the unregularised (λ = 0) encoder · `backend="pretrained_decoder"`: the frozen decoder fed the real image embedding (the ORACLE) |
| `"privacy"` | **on** | off | frozen pretrained decoder (Kandinsky 2.2 by default) |
| `"fairness"` | off | **on** | latent diffusion trained from scratch |
| `"privacy_fairness"` | **on** | **on** | privacy at the data boundary, then the unchanged fairness pipeline trained **only on anonymised images** |

`mode` has no default. Protections are never switched on or off for you, and the configuration of a disabled mechanism is rejected rather than ignored.
This library does not claim that group-balanced composition is optimal or that any mode improves privacy or fairness on your data. That is what the evaluation modules are for.

## Status: what was verified

| | Status |
|---|---|
| All four modes end to end (fit → generate → evaluate → save → load → identical regeneration) | **yes, with toy models only**; the example scripts run for every mode with `--tiny` |
| Pretrained components (DINOv2, SD-VAE, CLIP, Kandinsky 2.2, FaceNet, ResNet-50) | **pretrained weights not run here** (no model downloads in the build environment). The `HFDualStreamExtractor`, `HFDinoEncoder` and `KandinskyDecoder` wrappers run on tiny randomly initialised transformers / diffusers modules (real `KandinskyV22Pipeline`, CLIP vision model, processors), including privacy mode end to end. `TorchvisionResNetEmbedder` and the FaceNet attacker are not exercised |
| GPU, fp16, realistic resolutions and training lengths | **not run** (CPU-only build) |
| Privacy, fairness, utility or image quality on any real dataset (CelebA, ISIC, yours) | **not measured by this repository** |
| `privacy_fairness` with pretrained models on real data | **not demonstrated**. The integration and its compatibility checks are implemented and exercised on toy models; whether its label check passes on your data is an empirical question (earlier ISIC experiments suggest it may fail there, see below) |
| CelebA / ISIC adapters | verified on synthetic files that mimic the formats |

## Install

```bash
pip install -e .                 # core: numpy, pandas, scipy, scikit-learn, torch, pillow
pip install -e ".[hf]"           # + diffusers, transformers, accelerate: UNet / schedulers and every pretrained HF component
pip install -e ".[eval]"         # + torchvision: ResNet-50 re-identification attacker / downstream backbone
pip install facenet-pytorch --no-deps   # only for the CelebA example's FaceNet attacker
```

Importing the package downloads nothing and imports none of diffusers, transformers, torchvision or facenet. Pretrained weights are
fetched only when you construct a reference component (`HFDualStreamExtractor()`, `HFDinoEncoder()`, `KandinskyDecoder()`,
`TorchvisionResNetEmbedder()`) without passing already-loaded modules. No Colab or Kaggle is needed. No license has been chosen yet; add one before distributing.

## Quick start

```python
from fair_synthetic_images import (FairSyntheticGenerator, DatasetConfig, GenerationConfig, PrivacyConfig, FairnessConfig)

dataset = DatasetConfig(
    image_root="data/images", metadata_path="data/metadata.csv", path_column="file",
    target_column="target", sensitive_columns=["gender"], identity_column="subject_id",
    attribute_columns=["glasses"],                       # optional extra binary attributes the privacy mechanism should preserve
    positive_values={"target": "yes", "gender": "F"},    # needed for non-0/1, non-±1 label values
)
generator = FairSyntheticGenerator(mode="privacy", dataset=dataset)   # builds DINOv2 + Kandinsky 2.2 on first use (downloads)
report = generator.fit()            # identity-disjoint train / validation / test split; test is kept untouched for evaluate()
print(report.summary())
images, metadata = generator.generate(GenerationConfig(num_images=1000, seed=42))
evaluation = generator.evaluate((images, metadata))   # mode-relevant sections; run="all" for everything available
generator.save("runs/privacy")
same = FairSyntheticGenerator.load("runs/privacy", semantic_encoder=generator.semantic_encoder, decoder=generator.decoder)
```

The other modes look like this:

```python
FairSyntheticGenerator("none", dataset, backend="latent_diffusion")       # or backend="pretrained_decoder"
FairSyntheticGenerator("fairness", dataset, fairness=FairnessConfig(lam_fair=10.0, lam_eo=3.0))
FairSyntheticGenerator("privacy_fairness", dataset, privacy=PrivacyConfig(), fairness=FairnessConfig())
```

* `images`: uint8 tensor (N, 3, R, R).
* `metadata`: the **intended** labels (source / conditioning labels), not measured ones. Pass an independent `attribute_classifier` to `evaluate` to measure them.
* In the privacy modes `metadata` contains **no source ids**. The output → real-source table is in `generator.last_report.audit_map`. It is the
  re-identification key: use it for evaluation and never release it (`examples/generate.py` writes it outside the release folder and shuffles file names).
* Pass your own splits with `fit(train, validation_data=..., test_data=...)`. Pass your own components with
  `extractor=` / `semantic_encoder=` / `decoder=` (interfaces in `encoders.py`). For CPU plumbing checks, `fair_synthetic_images.toy` has stand-ins.

## Datasets

There are three ways in:

* `DatasetConfig` with a CSV or DataFrame (one row per image).
* `DatasetConfig(layout="class_folders")`: `image_root/<target value>/*.png`, target only.
* `ImageDataset.from_torch_dataset(ds, ...)` for any map-style torch `Dataset` yielding `(image, {label: value})`.

`ImageDataset.from_arrays` covers in-memory arrays.

Columns:

* **target** (binary)
* **sensitive_columns** (binary; the fairness modes need exactly **one**, the privacy mode may preserve several or none)
* **attribute_columns** (binary)
* **identity_column** (subject / person / patient)
* `center_crop`

All label columns must be binary; one-hot encode categorical attributes yourself, as the ISIC adapter does for body sites.

The library raises clear errors for:

* missing labels, files, columns or identities;
* non-binary values;
* a single class;
* an empty (target, sensitive) cell (fairness / latent stack);
* images or identities shared between splits;
* identities with too few images for privacy (`PrivacyConfig.small_identities="raise" | "drop"`).

Splits are identity-disjoint, and identities are stratified by (any image positive, majority sensitive value).

**No identity column → no privacy mode.** The identity code, the adversarial identity removal, the Gaussian identity model, both guards and every
identity-based evaluation (verification, rank-k, linkage, source re-identification, subject-level memorisation) need repeated images per subject.
`fit` raises and lists exactly this. Modes `none` and `fairness` work without identities, but their splits are then image-level.

Dataset adapters are examples, never dependencies:

* `examples/celeba_adapter.py`: attribute / partition / identity files, the 178-px crop, the CelebA privacy preset, a FaceNet attacker.
* `examples/isic_adapter.py`: ISIC 2020 `train.csv`, patient ids, melanoma / female / age60 / body-site labels, the 40-photo cap, the ISIC preset,
  ResNet-50 attacker, 20-step / 256-px decoder.

## Configuration (only what the mode uses)

* `LatentConfig`: the fairness encoder and diffusion. 128 px, 12 000 steps, … Used by `fairness`, `privacy_fairness` and `none` + `latent_diffusion`.
* `FairnessConfig`: `lam_fair=10`, `lam_eo=3`, `mmd_factors`. λ = 0 / 0 is rejected; use mode `none` for the baseline.
* `PrivacyConfig`:
  * defaults = the ISIC preset (`isic_v3()`); `PrivacyConfig.celeba_v2()` = the CelebA preset;
  * `preserve_columns` default: target + sensitive + attribute columns;
  * `match_columns` default: target + sensitive;
  * `identity_any_columns`, noise levels, guard quantiles, `init_splitter_from` (import a `split_model*.pt` after a shape check).
* `IntegrationConfig` (`privacy_fairness` only): `samples_per_image`, `min_label_agreement=0.8`, `on_label_mismatch="raise" | "warn"`.
* `GenerationConfig`: `num_images`, `seed`, composition and quality gates.
  * `composition=None` means the mode's default: `group_balanced` in the fairness modes, `natural` otherwise.
  * Asking for another composition in `none` / `privacy` raises: composition control belongs to the fairness mechanism.
  * The quality gates are on by default only in the fairness modes, and exist only for the latent-diffusion backend.
  * `target_class=1` generates only images of that class (e.g. the rare class), from sources of that class, with the natural composition inside
    it. This is class-conditional sampling, available in every mode, not fairness composition control.
  * `source_class=0, target_class=1` (0.2.2, mode `none` + latent diffusion only) is **counterfactual** generation: codes of class-0 sources,
    requested label 1 (e.g. "this good item, with a defect"). It reassigns labels, so it is refused in the fairness modes. The model never saw
    these (code, label) pairs; keep the label verifier on and measure the result.
  * When the synthetic set has a single class, the quality evaluation compares it with real images of that class only (0.2.2).

Mode `none` with `backend="latent_diffusion"` works without a sensitive attribute (0.2.1): the generator is then conditioned on (z, target)
only. The fairness modes still require exactly one binary sensitive attribute.

Every default is a preset value, not a value tuned for your data. Defaults that were used are listed in the fit report.

## How `privacy_fairness` works (and what it does not claim)

The pipeline is privacy stage → checks → fairness stage → generation.

1. **Privacy stage.** It fits on the real training images and anonymises every training image (excluding its own identity) and every validation image,
   keeping the source labels.
2. **Compatibility checks.** These are enforced before the fairness stage:
   * target and sensitive attribute must be preserved by the privacy stage, so **the sensitive attribute is not anonymised in this mode**;
   * there must be exactly one sensitive attribute;
   * per (target, sensitive) cell, the share of anonymised images whose **measured** labels equal the source labels must reach `min_label_agreement`.
     Pass an independent `label_auditor`; otherwise the check uses a probe on the privacy encoder's own features and is flagged as not independent.
3. **Fairness stage.** The fairness pipeline is trained on anonymised images only. No real pixel reaches its encoder, diffusion model, conditioning
   bank or gates.
4. **Generation.** Composition control and gates apply exactly as in mode `fairness`.

Rejected alternatives: cMMD inside the splitter conflicts with its attribute
preservation, and anonymising fair outputs bypasses the fairness generator.

Neither objective's mathematics was changed. Whether the final images are both private and fair is measured, not assumed. Evidence from earlier ISIC
experiments (melanoma AUROC on its private images 0.526 vs 0.839 on real ones) suggests the label check may fail on similar data with the frozen decoder.

## Evaluation

`generator.evaluate(synthetic, run="auto" | "all" | [...])` runs the sections relevant to the mode, or everything that is possible, and lists every skipped
section with its reason. Any section is also available as a plain function in `evaluation/`.

**Privacy** (`evaluation/privacy.py`):
* the unseen-identity protocol: probe photo anonymised, the attacker holds gallery photos;
  * verification match rate at the FAR-1 % threshold;
  * rank-1 / rank-5 identification and linkage to the original;
  * references for a random stranger and a same-attribute stranger;
  * an attack-strength sanity row and a warning;
* latent identity leakage on held-out photos of training identities;
* calibrated memorisation of training identities (too-close rates, targeted linkage vs placebo vs chance);
* source re-identification of the **released** set (in any mode whose data has identities), with a real-photo reference;
* per-group privacy.

**Fairness** (`evaluation/fairness.py`):
* DP gap, EO gap, group-wise TPR / FPR and utility for classifiers trained on synthetic, real and real + synthetic data, evaluated on real test data;
* requested vs realised composition and quality-filter rejection rates per group;
* intended vs measured composition (with an `attribute_classifier`).

**Utility** (`evaluation/utility.py`):
* label / attribute preservation (balanced accuracy, AUROC);
* downstream classifiers on untouched real test data (real only / real + synthetic / TSTR), with identity-bootstrap CIs, AP and sensitivity at 90 % specificity.

**Quality** (`evaluation/quality.py`):
* Fréchet distance, KID, precision / recall / density / coverage in a feature space you choose, next to a real-vs-real reference;
* diversity.

This is not Inception-FID unless you pass Inception features.

**Independence.** By default the generator's own encoder supplies the features and the attacker, and the report then says **not independent**. Pass
`feature_fn` (with `feature_fn_independent=True`), `attribute_classifier` and `attackers`, for example `MetricHeadAttacker(TorchvisionResNetEmbedder())`
or the CelebA example's `FaceNetAttacker`, built on models the generator never used.

## Checkpoints

A checkpoint is a directory: `manifest.json` (mode, all configs, seeds, preprocessing, component specs, split sizes, fit report) plus tensor-only files
loaded with `weights_only=True`. Frozen pretrained components are not stored. `load()` requires them and refuses a mismatching `spec()`. The previous
fairness-only format (format 1) still loads: a checkpoint written by release 0.1.0 still loads and regenerates identical images.

**A checkpoint is confidential:** it contains information derived from the training images (conditioning bank, identity prototypes, per-image codes).

Train once, then generate many times: `save` / `load`, or `checkpoint_dir=` to save automatically after `fit`.

### Resumable training (0.2.3, `latent_diffusion` backend)

`LatentConfig(resume_dir="/path/on/drive", resume_every=1000)` makes an interrupted `fit` continue where it stopped:

* `prepared.pt`: the extracted features, the trained conditioning encoders and the VAE latents, saved once;
* `diffusion_resume.pt`: model, EMA, optimiser, warm-up, AMP scaler, RNG states and step, overwritten every `resume_every` steps and at the end.

Calling `fit` again with the same data and settings reloads both, and continues the diffusion training from the last saved step. The files are written
atomically (temporary file, then rename), so a disconnect during a save leaves the previous save intact. A fingerprint of the configs, the extractor
spec and the training ids / labels is stored, and files from different data or settings are refused with an error instead of being reused.
`device`, logging, paths and generation-only settings are not part of the fingerprint.

On CPU, an interrupted-and-resumed run gives bitwise the same weights as an uninterrupted run. On a GPU,
non-deterministic kernels make that unlikely to hold exactly, but training continues from the same state. The resume files are as confidential as a
checkpoint, are typically several hundred MB at 256 px, and can be deleted once the final checkpoint exists. Only the `latent_diffusion` backend has
anything long to resume; `pretrained_decoder` and privacy fitting are not resumable.

The prepared stage is saved twice: once the features and encoders are trained, and again with the VAE latents. A crash while encoding the latents
therefore keeps the encoders.

**GPU memory (0.2.4).** The image autoencoder runs at full resolution, where its activations dominate memory. Its encode and decode calls are therefore
chunked by resolution (64 images at 128 px, 16 at 256 px, 4 at 512 px), and a chunk that runs out of CUDA memory is retried at half the size. The
outputs are per-image, so the chunk size does not change them beyond float rounding in GPU kernels. The diffusion training batch (`gen_batch`) is
**not** adapted automatically, because that would change the training. Lower it yourself if training runs out of memory.

## Examples (`examples/`, all runnable with `--tiny` on a CPU)

```bash
python examples/custom_dataset.py --out work/custom        # synthetic "people" folder + metadata; DatasetConfig / class folders / torch Dataset
D="--metadata work/custom/metadata.csv --image-root work/custom/images --path-column file --target-column has_disk \
   --sensitive-columns tint --attribute-columns stripe --identity-column subject --positive has_disk=yes tint=red --tiny"
python examples/train.py --mode privacy_fairness --on-label-mismatch warn $D --out work/run   # or none (+ --backend) / privacy / fairness
python examples/generate.py --run work/run --n 200 --tiny [--no-filter]
python examples/evaluate.py --run work/run --tiny --all --independent-attacker
```

`--tiny` uses the random / linear stand-ins of `fair_synthetic_images.toy`. The images are noise-like, every number is meaningless, and it only proves the
plumbing. (The toy fairness generator is too undertrained to pass the quality gates, hence `--no-filter`.) Without `--tiny`, pretrained models are
downloaded and a GPU is realistically required.

## Limitations

* **Not differential privacy.** The privacy mechanism is empirical; its strength is what the attacks measure, and an attacker that cannot recognise real
  photos makes low leakage meaningless (the report warns).
* **Binary only.** Target and sensitive attributes are binary, the fairness method uses exactly one sensitive attribute (four cells, `g = 2t + s`),
  and privacy attributes are binary. Multiclass / multi-attribute fairness is not implemented, and the interfaces only leave room for it.
* **Frozen decoder = domain ceiling.** The privacy stack can only draw what Kandinsky 2.2 can draw from a CLIP embedding. Run `oracle_check` before
  trusting anything. Fine-tuning the decoder for a new domain is not implemented.
* **Untuned defaults.** All defaults are preset values; tune λ (fairness), noise levels and guard quantiles (privacy) on validation data. In the toy
  runs the fair encoder's utility collapsed under the default λ.
* **Labels are intended, not measured.** The anonymisation can change attributes (earlier CelebA experiments: Smiling 0.80 and Young 0.77 accuracy on private
  faces). Measure them with an independent classifier.
* **Memory.** Images, features and codes of the training set are held in RAM.
* **Determinism.** It is verified only on CPU.
* **Licences.** Pretrained models and datasets carry their own licences and biases (ISIC 2020: CC BY-NC).

## Layout

```
src/fair_synthetic_images/
  config.py data.py encoders.py models.py losses.py fairness.py diffusion.py generation.py latent.py privacy.py composition.py
  checkpoints.py pipeline.py toy.py utils.py   evaluation/{__init__,privacy,fairness,utility,quality}.py
examples/   custom_dataset.py train.py generate.py evaluate.py celeba_adapter.py isic_adapter.py _common.py
```