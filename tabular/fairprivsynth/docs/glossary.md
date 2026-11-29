# Glossary

**Type: reference.** Plain-language definitions of the terms used in this documentation, with the technical meaning
where it matters. Links point to the page that explains each term in depth.

### Adaptive latent noise

FairPrivSynth's privacy mechanism. After training, random (Gaussian) noise is added once to the stored latent code of
every training record, with more noise for records in sparse regions, which are easier to single out. Technically
each code `z_i` gets noise with standard deviation `σ · min(d_i, P95(d))`, where `d_i` is its mean distance to its `k`
nearest neighbouring codes. A heuristic, not differential privacy. [privacy.md](privacy.md)

### Algorithmic fairness

The study of whether automated decisions, or the data they learn from, treat groups of people differently in ways
that are unjustified. Different fairness definitions (demographic parity, equal opportunity, ...) formalise different
ideas and generally cannot all hold at once. [fairness.md](fairness.md)

### Attribute inference

A privacy attack in which an attacker uses the synthetic data to guess a sensitive property (here the sensitive
attribute) of real people. FairPrivSynth reports how much better the guess is for people in the training data than for
people who were not (the *member gap*): a clearly positive gap suggests leakage about individuals.
[privacy.md](privacy.md#how-privacy-is-measured)

### Bootstrap confidence interval

A range that plausibly contains the true value of a metric, given that it was measured on a limited sample. The
bootstrap builds it by resampling the test rows with replacement many times, recomputing the metric each time and
taking the middle 95% of the results. It reflects test-sample noise only, not retraining.
[evaluation.md](evaluation.md#uncertainty-confidence-intervals-and-bootstrap)

### Cross-validation

Splitting the data into *k* parts ("folds"), training on *k − 1* of them and testing on the remaining one, *k* times
in turn. The average and spread of the *k* results are more reliable than one split, especially on small data.
[cross_validation.md](cross_validation.md)

### Data fidelity

How closely synthetic data resemble the real data: the distribution of each column and the relationships between
columns. Measured with KS, TVD, correlation difference and related metrics. [evaluation.md](evaluation.md#fidelity-metrics-explained)

### Data utility

How useful synthetic data are for a task, here measured as how well a prediction model trained on synthetic data
performs on real data (TSTR), compared with one trained on real data (TRTR). [evaluation.md](evaluation.md#utility-metrics-explained)

### Demographic parity

A fairness criterion: every group receives the positive outcome (for example "approved") at the same rate. The
demographic-parity gap is the difference between the highest and lowest group rate; 0 means parity. It ignores whether
the outcomes are correct.

### Differential privacy

A formal mathematical definition of privacy: an algorithm is differentially private if its output changes very little,
by a bounded amount ε, whether or not any single person's record is included. It gives a provable guarantee.
**FairPrivSynth's adaptive latent noise is not differentially private** and gives no such guarantee.

### Equal opportunity

A fairness criterion: among people whose real outcome is positive, every group is predicted positive at the same rate
(equal true-positive rates). The gap is the difference between the highest and lowest group rate.

### Equalized odds

A stricter fairness criterion: equal true-positive rates **and** equal false-positive rates across groups. The gap
reported is the larger of the two differences.

### Gaussian copula

A statistical model that describes each column by its own distribution and the dependence between columns by a
correlation matrix of their "normal scores" (each value converted, via its rank, to the corresponding value of a
bell-shaped distribution). A *factor* copula explains that dependence through a few hidden factors. One of
FairPrivSynth's two generators. [backends.md](backends.md)

### Held-out data

Real rows set aside before training and never used to fit or select the model (also *test data*). Every evaluation
compares synthetic data with held-out rows; in privacy attacks they are the *non-members*.

### HSIC

Hilbert–Schmidt independence criterion: a measure of statistical dependence between two variables that is zero when
they are independent (for the kernels used). FairPrivSynth penalises the HSIC between the latent code and the sensitive
group, pushing the code towards independence from the group. [fairness.md](fairness.md#technical-details)

### Latent space

The space of the short internal codes ("latent codes") in which a generator represents records. Each record is
summarised by a few numbers (`model.latent_dim` for the VAE, the factors for the copula); new records are produced by
choosing codes and decoding them. "Latent" means hidden: the codes are not columns of the data.

### Membership inference

A privacy attack that tries to tell whether a given person's record was used to train the generator. FairPrivSynth's
attack scores each real record by its distance to the closest synthetic row. Its AUC is 0.5 when the attack is no
better than guessing; the *advantage* `max(0, 2·AUC − 1)` rescales this to 0 (guessing) to 1.
[privacy.md](privacy.md#how-privacy-is-measured)

### MMD

Maximum mean discrepancy: a measure of how different two distributions are, computed from samples with a kernel
(here Gaussian). FairPrivSynth's *conditional* MMD compares the latent codes of different groups among records with the
same outcome and penalises the difference. [fairness.md](fairness.md#technical-details)

### Overfitting

When a model learns the particular training records, including their noise, instead of general patterns. It then
does well on training data and worse on new data. For a generator, overfitting can mean memorising, which is a privacy
risk. Early stopping on validation rows limits it.

### Proxy variable

A column that reveals the sensitive group indirectly, for example working hours when women in the data more often work
part time. A model can treat groups differently through proxies even when the sensitive column is removed.

### Real data

The original table, describing real people or events, from which the synthetic data are generated.

### Sensitive attribute

The column that defines the groups to be protected from unfair treatment, such as sex, ethnicity or age group (also
*protected attribute*). FairPrivSynth supports one sensitive attribute with two or more groups.

### Synthetic data

Artificial records generated by a model trained on real data. They have the same columns and kinds of values as the
real data and aim to reproduce its patterns without being copies of real records. They are not automatically
anonymous.

### Training data

The real rows a generator learns from. In privacy attacks they are the *members*.

### TRTR

*Train on real, test on real*: a prediction model trained on the real training rows and tested on the held-out real
rows. The reference for TSTR.

### TSTR

*Train on synthetic, test on real*: a prediction model trained on the synthetic data and tested on the held-out real
rows. It measures whether synthetic data are useful for prediction about real people.

### Variational autoencoder

A neural network with an encoder that compresses each record into a latent code and a decoder that rebuilds the
record from it, trained so that the codes fill a smooth, regular space from which new codes can be drawn. FairPrivSynth's
default generator, the FairVAE, adds a target-prediction head and, optionally, fairness penalties.
[backends.md](backends.md)

## Other terms

| Term | Meaning |
|---|---|
| Anchor | the real training record whose stored code a synthetic row is generated from |
| Backend | the generator family: `vae` or `copula` |
| Categorical / numerical / ordinal | kinds of columns: labels without order / numbers / labels with an order ([data.md](data.md)) |
| Checkpoint, early stopping | a saved state of the model during training; training stops when the validation loss stops improving and keeps the best checkpoint |
| Epoch | one pass of training over all training rows |
| Gradient reversal | a layer that passes data through unchanged but flips the sign of the learning signal, so the encoder learns to defeat the fairness adversary |
| Imputation (MICE) | filling in missing values by predicting them from other columns; MICE = multivariate imputation by chained equations |
| Latent bank | the stored latent codes of the training records (noised with privacy on), used for sampling |
| Label repair | an optional post-generation adjustment of yes/no labels towards equal outcome rates across groups |
| Mode | `none`, `fairness`, `privacy` or `both`: which mechanisms are switched on |
| Preset / variant | a named set of options: `vae` or `copula` ([user_guide.md](user_guide.md#named-variants)) |
| Seed | a number that fixes the randomness so that runs can be repeated exactly |
| Size tier | the network size and training length chosen from the number of training rows |
| Target / label | the column a prediction model would learn to predict |
| Threshold (acceptance) | a pass/fail rule you set on a metric, evaluated as PASS, FAIL or NOT_EVALUATED |
| Validation rows | part of the training rows used only to decide when to stop training |
