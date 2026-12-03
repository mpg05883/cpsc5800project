# Linear probes on frozen ResNet-50 embeddings

## Objective

Measure whether self-supervised contrastive learning (SSCL) improves
downstream image classification on EuroSAT RGB and PathMNIST in the 1%
and 10% labeled training settings. Compare the frozen ImageNet-supervised
baseline with the frozen SSCL-adapted encoder, using identical labeled
training images for the two encoders at each label budget.

## Setup

Use a completed run of the
[ResNet-50 SSCL experiment](../2026-11-25_resnet50-sscl/README.md) for each
dataset. That experiment discards the MLP projection head, freezes both
encoders, and saves the raw 2,048-dimensional pooled features. This
experiment reads those feature files and the source `config.json`. It
does not load encoder weights, train either encoder, or download data.

Use the dataset split and label protocol in
[datasets.md](../../docs/datasets.md). The default split and labeled
sampling seed is 42; the probe inherits the source run's split seed. The
optional `--label-seed` changes only the labeled sampling seed, not the
dataset partition. Both encoders always share the same labeled indices.

| Dataset | Training | Validation | Test | 1% labeled | 10% labeled |
|---|---:|---:|---:|---:|---:|
| EuroSAT RGB | 21,600 | 2,700 | 2,700 | 216 | 2,160 |
| PathMNIST | 89,996 | 10,004 | 7,180 | 900 | 9,000 |

The full training partition supplies unlabeled images for SSCL. Only
`DatasetSplits.labeled_train` supplies training targets to the logistic
regression. Validation and test use their full partitions. Embedding
files must cover complete splits; the source run's `--limit-images`
development outputs do not meet this requirement.

The probe is a multinomial logistic regression classifier with an
intercept and L2 regularization. It operates directly on the raw features,
without additional feature scaling or normalization. Use scikit-learn's
`LogisticRegression` with L-BFGS; scikit-learn is already installed through
MedMNIST and pinned in `uv.lock`. See [models.md](../../docs/models.md)
for the exact classifier and regularization settings.

## Model selection

For each dataset, fit independent classifiers for both encoders at both
label budgets. Search `C` (inverse regularization strength) over
`0.001, 0.01, 0.1, 1, 10, 100, 1000`. All fits use only the selected
training labels. Select the converged candidate with the highest full
validation accuracy. Break ties using the smallest `C`. Record candidates
that fail to converge, but do not select them. Inspect convergence and
search boundaries before expanding the search.

Report top-1 accuracy, macro-F1, macro precision, and macro recall on the
full validation split. See the [shared metric definitions](../../docs/models.md#downstream-classification-metrics).
Model selection still uses top-1 accuracy only.

By default, no test embeddings are read and no test metrics are computed.
After the search is finalized, use `--evaluate-test` with the finalized
settings to evaluate the four selected probes on the full test split.
The classifier is not refitted on validation labels. No test metric is
used to choose `C` or the classifier.

## Run

Run from the repository root with the existing environment installed.
The synthetic development check does not require real images, pretrained
weights, GPU compute, or W&B access:

```bash
uv run --locked pytest tests/cpsc5800project/data/test_probe_embeddings.py \
    tests/cpsc5800project/training/test_probe_metrics.py \
    tests/cpsc5800project/training/test_linear_probe.py \
    tests/cpsc5800project/training/test_linear_probe_integration.py
```

For actual data, set `EMBEDDING_DIR` to a completed source run directory:

```bash
EMBEDDING_DIR=experiments/2026-11-25_resnet50-sscl/results/eurosat/RUN_ID
uv run --locked python experiments/2026-12-01_linear-probe/run.py \
    --embedding-dir "$EMBEDDING_DIR"
```

Repeat with a completed PathMNIST embedding directory. The dataset and
split seed come from the source `config.json`. Use `--data-root PATH`
if datasets are stored outside the repository's `data/` directory.
Use `--c-values` to specify a different grid and `--max-iter` to increase
the default L-BFGS iteration limit of 1,000 if candidates do not converge.
There are 28 fits per dataset with the default grid. No GPU is required.

On a cluster, submit a CPU job with:

```bash
bash cli/2026-12-01_linear-probe/submit.sh --embedding-dir "$EMBEDDING_DIR"
```

Add `--evaluate-test` only for final test evaluation. Add `--real` only
after approval for an online W&B run. All other runs disable tracking.

Success is indicated by `Linear probes complete:`, a `summary.json` file,
and four saved probes. The Slurm job also writes a `done.done` marker.

## Results format

The default output directory is `results/<dataset>/<run-id>/` within
this experiment. Use `--output-dir` to select a new directory. The runner
does not overwrite an existing output directory or source embedding file.

| File | Contents |
|---|---|
| `config.json` | Probe settings, split and label seeds, class order, source config, scikit-learn version, Git revision |
| `labeled_indices.json` | Selected source indices for the 1% and 10% subsets, shared by both encoders |
| `validation_trials.csv` | C, convergence, iterations, correct count, top-1 accuracy, macro-F1, macro precision, macro recall for each candidate |
| `probes/{baseline,sscl}_{1,10}pct.pt` | Selected weight, bias, class IDs and C for each probe |
| `summary.json` | The four selected probes, label counts, validation scores, and optional final test scores |

The selected multinomial probe's logits are `X @ weight.T + bias`; the
predicted class is the corresponding entry in `classes` at the maximum
logit. The checkpoint contains tensors and a scalar C, not a serialized
estimator. Online runs log validation trials and selected probe scores to
W&B. `view_results.ipynb` retrieves those runs to compare the probes and
plot the validation search curves.

The four evaluation metrics are stored in `val_accuracy`, `val_macro_f1`,
`val_macro_precision`, and `val_macro_recall`. The selected probe's
corresponding `test_` fields are present only with `--evaluate-test`.
Nonconverged trials retain blank score fields; earlier runs do not have
the newly added macro metrics.

## Validation and observations

The tests exercise regularization, validation-only selection, alignment by
source index, exact label budgets, and the final-evaluation opt-in using
generated features.

Local validation on 2026-12-01 used the available Python 3.12.7 environment,
PyTorch 2.12.1, TorchVision 0.27.1, and scikit-learn 1.4.2 because uv was
not installed. All 29 new tests passed. A CLI smoke check generated local
EuroSAT-format images and paired class-separable features, ran the probe
with C values of 0.1 and 1, and produced four selected probes without
reading test embeddings. The broader regression suite passed 119 tests
(including the new tests). Eight tests skipped because MedMNIST was
unavailable. The GQA and W&B tests could not run due to missing `orjson`
and an incompatible local W&B/Pydantic installation. No dependencies were
changed; the locked-environment test command is given above.

The classification metrics update on 2026-12-01 passed all 12 new metric
tests and all 60 probe and embedding-alignment tests in the same local
environment. The broader available regression suite passed 150 tests,
with eight MedMNIST skips and the existing GQA and W&B exclusions.

Real dataset probe training and evaluation have not yet been run. No
measured downstream accuracy gain is claimed.
