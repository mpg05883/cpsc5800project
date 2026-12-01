# K-nearest-neighbor probes on frozen ResNet-50 embeddings

## Objective

Compare downstream K-nearest-neighbor (KNN) classification using frozen
ImageNet-supervised and SSCL-adapted ResNet-50 features. Evaluate each
encoder separately on EuroSAT RGB and PathMNIST at the 1% and 10% labeled
training budgets used by the linear probe.

## Setup

Use the paired embeddings from a completed
[ResNet-50 SSCL run](../2026-11-25_resnet50-sscl/README.md). That experiment
discards the projection head and freezes the encoders before extracting
raw 2,048-dimensional features. This experiment reads those features and
does not load or update encoder weights. KNN fitting stores labeled
reference embeddings; there are no parameters to optimize.

Follow the exact split and sampling protocol in
[datasets.md](../../docs/datasets.md):

| Dataset | Training | Validation | Test | 1% labeled | 10% labeled |
|---|---:|---:|---:|---:|---:|
| EuroSAT RGB | 21,600 | 2,700 | 2,700 | 216 | 2,160 |
| PathMNIST | 89,996 | 10,004 | 7,180 | 900 | 9,000 |

The full training partition is used without labels for SSCL. Only the
stratified 1% or 10% labeled subset becomes the KNN reference set.
The source run supplies the dataset and split seed. Use the same source
run and `--label-seed` as the
[linear probe](../2026-12-01_linear-probe/README.md) for a matched
comparison. By default, the label seed equals the source split seed
(normally 42). The two encoders always use identical reference indices.
Partial SSCL runs produced by `--limit-images` are not supported.

## Classifier and model selection

Use scikit-learn's `KNeighborsClassifier`, with brute-force neighbor search
and uniform voting. The default distance is Euclidean on the raw features
converted to CPU float32. There is no feature scaling or fitted
preprocessor. The optional `--metric cosine` uses cosine distance instead;
the metric stays fixed during a run.

For each encoder and label fraction, evaluate the candidates
`k = 1, 3, 5, 7, 11, 15, 31` using full-validation accuracy. Each candidate
uses the same labeled reference set. Select the largest validation score;
on a tie, select the smaller `k`. All candidate counts must fit within the
smallest labeled subset. Inspect grid boundaries before expanding the
search. The default grid has 28 candidates per dataset.

Report top-1 accuracy, macro-F1, macro precision, and macro recall on the
full validation split. See the [shared metric definitions](../../docs/models.md#downstream-classification-metrics).
The additional metrics do not change the top-1 accuracy selection rule.

Do not use validation or test images as references. The default run does
not read the test embedding file. After finalizing the search settings,
use `--evaluate-test` to evaluate the four selected classifiers on the
full test split. This does not refit the classifiers or change `k`.

## Run

Run from the repository root with the existing locked environment. The
synthetic development checks require neither downloaded datasets nor
pretrained weights:

```bash
uv run --locked pytest tests/cpsc5800project/training/test_probe_metrics.py \
    tests/cpsc5800project/training/test_knn.py \
    tests/cpsc5800project/training/test_knn_integration.py
```

For a completed SSCL run, set `EMBEDDING_DIR` to its results directory:

```bash
EMBEDDING_DIR=experiments/2026-11-25_resnet50-sscl/results/eurosat/RUN_ID
uv run --locked python experiments/2026-12-01_knn-probe/run.py \
    --embedding-dir "$EMBEDDING_DIR"
```

Repeat with the PathMNIST run directory. Use `--data-root PATH` for a
nondefault dataset location. Use `--k-values 1 3 5` to change the search
grid. KNN requires CPU compute rather than GPU training.

Submit the corresponding CPU job on a cluster with:

```bash
bash cli/2026-12-01_knn-probe/submit.sh --embedding-dir "$EMBEDDING_DIR"
```

Add `--evaluate-test` only for final evaluation. Add `--real` only after
approval for an online W&B run. The default run disables tracking.

Success is indicated by `KNN probes complete:`, `summary.json`, and four
saved reference sets. The Slurm job also writes a `done.done` marker.

## Results format

Outputs go to a new `results/<dataset>/<run-id>/` directory within this
experiment. `--output-dir` can select a different new directory. The
runner does not overwrite existing results or source feature files.

| File | Contents |
|---|---|
| `config.json` | KNN settings, source run config, split and label seeds, Git revision, scikit-learn version |
| `labeled_indices.json` | Selected training source indices at each label fraction |
| `validation_trials.csv` | Correct count, top-1 accuracy, macro-F1, macro precision, macro recall, distance metric, and k for each candidate |
| `probes/{baseline,sscl}_{1,10}pct.pt` | Selected reference features, gold targets, indices, k, metric, and voting method |
| `summary.json` | Four selected classifiers, training counts, validation scores, and optional test scores |

The checkpoint contains only the labeled reference set and classifier
settings, not encoder parameters or a pickled scikit-learn estimator.
Reconstruct the selected classifier with `fit_knn`:

```python
import torch

from cpsc5800project.training.knn import fit_knn

saved = torch.load("probes/baseline_1pct.pt", weights_only=True)
classifier = fit_knn(
    saved["reference_features"],
    saved["reference_targets"],
    k=saved["k"],
    metric=saved["metric"],
)
```

Online runs log validation trials and selected probe scores to W&B.
`view_results.ipynb` retrieves those runs to plot validation accuracy
against k and compare the selected classifiers.

The four evaluation metrics are stored in `val_accuracy`, `val_macro_f1`,
`val_macro_precision`, and `val_macro_recall`. The selected classifier's
corresponding `test_` fields are present only with `--evaluate-test`.
Earlier runs do not have the newly added macro metrics.

## Validation and observations

Generated-feature tests check neighbor votes, k selection, both dataset
protocols, exact label budgets, checkpoint reconstruction, and the
final-evaluation opt-in.

Local validation on 2026-12-01 used Python 3.12.7, PyTorch 2.12.1, and
scikit-learn 1.4.2 because uv was unavailable. All 19 new KNN tests passed,
and all 48 KNN, linear-probe, and embedding-alignment tests passed. A CLI
smoke check reused the generated EuroSAT-format inputs from the linear
probe, searched k values of 1 and 3, produced four selected reference
sets, and confirmed that their labeled indices matched the linear probe.
The broader available regression suite passed 138 tests. Eight tests
skipped because MedMNIST was unavailable. The existing GQA and W&B tests
were excluded because `orjson` was missing and the local W&B/Pydantic
installation was incompatible. No dependencies were changed.

The classification metrics update on 2026-12-01 passed all 12 new metric
tests and all 60 probe and embedding-alignment tests in the same local
environment. The broader available regression suite passed 150 tests,
with eight MedMNIST skips and the existing GQA and W&B exclusions.

Real-data classifier training and evaluation have not yet been run. No
measured real-data KNN performance is claimed.
