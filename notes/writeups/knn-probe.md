# K-nearest-neighbor probes on frozen image embeddings

## Hypothesis

Self-supervised contrastive adaptation improves the local class structure
of ResNet-50 embeddings when only 1% or 10% of training labels are available.

## Comparison

- Baseline: raw features from the frozen ImageNet-supervised ResNet-50.
- SSCL: raw features from the adapted ResNet-50 after discarding the
  projection head and freezing the encoder.
- Scientific variables: encoder and labeled training fraction, compared
  separately for EuroSAT and PathMNIST.
- Nuisance variable: the number of nearest neighbors, `k`. Search
  `1, 3, 5, 7, 11, 15, 31` independently for each encoder and fraction.
- Fixed settings: the same dataset split, stratified label sampling seed,
  and raw features as the linear probe. Use Euclidean distance and uniform
  voting by default; the distance metric is fixed within a run.

Use the label budgets in [datasets.md](../../docs/datasets.md). The KNN
reference set contains only the selected labeled training embeddings.
Use the same source run and label seed as the linear probe so the two
classification methods have identical labeled images and targets.
Fitting KNN stores the references; it does not optimize encoder weights
or train an additional neural network.

## Outputs and success criteria

Select `k` by full-validation accuracy, breaking ties using the smaller
`k`. Evaluate the selected classifiers on the full test partition only
after an explicit final-evaluation request. Record the reference indices,
distance metric, candidate top-1 accuracy, macro-F1, macro precision,
macro recall, selected `k`, and selected reference features and labels.
The default search has 28 candidates per dataset
(two encoders, two label budgets, seven values of `k`).

Consistent validation gains for SSCL would indicate that adapted features
better group images from the same class. Compare at matched label budgets
and seeds. Inspect search boundaries before expanding the grid. Do not
claim an improvement from a single seed or generated data.

## Implementation scope

Reuse the saved paired embedding files, existing label subset code, and
scikit-learn already pinned through MedMNIST. No new dependencies, image
preprocessing, GPU training, or dataset changes are required. Validate
with generated features before running the full dataset jobs.
