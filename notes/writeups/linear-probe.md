# Downstream linear probes on frozen image embeddings

## Hypothesis

Self-supervised contrastive adaptation improves the class information in
ResNet-50 embeddings when only 1% or 10% of the training labels are available.

## Comparison

- Baseline: raw features from the frozen ImageNet-supervised ResNet-50.
- SSCL: raw features from the adapted ResNet-50 after discarding the
  projection head and freezing the encoder.
- Scientific variables: encoder and labeled training fraction. Compare
  both encoders separately on each dataset and fraction.
- Nuisance variable: the inverse L2 regularization strength, `C`. Search
  the same seven values (0.001, 0.01, 0.1, 1, 10, 100, 1000) separately
  for each encoder and fraction.
- Fixed settings: the source run's dataset split and seed, raw
  2,048-dimensional features, stratified sampling, and a multinomial
  logistic regression classifier with an intercept and L2 regularization.

Use the splits and label budgets in [datasets.md](../../docs/datasets.md).
Only the labeled training subset supplies classification training targets.
The two encoders use exactly the same selected source indices. The source
SSCL run uses the full training partition without class targets.

## Outputs and success criteria

Select `C` by full-validation accuracy, breaking ties in favor of stronger
regularization (smaller `C`). Do not use test labels for model selection.
After the search is finalized, evaluate the selected probes on the full
test partition with an explicit final-evaluation request.

Record each validation trial, including convergence, the selected strength,
training indices, top-1 accuracy, macro-F1, macro precision, and macro
recall. The initial search comprises 28 CPU fits per dataset (two
encoders, two fractions, seven strengths).
No GPU is required after feature extraction. Check convergence and search
boundaries before extending the search; do not infer a reliable improvement
from a single seed. Consistent validation gains for SSCL at a fixed label
budget would justify retaining the adaptation stage.

## Implementation scope

Use the saved paired embeddings from the ResNet-50 SSCL experiment rather
than retraining either encoder. Use scikit-learn, which is already locked
as a dependency of MedMNIST. No package or data changes are required. Use
generated inputs for the development check before any full dataset run.
