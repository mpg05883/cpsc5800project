# Probes with full labels on frozen and SSCL embeddings

## Hypothesis

The SSCL gain over the frozen ImageNet ResNet-50 shrinks as the labeled
fraction grows. At 100% labels, a probe on frozen features may match or
beat a probe on SSCL features. The existing 1% and 10% results cannot
show this trend.

## Comparison

- Baseline: raw features from the frozen ImageNet ResNet-50.
- Treatment: raw features from the SSCL-adapted encoder (projection head
  discarded). Both come from the 2026-11-25 SSCL run.
- Probes: logistic regression and KNN, as in `linear-probe` and
  `knn-probe`.
- Scientific variables: encoder and labeled fraction (1%, 10%, 100%).
- Nuisance variables: `C` for logistic regression and `k` for KNN.
  Search them per encoder and fraction on validation.
- Variants that change only the probe, not the features:
  - Logistic regression with a `StandardScaler` fitted on the labeled
    training subset only.
  - KNN with cosine distance in place of Euclidean distance.
- Fixed settings: split seed 42, label seed 42, identical labeled indices
  for both encoders, validation for selection, test read once at the end.

## Outputs and success criteria

Report validation and test top-1 accuracy and macro-F1 for 2 datasets × 2
encoders × 2 probes × 3 fractions. Plot accuracy against label fraction
for each encoder.

- SSCL gain falls as the fraction rises: the hypothesis holds.
- SSCL leads at every fraction: SSCL adaptation is worth its cost even
  with full labels.
- Baseline leads at 100%: SSCL helps only when labels are scarce.

Compare the scaled and unscaled logistic regression to see whether the
earlier no-scaling choice affected the encoder comparison. Do not claim a
gain from a single seed.

## Follow-up

After the initial results, we might test other label fractions, such as 0.5%,
5%, or 25%. Choose them from where the SSCL gap changes most between 1%,
10% and 100%.
