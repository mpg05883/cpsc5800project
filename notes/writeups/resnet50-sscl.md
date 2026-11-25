# ResNet-50 supervised baseline and contrastive adaptation

## Hypothesis

Self-supervised contrastive adaptation of an ImageNet-pretrained ResNet-50
can improve downstream classification on EuroSAT or PathMNIST when few
training labels are available.

## Comparison

- Baseline: frozen ImageNet-1K V2 ResNet-50 with its classifier removed.
- SSCL: an independent copy of the baseline, fine-tuned together with a
  2048 → 2048 → 128 projection head using NT-Xent.
- Training data: all training images from the documented dataset partitions,
  with no class labels given to the contrastive objective.
- Fixed settings: checkpoint, feature dimension, split seed, and deterministic
  extraction preprocessing. Start with the configuration in
  [models.md](../../docs/models.md).

## Outputs and success criteria

The contrastive loss must match log(2N - 1) when all projected views are
identical. A development run must update the adapted encoder and projection
head without changing the baseline. After training, extract aligned raw
2,048-dimensional features for both encoders, without the projection head or
BatchNorm updates.

The eventual comparison uses the same labeled training subsets and
validation/test splits for both encoders. Improvement in validation accuracy
at a fixed label budget would justify continuing with contrastive adaptation.
The current implementation stops at feature extraction; probe training and
accuracy comparisons are separate work.
