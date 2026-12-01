# Models

## ResNet-50 image encoders

Both encoders use TorchVision's supervised ImageNet-1K checkpoint,
[`ResNet50_Weights.IMAGENET1K_V2`](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html).
The checkpoint's original classifier has 25,557,032 parameters. Replacing
`fc` with `nn.Identity()` removes 2,049,000 parameters and leaves a
23,508,032-parameter encoder with a 2,048-dimensional pooled feature vector.

`initialize_encoders` in `src/cpsc5800project/models/resnet50.py` loads the
checkpoint once and deep-copies the feature encoder. The baseline stays
frozen in evaluation mode. The SSCL encoder starts with the same parameters
and BatchNorm buffers but has independent storage and trainable parameters.

## Self-supervised contrastive learning (SSCL)

The projection head defined by `build_projection_head` is
`Linear(2048, 2048) → ReLU → Linear(2048, 128)` with 4,458,624 parameters.
The SSCL encoder and projection head jointly have 27,966,656 trainable
parameters. Both are optimized by NT-Xent on training images only.

### Initial training configuration

| Setting | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 0.0001, constant |
| Weight decay | 0.01 (AdamW default) |
| Temperature | 0.2 |
| Original images per batch | 32 (64 augmented views) |
| Epochs | 20 |
| Seed | 42 |

`build_adaptation_loader` in `src/cpsc5800project/data/contrastive.py`
uses `DatasetSplits.adaptation()` and the training partition in
[datasets.md](datasets.md). It loads each original image once and creates
two independent 224 × 224 views. The augmentation settings are:

1. `RandomResizedCrop(224)`, default scale (0.08, 1.0) and aspect ratio
   (3/4, 4/3).
2. Color jitter: brightness, contrast, and saturation 0.4; hue 0.1;
   application probability 0.8.
3. Gaussian blur: kernel size 23, sigma uniformly sampled from (0.1, 2.0);
   application probability 0.5.
4. Convert to a tensor and use the mean and standard deviation from the
   ImageNet V2 checkpoint transforms.

`fine_tune_sscl` in `src/cpsc5800project/training/sscl.py` concatenates
all first views followed by all second views. For N original images,
`nt_xent_loss` L2-normalizes the 2N projected vectors, scales the pairwise
similarities by the temperature, masks the diagonal, and computes
cross-entropy with positive targets `(i + N) % (2 * N)`. Both directions
of each positive pair contribute to the loss. Batches with only one
original image are skipped.

## Frozen feature extraction

After adaptation, discard the projection head and retain the two encoders.
For all training, validation, and test images, use
`ResNet50_Weights.IMAGENET1K_V2.transforms()`: bilinear resize to 232 pixels
on the shorter edge, center crop to 224 pixels, rescale to [0, 1], and
ImageNet normalization (mean 0.485, 0.456, 0.406; standard deviation
0.229, 0.224, 0.225).

`extract_frozen_embeddings` in `src/cpsc5800project/models/embeddings.py`
sets both encoders to evaluation mode, freezes their parameters, and runs
inference with fixed BatchNorm buffers. It returns the unprojected,
unnormalized 2,048-dimensional features, aligned by image order. The returned
CPU tensors can be used as inputs to a trainable downstream probe.

The experiment entry point and output format are documented in
[the ResNet-50 SSCL experiment](../experiments/2026-11-25_resnet50-sscl/README.md).

## Downstream linear probe

`select_linear_probe` in `src/cpsc5800project/training/linear_probe.py`
fits multinomial logistic regression on the raw 2,048-dimensional encoder
features. The model is a single affine mapping from features to class
logits (10 classes for EuroSAT and 9 for PathMNIST). Both encoders remain
frozen; the projection head is not used. No feature scaling is fitted.

Use scikit-learn's `LogisticRegression` with the L-BFGS solver, an
unpenalized intercept, and the default L2 weight penalty. Scikit-learn is
pinned in `uv.lock` through MedMNIST. For feature vector \(z_i\), class
target \(y_i\), probe weight matrix \(W\), and bias \(b\), the objective is
the multiclass negative log-likelihood plus an L2 penalty on \(W\):

\[
-\sum_i \log \operatorname{softmax}(Wz_i+b)_{y_i}
+\frac{1}{2C}\lVert W\rVert_F^2.
\]

| Setting | Value |
|---|---|
| Training labels | Stratified 1% or 10% of the training split |
| C (inverse regularization strength) | 0.001, 0.01, 0.1, 1, 10, 100, 1000 |
| Iteration limit | 1,000 |
| Selection metric | Full-validation accuracy |
| Selection tie break | Smaller C (stronger regularization) |

Fit each C separately for each encoder and label fraction. Candidates
that produce a scikit-learn `ConvergenceWarning` are recorded but excluded
from selection. The winning classifier remains fitted only on the
labeled training subset. The default run computes no test metrics; the
`--evaluate-test` option scores the selected classifiers after all model
selection is complete. See the
[linear-probe experiment](../experiments/2026-12-01_linear-probe/README.md).

## Downstream K-nearest-neighbor probe

`select_knn_probe` in `src/cpsc5800project/training/knn.py` fits
scikit-learn's `KNeighborsClassifier` on the raw 2,048-dimensional frozen
features. KNN stores the selected labeled training embeddings and class
targets as a reference set. There is no optimizer or additional trainable
head. A prediction uses the majority class among the k nearest references.
Scikit-learn resolves equal class vote counts in class-ID order.

| Setting | Value |
|---|---|
| Training references | Stratified 1% or 10% of the training split |
| Feature input | Raw pooled features, converted to CPU float32 |
| Neighbor search | Brute force |
| Distance metric | Euclidean (optional cosine distance, fixed per run) |
| Voting | Uniform (equal weight per neighbor) |
| k candidates | 1, 3, 5, 7, 11, 15, 31 |
| Selection metric | Full-validation accuracy |
| Selection tie break | Smaller k |

Select k independently for each encoder and label fraction. Use the same
training reference indices as the linear probe when the source run and
label seed match. The default run reports validation scores only. Use
`--evaluate-test` after finalizing the search to score the four selected
classifiers on the untouched test partition. The selected checkpoints
store only the labeled features, targets, source indices, and settings.
See the [KNN experiment](../experiments/2026-12-01_knn-probe/README.md).
