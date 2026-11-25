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
