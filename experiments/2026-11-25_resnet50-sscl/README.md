# ResNet-50 baseline and SSCL adaptation

## Objective

Compare the raw image representations of a frozen, supervised ImageNet
ResNet-50 and a copy adapted to the training images with self-supervised
contrastive learning (SSCL). The implementation stops at frozen feature
extraction. Downstream probe training is not part of this experiment.

## Setup

The checkpoint, projection head, augmentations, and optimization settings
are specified in [models.md](../../docs/models.md). The original supervised
ResNet-50 has 25,557,032 parameters; removing its classifier leaves
23,508,032 parameters and 2,048-dimensional image features.

Use the released dataset partitions in [datasets.md](../../docs/datasets.md).
Each run adapts one encoder to one dataset:

| Dataset | Training | Validation | Test |
|---|---:|---:|---:|
| EuroSAT RGB | 21,600 | 2,700 | 2,700 |
| PathMNIST (64 × 64) | 89,996 | 10,004 | 7,180 |

Use seed 42 for the data split, augmentation randomness, model
initialization, and training shuffle. The existing image environment setup
provides TorchVision and MedMNIST through uv:

```bash
bash cli/utils/setup_image_environment.sh
```

Use existing downloaded datasets; the experiment does not download or
modify dataset files. TorchVision may download the ImageNet checkpoint into
its normal Torch cache on first use. If the compute node has no network
access, make the checkpoint available in that cache before starting the job.

## Stages

1. `models/resnet50.py`: load the supervised checkpoint, replace `fc` with
   identity, deep-copy, and freeze the baseline.
2. `data/contrastive.py`: build a training-only loader returning two
   independently augmented tensors per image, without class targets.
3. `training/sscl.py`: compute symmetric NT-Xent using all first views
   followed by all second views.
4. `fine_tune_sscl`: train both the adapted encoder and the projection head
   with AdamW. Skip singleton batches and record per-epoch loss.
5. `models/embeddings.py`: discard the projection head, freeze both
   encoders, and extract raw features using the same deterministic
   preprocessing for all partitions.

## Run

Run from the repository root. A small untracked development run reads at
most four images per partition and performs one epoch:

```bash
uv run --locked python experiments/2026-11-25_resnet50-sscl/run.py \
    --dataset eurosat --device cpu --epochs 1 --batch-size 2 \
    --limit-images 4
```

Change the dataset to `pathmnist` to check that loader. On Misha, submit the
same small run to a GPU:

```bash
bash cli/2026-11-25_resnet50-sscl/submit.sh \
    --dataset eurosat --epochs 1 --batch-size 2 --limit-images 4
```

For a complete run, omit `--limit-images` and the epoch/batch-size overrides.
The defaults are 20 epochs, batch size 32 original images, AdamW at 1e-4,
and temperature 0.2. Run a separate job for each dataset. Add `--real`
only after obtaining approval for an online W&B run.

Success is indicated by the final `SSCL complete:` line, a
`summary.json` file, and the expected feature dimensions. The Slurm script
also writes its `done.done` marker.

## Results format

Outputs go to a new `results/<dataset>/<run-id>/` directory. Existing run
directories are not overwritten. `--output-dir` can select a different
new directory for a development check.

| File | Contents |
|---|---|
| `config.json` | Arguments, checkpoint, parameter counts, seed, Git commit and dirty status |
| `losses.csv` | Mean NT-Xent, processed images, and batches for each epoch |
| `{train,val,test}_embeddings.pt` | Paired features and source indices for each partition |
| `summary.json` | Final loss and embedding counts and dimension |

Checkpoints are saved outside the run directory, in
`results/checkpoints/` (override with `--checkpoint-dir`). Each name holds
the backbone, dataset, seed, batch size, epochs, learning rate,
temperature and run ID. A `--limit-images` run also adds `limit<N>`:

```text
results/checkpoints/
  baseline_encoder_resnet50_eurosat_seed42_bs32_ep20_lr0.0001_temp0.2_<run-id>.pt
  sscl_encoder_resnet50_eurosat_seed42_bs32_ep20_lr0.0001_temp0.2_<run-id>.pt
```

The files are encoder state dictionaries, excluding the projection head.
An existing checkpoint is never overwritten; the run stops before training.
With `--real`, both files are also logged to W&B as one `model` artifact.

Each embedding file contains `baseline` and `sscl` CPU tensors of
shape `[image_count, 2048]` and a `source_indices` tensor. The rows are in
the corresponding dataset split's original order. There are no labels in
these files. Use the source indices to align features with the existing
`labeled_train` subsets and evaluation labels when training probes.
Online runs log the config, epoch loss, summary and the checkpoint
artifact to W&B; the embedding files stay in the local results directory.

## Validation and observations

The automated tests use generated images and small substitute encoders;
they check the checkpoint selection, deep-copy independence, augmentation,
loss, parameter updates, singleton handling, and frozen extraction. The
results notebook retrieves epoch loss from completed W&B runs.

Local validation on 2026-11-25 used Python 3.13, PyTorch 2.6.0, and
TorchVision 0.21.0 in a temporary uv environment. All 123 repository tests
passed, including 23 new SSCL tests. A weight-free ResNet-50 shape check
confirmed the parameter counts and output sizes: `[2, 2048]` from the
encoder and `[2, 128]` from the projection head. The new files pass Ruff
lint and formatting checks.

Actual dataset training and real-data validation have not yet been run.
No measured adaptation benefit is claimed.
