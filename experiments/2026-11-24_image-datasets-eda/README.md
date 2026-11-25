# EuroSAT RGB and PathMNIST EDA

Initial data inspection for the domain adaptation project. Plan:
[`notes/writeups/image-datasets-eda.md`](../../notes/writeups/image-datasets-eda.md).
The run uses the split protocol in [`docs/datasets.md`](../../docs/datasets.md).
No model is trained.

## Setup

If you already copied the project to Misha, upload the new EDA workflow
from your Mac first. Enter your NetID and authenticate with Duo in your
terminal. This command preserves existing remote files.

```bash
bash cli/2026-11-24_image-datasets-eda/upload.sh YOUR_NETID
```

From your Mac, connect to the Misha transfer node and download the two
archives. The fetch script resumes incomplete transfers and verifies the
published checksums. It leaves the verified archives in `data/`.

```bash
ssh YOUR_NETID@transfer-misha.ycrc.yale.edu
cd ~/cpsc5800project
bash cli/utils/download_image_datasets.sh fetch
exit
```

After both downloads finish, connect to the Misha login node and submit
the CPU job from the project root:

```bash
ssh misha
cd ~/cpsc5800project
bash cli/2026-11-24_image-datasets-eda/submit.sh --prepare-data
```

`submit.sh` creates the log directory and invokes `sbatch`. The job
requests the `day` partition, two CPUs, 16 GiB of RAM, and 90 minutes.
It installs the Python 3.12 environment with `uv`, verifies and extracts
the archives, and writes the EDA figures and summaries. Use
`--setup-only` to install the environment before the datasets are ready.
After preparation, omit `--prepare-data` for later read-only EDA runs.

```bash
squeue -u "$USER"
tail -f experiments/2026-11-24_image-datasets-eda/logs/image-eda-JOBID.out
```

Replace `JOBID` with the number from `sbatch`. Check the matching `.err`
file if the job fails. A completed job prints `EDA complete` and creates
its `done.done` marker under `logs/image-eda/JOBID/`.

W&B is disabled by default. Use `--real` for a later tracked run only
after confirming it with the user and configuring the tracker. The
tracked run logs the generated EDA artifact to the experiment group.

## Analysis

- Seed: 42 for EuroSAT partitions, scarce-label subsets, image examples,
  and RGB sampling.
- Exact split and class counts for both released datasets.
- Four randomly selected training examples per class.
- A uniform sample of up to 1,000 training images per dataset for RGB
  intensity distributions and descriptive channel means/stds. Values
  are scaled to the interval [0, 1]. These are sample summaries, not a
  prescribed normalization configuration.
- Validation/test labels contribute class counts only. Neither split
  contributes images to the grids or pixel statistics.

## Outputs

Each job writes a new directory `results/JOBID/` containing
`summary.json` and the `eurosat/` and `pathmnist/` subdirectories.

| File in each dataset directory | Description |
|---|---|
| `sample_images.png`, `sample_images.csv` | Labeled training-image grid and its source indices |
| `classes.png`, `class_counts.csv` | Class shares across splits and counts for both label budgets |
| `split_counts.csv` | Split sizes, adaptation count, and label budgets |
| `rgb_histogram.png`, `rgb_histogram.csv` | Per-channel pixel intensity distribution |
| `rgb_stats.csv`, `rgb_sample_indices.csv` | Channel means/stds, sample size, and training/source indices |

Open `view_results.ipynb` in remote VS Code. Choose the project
`.venv/bin/python` kernel and click **Run All**. The notebook uses the
latest completed local EDA output by default. Set `USE_WANDB = True` to
download an artifact from an authorized tracked run.

## Results

Awaiting the first successful real-data check with tracking disabled.

## Observations

Review sample appearance, class balance, and RGB statistics after the
job finishes. No model-selection or test-set optimization is performed.
