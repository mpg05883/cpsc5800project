# EuroSAT RGB and PathMNIST: initial data inspection

## Objective

Prepare both datasets and verify the data pipeline before training an
encoder or a classification head. This is descriptive exploratory data
analysis (EDA), not a comparison of adaptation methods.

## Data and sampling

- EuroSAT RGB: the documented stratified 80/10/10 partitions, seed 42.
- PathMNIST: its official 64-pixel RGB train, validation, and test sets.
- Label budgets: stratified 1% and 10% subsets of the training partition.
- Display four randomly selected training images per class. Estimate RGB
  pixel statistics from a uniform sample of up to 1,000 training images
  per dataset, with seed 42. Record the actual sample size and indices.
- Use validation and test labels only to report their class counts. Do
  not use their images to estimate preprocessing statistics.

## Outputs and success criteria

Save sample grids, class distribution and label-budget plots, RGB
histograms, and CSV summaries. Both datasets must match their documented
split sizes and label budgets. All displayed images must be RGB at
64 × 64 pixels. The notebook must display results from a completed job.

The initial run uses CPU resources with W&B disabled. Unexpected counts,
missing classes, or corrupt images block the data check and must be
investigated before any training experiment.
