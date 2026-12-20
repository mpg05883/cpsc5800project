# Cross-domain transfer of SSCL-adapted encoders

Draft for review before any real run.

## Hypothesis

SSCL adaptation on one specialized domain also helps a classifier on the
other domain, but by less than adaptation on the target domain itself. The
two domains differ: EuroSAT is satellite imagery and PathMNIST is
histopathology. If the transferred encoder beats the frozen ImageNet
encoder, SSCL learns features that do not depend on its training domain.
If it does not, the gain is domain-specific.

## Comparison

Three encoders per target dataset, all evaluated with the same probes:

- Baseline: frozen ImageNet ResNet-50. Existing multi-seed results.
- In-domain SSCL: encoder adapted on the target dataset. Existing
  multi-seed results.
- Transferred SSCL (new): encoder adapted on the other dataset, then
  frozen and applied to the target dataset.

Scientific variables: encoder (three levels), target dataset, probe
(`logreg-raw`, `knn-cosine`) and labeled fraction (1%, 10%, 100%).
Nuisance variables: `C` and `k`, selected on validation per cell as in
`2026-12-03_probe-full-labels`.

Fixed settings: seeds 42 to 46 (the SSCL training seed of the source
encoder, and the label seed), split seed 42, no new SSCL training. The
probe is retrained on the target labels, so the different class counts
(10 and 9) do not matter.

## Metrics

Test accuracy and macro-F1 per cell, as mean and sample standard deviation
over five seeds. Two paired gains per seed: transferred minus baseline, and
in-domain minus transferred. Use the paired test and Holm correction of
`2026-12-15_multi-seed-rerun/analyze_significance.py`, over the 12 cells of
each contrast.

## What would change our plans

- Transfer gain close to the in-domain gain: SSCL learns general features.
  Report it as evidence for broad transfer.
- Transfer gain near zero or negative: the gain is domain-specific. Write
  the Discussion around domain-matched adaptation.
- Transfer gain only at 1% labels: transfer helps only when labels are
  scarce. Run extra label fractions.
