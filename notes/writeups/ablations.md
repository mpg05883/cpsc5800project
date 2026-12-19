# Ablations of SSCL adaptation

## Hypothesis

The SSCL gain over the frozen baseline depends on the augmentation strength,
the training duration, the loss temperature and the pre-trained checkpoint.
Removing color jitter or blur should reduce the gain, because those steps
force the encoder to ignore color and texture shortcuts. Fewer epochs should
give a smaller gain.

## Variables

| Axis | Values | Main configuration |
|---|---|---|
| Augmentation | crop only, no blur, no jitter | crop, jitter, blur |
| Duration | 5 and 10 epochs | 20 epochs |
| Loss temperature | 0.1 and 0.5 | 0.2 |
| Encoder checkpoint | `IMAGENET1K_V1` | `IMAGENET1K_V2` |

One variable changes at a time. Dataset: EuroSAT. Seed: 42.

## Baselines

- Main configuration: the existing seed 42 SSCL and probe runs.
- Frozen encoder of each variant, which only differs for `enc-v1`.

## Metrics

Test accuracy of the `logreg-raw` and `knn-cosine` probes at 1%, 10% and
100% labels. The statistic is the SSCL gain over the variant's own frozen
baseline, in accuracy points. Probe hyperparameters are chosen on the
validation split only.

## What result would change our plans

- A variant that matches or beats the main configuration at all label
  fractions: report it in Section 6.6 and reconsider the main configuration.
- No variant moving the gain beyond the seed spread of the multi-seed rerun:
  report that the gain is robust to these settings.
- A collapsed gain with `crop-only`: the strong augmentations carry the
  result, which belongs in the Discussion.

## Not covered

PathMNIST (one SSCL run alone needs about 6 h of compute), other
backbones, other loss families and multiple seeds. See the experiment
README for the compute reasoning.
