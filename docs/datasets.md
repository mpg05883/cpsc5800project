# GQA — Reference for Data Work and EDA

**Paper:** https://arxiv.org/abs/1902.09506 (CVPR 2019; arXiv v3 May 2019)
**Authors:** Drew A. Hudson, Christopher D. Manning (Stanford)
**Data:** https://cs.stanford.edu/people/dorarad/gqa/download.html (paper cites visualreasoning.net)

> Sections marked **(release docs)** come from the download page, not the paper. Verify against your local copy.

## What was released
| Component | Size / count | Notes |
|---|---|---|
| Images | 113,018 | Visual Genome images (from COCO + Flickr). Test uses 5k extra hidden scene graphs (Sec 3.1 fn 2) |
| All questions | 22,669,678 | Unbalanced, auto-generated (Sec 4.1) |
| Balanced questions | ~1.7M | Answer-smoothed + type-sampled subset; flag `isBalanced` (Sec 3.4, App 8) |
| Answer vocab | 1878 | Closed set; treat as classification |
| Question vocab | 3097 words | Covers 88.8% of VQA questions, 70.6% of VQA answers |
| Ontology | 1740 objects, 620 attributes, 330 relations, 60 categories | Sec 3.1 says 2690 classes total (App 12) |
| Patterns | 524 patterns, 117 question groups | 250 hand-made + 274 templatized from VQA1.0 |

## JSON schemas (release docs)
Versions: questions **1.2**, scene graphs and images **1.1**. Files live
under `data/gqa/` after `cli/utils/download_gqa.sh`. Every file is one JSON
object. Parse with `orjson`. Layout inside each zip is unverified.

**`{train,val}_sceneGraphs.json`** (test graphs are hidden)
```
{ imageId: str -> {
    width: int, height: int,            # pixels
    location: str,                      # optional, e.g. "living room"
    weather: str,                       # optional
    objects: { objectId: str -> {
        name: str,
        x: int, y: int, w: int, h: int, # pixels, (x, y) = top-left corner
        attributes: [str],
        relations: [ { name: str,       # predicate, e.g. "on", "left of"
                       object: str } ]  # target objectId
    } }
} }
```

**`{split}_{all,balanced}_questions.json`** (train, val, testdev)
```
{ questionId: str -> {
    imageId: str,                       # -> images/{imageId}.jpg
    question: str,
    answer: str,                        # short answer, 1878-word vocab
    fullAnswer: str,                    # sentence form
    isBalanced: bool,
    groups: { global: str, local: str },# balancing groups
    types: { structural: str, semantic: str, detailed: str },
    entailed: [str],                    # questionIds (consistency metric)
    equivalent: [str],                  # questionIds
    annotations: { question: {word_pos: objectId},
                   answer: {word_pos: objectId},
                   fullAnswer: {word_pos: objectId} },
    semantic: [ { operation: str,       # select, relate, filter, exist ...
                  argument: str,
                  dependencies: [int] } ],  # indexes of earlier steps
    semanticStr: str                    # string form of `semantic`
} }
```
- Train all-questions is sharded:
  `train_all_questions/train_all_questions_{0..9}.json`.
- `test`, `challenge`, `submission` files hold only `imageId`, `question`,
  `isBalanced`. No answers, types, or annotations.
- Docs example shows `group` (str), not `groups`. Check your file.

**Feature index files** (large; read with `h5py`, not `orjson`)
```
gqa_spatial_info.json:  { imageId: { idx: int } }  # page spells it "sptail"
gqa_objects_info.json:  { imageId: { idx: int, objectsNum: int,
                                     width: int, height: int } }
gqa_spatial.h5: features (N, 2048, 7, 7)           # ResNet-101
gqa_objects.h5: features (N, 100, 2048),
                bboxes   (N, 100, 4)               # Faster R-CNN, pixels
```

**Images:** `images/{imageId}.jpg`.


## Splits
- Paper: 70% train / 10% val / 10% test / 10% challenge, **split by image** — no image spans splits (Sec 3.4).
- Release also has `testdev` (with answers) and `submission` files. `testdev` is not described in the paper [not stated in paper].

## Question taxonomy (Sec 4.1, Table 2, Fig 6)
| Axis | Values (balanced-set share) |
|---|---|
| Structural (final program op) | query 53%, verify 22%, choose 12%, logical 10%, compare 3% |
| Semantic (main subject) | relation 52%, attribute 28%, object 11%, category 6%, global 3% |
| Reasoning steps | 1: 6%, 2: 42%, 3: 44%, 4+: 8% (Fig 13) |
| Open vs binary | query/choose = open; verify/logical/compare mostly binary (yes/no) |

Detailed types (Table 2): `queryGlobal, verifyGlobal, chooseGlobal, queryAttr, verifyAttr, verifyAttrs, chooseAttr, exist, existRel, logicOr, logicAnd, queryObject, chooseObject, queryRel, verifyRel, chooseRel, chooseObjRel, compare, common, twoSame, twoDiff, allSame, allDiff`.

**Gotcha:** released `types.detailed` strings do not match Table 2 names (e.g. `relO`, `categoryRelS` seen in public dumps), and `types.semantic` uses abbreviations (`attr`, `rel`). Build the mapping from the data, not the paper. [mapping not stated in paper]

## Construction facts that matter for EDA
- **Questions are synthetic.** Generated from scene graphs + templates. Not natural; linguistic variety comes from synonyms, optional phrases `[x]`, alternations `(x|y)` (Sec 3.2).
- **Compositional references:** objects referenced indirectly ("the bear on the left") when uniqueness isn't confirmed by a detector; leads to multi-hop questions.
- **Decoys:** negative and logical questions use plausible distractor objects/attributes; near-synonyms (pink vs orange) excluded via a manual list.
- **Excluded by design:** questions disclosing the answer ("What color is the red apple?"), relations with multiple valid answers ("what is on the table?").
- **Not covered:** why/intention, OCR, external knowledge (App 11).
- **Scene graph cleaning:** typos fixed, synonyms merged, rare concepts dropped, unnatural edges pruned; added positional relations, same-color/material/shape pairs, and location/weather when inferable (App 12).
- **Balancing (Sec 3.4, App 8):** per group, iterate answers by frequency; rejection-sample head so head/tail mass ratio ≤ b, with min/max bounds on consecutive answer-frequency ratios. Done globally then locally. Entropy of answer distribution +72%. Real-world priors are **kept, only smoothed** — top answers stay top. Value of b and ratio bounds [not stated in paper].
- After balancing: type-based downsampling + removal of near-duplicate questions.

## Evaluation protocol (Sec 4.4)
| Metric | Definition |
|---|---|
| Accuracy | Exact match on short answer; also reported per structural/semantic type, open vs binary |
| Consistency | For each correctly answered q, accuracy on its `entailed` questions; averaged |
| Validity | Answer is in the question's scope (a color for a color question) |
| Plausibility | Answer co-occurs with the question subject ≥1 time anywhere in dataset |
| Distribution | Chi-square between true and predicted answer distributions; lower is better |
| Grounding | Attention mass on the referenced region (attention models only) |

Human baseline: 4000 random questions, majority of 5 MTurk answers.

## Reference numbers (Table 1, test set)
| Model | Acc | Open | Binary | Consistency | Validity | Plausibility | Distribution |
|---|---|---|---|---|---|---|---|
| Global prior | 28.93 | 16.52 | 42.99 | 51.78 | 89.02 | 75.34 | 130.86 |
| Local prior | 31.31 | 16.99 | 47.53 | 54.34 | 84.44 | 84.42 | 21.56 |
| CNN (image only) | 17.82 | 1.74 | 36.05 | 62.40 | 35.78 | 34.84 | 19.99 |
| LSTM (question only) | 41.07 | 22.69 | 61.90 | 68.68 | 96.39 | 87.30 | 17.93 |
| CNN+LSTM | 46.55 | 31.80 | 63.26 | 74.57 | 96.02 | 84.25 | 7.46 |
| BottomUp | 49.74 | 34.83 | 66.64 | 78.71 | 96.18 | 84.57 | 5.98 |
| MAC | 54.06 | 38.91 | 71.23 | 81.59 | 96.16 | 84.48 | 5.34 |
| Humans | 89.3 | 87.4 | 91.2 | 98.4 | 98.9 | 97.2 | – |

Use the prior and blind baselines as bias checks: anything a question-only model gets right is answerable from text priors.

## Results that shape analysis (App 10)
- Accuracy **rises** with question word count but **falls** with program length (semantic steps). Separate the two in EDA.
- Training-set size 10K→10M still improving; no saturation.
- Input representation: scene graph ("perfect sight") > object features > spatial CNN. MAC on programs: 59.7% acc / 85.85% consistency vs 53.8% / 81.59% on text.
- Transfer: GQA→VQA 52.1% (60.5% fine-tuned); VQA→GQA 39.8% (46.5%).

## Pitfalls and caveats
- **Balanced vs all:** benchmark numbers use the balanced set. EDA on all 22M will show much stronger answer priors. Always filter `isBalanced` or report both.
- **Binary chance is ~50%;** blind LSTM gets 61.90% on binary. Split open vs binary in every stat.
- **Plausibility is imprecise for rare objects** (data scarcity; Sec 4.4 fn 6).
- **Scene graphs are not exhaustive;** absence/uniqueness confirmed by low-threshold detectors, so some labels can be wrong.
- **Spatial relations:** left/right are very frequent and excluded from the paper's frequency plots (Fig 7). Expect them to dominate raw relation counts.
- **Test-set scene graphs are hidden;** grounding/annotation analysis only possible on train/val (and testdev, per release).
- Docs example JSON has quirks (duplicate relation keys, unquoted `none`, `group` vs `groups`). Parse defensively.

## Key variables for EDA
| Variable | Source field | Why |
|---|---|---|
| Structural type | `types.structural` | Open vs binary difficulty split |
| Semantic type | `types.semantic` | Relation-heavy dataset (52%) |
| Program length | `len(semantic)` | Compositionality proxy; inversely tied to accuracy |
| Question length | word count of `question` | Mean 7.9 ± 3.1 vs VQA 6.2 ± 1.9 (Table 3) |
| Answer distribution per group | `groups.global` / `groups.local` + `answer` | Measures residual bias after balancing |
| Entailment set size | `len(entailed)` | Needed for consistency metric |
| Objects per image | scene graph `objects` | Scene density; 1–3 attributes per object typical |

# EuroSAT RGB and PathMNIST — Classification Data

These datasets support self-supervised domain adaptation and downstream
classification with scarce labels. Dataset loading code lives under
`src/cpsc5800project/data/`. Downloaded dataset files live under the
gitignored repository-root `data/` directory. Loading defaults to
`download=False`; downloads require an explicit `download=True` or CLI
`--download` request.

## Sources and versions

| Dataset | Source | Images | Classes | Input |
|---|---|---:|---:|---|
| EuroSAT RGB | [Helber et al.](https://github.com/phelber/EuroSAT) | 27,000 | 10 | Native 64 × 64 RGB JPEG |
| PathMNIST, MedMNIST+ | [MedMNIST](https://medmnist.com/) | 107,180 | 9 | Official 64 × 64 RGB release |

The colorectal histopathology dataset is **PathMNIST**, a subset of
MedMNIST. Use its official `pathmnist_64.npz` release directly; do not
resize the 28-pixel archive to 64 pixels. The official
[MedMNIST metadata](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py)
specifies the classes, counts, download URL, and checksums. PathMNIST data
uses CC BY 4.0. EuroSAT data uses MIT, with the source's Copernicus Sentinel
terms and attribution applying as documented by its authors.

The loaders use `torchvision.datasets.EuroSAT` and `medmnist.PathMNIST`.
Run the package setup commands in `README.md` before using the loaders.
Both packages are declared in `pyproject.toml` and pinned in `uv.lock`,
so `uv sync --locked` installs them without changing dependencies.
Their upstream loaders handle archive downloads and checksum verification.
Expected storage:

```text
data/
  eurosat/2750/<class>/<image>.jpg
  pathmnist/pathmnist_64.npz
```

EuroSAT class IDs follow the sorted folder names: `AnnualCrop`, `Forest`,
`HerbaceousVegetation`, `Highway`, `Industrial`, `Pasture`,
`PermanentCrop`, `Residential`, `River`, `SeaLake`.
PathMNIST retains the official class IDs: adipose, background, debris,
lymphocytes, mucus, smooth muscle, normal colon mucosa, cancer-associated
stroma, and colorectal adenocarcinoma epithelium.

## Split protocol

The user specifies an 80%/10%/10% stratified split for EuroSAT and the
predefined partitions for PathMNIST. The default seed is **42**. Record
the seed and code commit in each experiment; use the same split for every
label fraction and baseline.

The SSCL runner separates the two sources of randomness. `--split-seed`
selects the partitions and defaults to `--seed`, which controls training
randomness. Downstream runners read `split_seed` from the source
`config.json`, or `seed` for runs made before the flag existed. Multi-seed
reruns keep the split seed at 42.

| Dataset | Training | Validation | Test | Construction |
|---|---:|---:|---:|---|
| EuroSAT RGB | 21,600 | 2,700 | 2,700 | `stratified_split_indices`, seed 42 |
| PathMNIST | 89,996 | 10,004 | 7,180 | Official archive partitions |

`load_eurosat` uses `stratified_split_indices` in
`src/cpsc5800project/data/splits.py`. It starts from torchvision's stable
class/file ordering, groups indices by class, and shuffles each group with
a local `random.Random(seed)`. Each class contributes `floor(0.8 * N)`
training images and `floor(0.1 * N)` validation images. Test receives the
remainder. EuroSAT class sizes give exact proportions. The function
returns sorted original indices for each partition. Splits contain no
shared image indices. This is an image-level protocol; it does not claim
geographic separation between satellite tiles.

`load_pathmnist` reads `train`, `val`, and `test` from the official
64-pixel archive. It does not concatenate or resplit those partitions.
The archive stores `<split>_images` and `<split>_labels` arrays.

## Adaptation and labeled training

`DatasetSplits.adaptation()` returns all training images **without
labels**. It excludes validation and test images. Experiments supply a
transform, which can return two augmented views of an image.

`DatasetSplits.labeled_train(fraction)` selects labels from the training
partition only, using `stratified_subset_indices` and the split seed by
default. It allocates `round(training_count * fraction)` images with
proportional class quotas and largest remainders. Each present class gets
at least one image; a budget below the class count raises `ValueError`.
Class samples use a seeded shuffle. Returned indices follow the original
training order. Validation and test keep all images and labels.

| Dataset | Adaptation images | 1% labeled training | 10% labeled training |
|---|---:|---:|---:|
| EuroSAT RGB | 21,600 | 216 | 2,160 |
| PathMNIST | 89,996 | 900 | 9,000 |

Keep validation for model selection and reserve test for final evaluation.
Do not use validation or test images during contrastive adaptation.

### Downstream probe data alignment

The linear-probe and KNN experiments read the dataset and split seed from the
source SSCL run's `config.json` (normally seed 42). Each experiment calls
`DatasetSplits.labeled_train` once for each of the two label fractions,
using the split seed unless `--label-seed` is supplied. The two encoders
use exactly the same selected source indices and class targets per fraction.
Use the same source run and label seed for both classification methods
to obtain identical labeled subsets. KNN stores only this selected subset
as its reference set; it does not search the unlabeled training images.

`load_paired_embeddings` in
`src/cpsc5800project/data/probe_embeddings.py` verifies the source indices
against the complete dataset partition before joining the selected views
to both embedding matrices by source index. Partial SSCL runs, duplicate
indices, and indices belonging to another partition are rejected. No image
preprocessing or additional data splitting is performed at this stage.
Only the selected training labels are supplied to classifier fitting.
Model selection uses the full validation split; the test embeddings are
loaded for final evaluation only when `--evaluate-test` is supplied.

### Representation-analysis data alignment

The embedding-organization experiment reuses the same complete paired
embeddings. It fits K-means on the full training feature matrices,
without attaching individual class targets. The class metadata supplies
the number of clusters. Use `load_paired_embeddings` and its `select`
method to align held-out assignments with gold labels for ARI and NMI.
Test scoring requires `--evaluate-test` and occurs after fitting both
clustering models and the requested validation projections.

`sample_projection_rows` in
`src/cpsc5800project/analysis/representation.py` selects a uniform random
sample of up to 2,000 validation images without replacement. The analysis
seed defaults to the source split seed. UMAP and t-SNE use the same
selected source indices for both encoders. Labels supply plot colors
only. The 1% and 10% labeled training subsets do not limit this unsupervised
analysis.

### SSCL preprocessing

The ResNet-50 SSCL experiment uses `build_adaptation_loader` in
`src/cpsc5800project/data/contrastive.py` to apply two independent random
views to each image returned by `DatasetSplits.adaptation()`. The training
loader returns only the two views, with no class targets. For frozen feature
extraction, the experiment uses the checkpoint's deterministic preprocessing
for every partition. See [models.md](models.md) for the exact transforms.

## Preprocessing and local use

Untransformed samples contain a 64 × 64 RGB PIL image and an integer class
label. The loaders check image size and convert images to RGB before
applying an optional transform. They do not resize, normalize, or augment
images by default. No model or training loop is introduced by this setup.

```python
from cpsc5800project.data.eurosat import load_eurosat
from cpsc5800project.data.pathmnist import load_pathmnist

eurosat = load_eurosat()
pathmnist = load_pathmnist()
unlabeled = eurosat.adaptation()
labeled_1pct = eurosat.labeled_train(0.01)
labeled_10pct = eurosat.labeled_train(0.10)
image = unlabeled[0]
image, label = labeled_1pct[0]
```

Run this command locally to download both datasets deliberately and print
their split and label counts:

```bash
uv run python -m cpsc5800project.data --dataset all --download
```

Omit `--download` to inspect an existing local copy without writing data.
Use `--dataset eurosat` or `--dataset pathmnist` for one dataset, and
`--data-root /path/to/datasets` to use another parent directory.
The command uses CPU data loading and does not start training or tracking.

On Misha, use `bash cli/utils/download_image_datasets.sh fetch` on the
transfer node. Submit the CPU preparation and EDA job with
`bash cli/2026-11-24_image-datasets-eda/submit.sh --prepare-data` from
the login node after the archives are verified. The preparation step
extracts the EuroSAT archive on a compute node and preserves the
PathMNIST NPZ file. See the [EDA experiment guide](../experiments/2026-11-24_image-datasets-eda/README.md)
for the training-image grids, class distribution plots, and RGB summaries.
