# GQA — Reference for Experiments

**Paper:** https://arxiv.org/abs/1902.09506 (CVPR 2019; arXiv v3, May 2019)
**Authors:** Drew A. Hudson, Christopher D. Manning (Stanford)
**Code / data:** visualreasoning.net — no HF IDs or file formats given in the paper `[not stated]`
**What it is:** VQA benchmark over real images (Visual Genome), questions auto-generated from scene graphs. Every question has a functional program; every answer has a short + long (justification) form and a visual pointer.

## What was released
| Component | Size / content | Notes |
|---|---|---|
| Images | 113,018 (COCO + Flickr via Visual Genome) | +5k new hidden scene graphs crowdsourced for the test set (Sec. 3.1 fn. 2) |
| Questions, unbalanced ("all") | 22,669,678 | Raw engine output (Sec. 4.1) |
| Questions, balanced | ~1.7M | After answer-dist smoothing, similarity filtering, type downsampling (App. 8) |
| Splits | 70% train / 10% val / 10% test / 10% challenge | Split by image: all questions for an image share a split (Sec. 3.4) |
| Scene graphs | Cleaned/normalized VG graphs | Ontology: 1740 objects, 620 attributes, 330 relations (=2690 classes), 60 categories/subcategories (App. 12) |
| Per-question annotations | Functional program, structural type, semantic type, detailed type, long answer, region pointer | See Table 2 |

- Vocabulary: 3,097 words. Answer vocabulary: 1,878 answers (closed set → classification).
- Exact per-split counts for the balanced set `[not stated]`.

## Data / benchmark construction
1. **Scene graph normalization** (Sec. 3.1, App. 12): remove stop words, fix typos, merge synonyms, drop rare concepts; categorize vocabulary; prune unnatural edges (e.g. `(woman, in, shirt)`) via n-gram freq, co-occurrence, category rules, manual curation. Absence/uniqueness confirmed with a Faster R-CNN trained on VG at low threshold. Added: absolute/relative positions, same-color/material/shape pairs, global location/weather.
2. **Question engine** (Sec. 3.2): 524 patterns (250 hand-written + 274 templatized from VQA1.0), 117 question groups. Patterns have optional `[x]` and alternate `(x|y)` parts. Object slots filled with direct ("the bear") or indirect/nested references ("the bear on the left") → multi-hop. Indirect refs used when uniqueness can't be confirmed.
3. **Decoys:** for negative/logical questions, distractor objects/attributes chosen by plausibility in context; near-synonyms (e.g. pink/orange) excluded via manual per-concept lists.
4. **Filters during generation:** no references that leak the answer ("What color is the red apple?"); no questions about relations with multiple valid answers.
5. **Balancing** (Sec. 3.4, App. 8): two labels per question — global (answer type, e.g. `color`) and local (subject+type, e.g. `apple-color`). Per group, iterate answers in decreasing frequency; rejection-sample so head-mass/tail-mass ratio ≤ b, with min/max bounds on consecutive answer ratio c_{i+1}/c_i (keeps frequency ranking). Done globally then locally. Answer-distribution entropy +72%.
   - Value of `b` and the ratio bounds `[not stated]`.

### Question types (Table 2)
- **Structural** (final op): verify 22%, query 53%, choose 12%, logical 10%, compare 3%.
- **Semantic** (subject): object 11%, attribute 28%, category 6%, relation 52%, global 3%.
- **Reasoning steps:** 1 = 6%, 2 = 42%, 3 = 44%, 4+ = 8% (Fig. 13).
- **Detailed types (23):** queryGlobal, verifyGlobal, chooseGlobal, queryAttr, verifyAttr, verifyAttrs, chooseAttr, exist, existRel, logicOr, logicAnd, queryObject, chooseObject, queryRel, verifyRel, chooseRel, chooseObjRel, compare, common, twoSame, twoDiff, allSame, allDiff.
- Program format example: `select: table → filter: white → relate(subject,on): apple → query: color`.

## Evaluation protocol
| Metric | Definition | Direction |
|---|---|---|
| Accuracy | Exact match vs. single answer (closed vocab); also reported per structural/semantic type, open vs. binary | ↑ |
| Consistency | For each correctly answered q, accuracy on its entailed questions E_q; averaged over correct q's | ↑ |
| Validity | Answer is within question's scope (e.g. a color for a color question) | ↑ |
| Plausibility | Answer co-occurs ≥1 time with the question's subject anywhere in the dataset | ↑ |
| Distribution | Chi-square between true and predicted answer distributions | ↓ |
| Grounding | Model attention mass on the annotated relevant region r (attention models only) | ↑ |

- Entailment rules between question types: Fig. 14 / supplementary. Not enumerated in the text `[unclear from paper]`; use the official eval script.
- Human eval: 4,000 random questions on AMT, majority of 5 answers; workers saw suggested in-vocab answers (Fig. 16).
- All Table 1 numbers are on the **test** split.

## Baseline setup (App. 9)
| Setting | Value |
|---|---|
| Word embeddings | GloVe, 300-d |
| Image features | CNN baselines: ImageNet-pretrained spatial grid; BottomUp & MAC: Faster R-CNN object features |
| Classifier | Sigmoid-based over answer vocab |
| Optimizer | Adam |
| Epochs | 15 (~1 h/epoch) |
| MAC | Official code, 4 cells |
| BottomUp | Re-implemented (no official code); reproduces 67% on VQA 2.0 |
| Shared parts | Same LSTM, CNN, classifier across models |
| LR, batch size, hidden dims, hardware | `[not stated]` |

## Results that constrain design (Table 1, test)
| Model | Acc | Open | Binary | Consistency | Validity | Plausibility | Distribution | Grounding |
|---|---|---|---|---|---|---|---|---|
| Global prior | 28.93 | 16.52 | 42.99 | 51.78 | 89.02 | 75.34 | 130.86 | – |
| Local prior | 31.31 | 16.99 | 47.53 | 54.34 | 84.44 | 84.42 | 21.56 | – |
| CNN (image only) | 17.82 | 1.74 | 36.05 | 62.40 | 35.78 | 34.84 | 19.99 | – |
| LSTM (question only) | 41.07 | 22.69 | 61.90 | 68.68 | 96.39 | 87.30 | 17.93 | – |
| CNN+LSTM | 46.55 | 31.80 | 63.26 | 74.57 | 96.02 | 84.25 | 7.46 | – |
| BottomUp | 49.74 | 34.83 | 66.64 | 78.71 | 96.18 | 84.57 | 5.98 | 78.47 |
| MAC | 54.06 | 38.91 | 71.23 | 81.59 | 96.16 | 84.48 | 5.34 | 82.24 |
| Humans | 89.3 | 87.4 | 91.2 | 98.4 | 98.9 | 97.2 | – | – |

- **Transfer:** MAC GQA→VQA 52.1% (60.5% after FT) vs. 68.3% trained on VQA. MAC VQA→GQA 39.8% (46.5% after FT).
- **Input ablation (MAC, Fig. 12):** spatial < object features < gold scene graph ("perfect sight"). Programs as input: 59.7% acc / 85.85% consistency vs. text 53.8% / 81.59%.
- **Scaling:** accuracy still rising at 10M training questions (Fig. 11). More MAC cells (1→5) help.
- **Length:** more words → higher accuracy; more semantic ops → lower accuracy.
- **Grounding sanity check:** spatial features give 43% grounding vs. ~80% for object features.

## What this means for experiments
- Program, type labels, and region pointer exist for every question → you can stratify by reasoning type, hop count, or operation without extra annotation.
- Scene graphs give a "perfect-perception" oracle: separates perception errors from reasoning errors.
- Entailment sets allow consistency evaluation with no new labels.
- Answers are a closed 1,878-way set → classification head works; generative models need exact-string normalization `[normalization rules not stated]`.

## Pitfalls and caveats
- **Query == Open** in Table 1 (identical rows): all open questions are structurally "query". Don't report both as separate findings.
- **Two MAC numbers:** 54.06% (Table 1) vs. 53.8% (App. 10). Likely different splits/runs `[unclear from paper]`.
- **Unbalanced vs. balanced:** 22M set keeps real-world priors; benchmark numbers are on the balanced ~1.7M. State which you train on.
- **Priors still exist:** balancing is tunable smoothing, not removal. Blind LSTM gets 41.07% (61.90% on binary).
- **Plausibility is noisy** for rare objects (data scarcity; Sec. 4.4 fn. 6).
- **Questions are synthetic:** grammar-generated, not natural. No why/intention, OCR, or external-knowledge questions (App. 11).
- **Long questions are easier,** likely because they leak cues (App. 10). Don't use word count as a difficulty proxy; use program length.
- **Table 2 Open/Binary column** lists "verify" for twoSame/twoDiff/allSame/allDiff; these are yes/no, so treat as binary.
- VG coverage is incomplete; absence questions rely on a detector check, so some "no" labels may be wrong.

## Key variables
| Variable | Values | Effect |
|---|---|---|
| Training set | balanced (~1.7M) vs. all (22M) | All gives more data but heavier priors |
| Visual input | spatial CNN / object (Faster R-CNN) / gold scene graph | Accuracy and grounding rise with semantic level |
| Question input | text vs. functional program | Programs +5.9 acc, +4.3 consistency for MAC |
| Reasoning steps | 1 / 2 / 3 / 4+ | More steps → lower accuracy |
| MAC cells | 1–5 | More cells → higher accuracy |
| Training size | 10K–10M | No saturation observed |
