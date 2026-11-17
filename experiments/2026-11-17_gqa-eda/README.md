# 2026-11-17_gqa-eda

General survey of GQA. Plan: `notes/writeups/2026-11-17_gqa_eda.md`.
W&B group: `2026-11-17_gqa-eda`.

## Setup

1. Download the data on the cluster:
   `./cli/utils/download_gqa.sh sceneGraphs questions1.2 images`.
2. Dev run (tracking disabled):
   `sbatch --job-name=gqa-eda cli/2026-11-17_gqa-eda/run.sh`.
3. Real run (uploads to W&B):
   `sbatch --job-name=gqa-eda cli/2026-11-17_gqa-eda/run.sh --real`.

Local run on a small split of files:
`uv run python experiments/2026-11-17_gqa-eda/plot_gqa_figures.py
--data-dir <dir>`. Use `--skip-balancing` to skip the large
`val_all_questions.json`.

- Seed: 0 (image sampling, group picking).
- Split: `val` (balanced and all questions, scene graphs, images).
- Memory: the `val_all_questions.json` parse needs a large amount of
  memory. The measured peak (job 33706774) is 16.9 GB. The sbatch
  script requests 24G.
- Parsing: `orjson`. Tokens: nltk `TreebankWordTokenizer`.

## Outputs

`results/figures/`: `gqa_balancing`, `gqa_composition`, `gqa_tokens`,
`scene_graph_stats`, `scene_names`, `scene_graph_overlays`,
`scene_graph_graphs` (PNG and PDF, 300 dpi).

`results/data/`: `entropy.csv`, `answer_counts.json`,
`paper_comparison.csv`, `questions_balanced.csv.gz`,
`question_length_summary.csv`, `scene_graph_stats.csv.gz`,
`names_{objects,attributes,relations}.csv`, `sample_images.json`.

## Results

Not run on real data yet. Fill in after the dev run: sizes, paper
mismatches (percentages and the +72% entropy change), and explanations.

## Observations

Not run yet.
