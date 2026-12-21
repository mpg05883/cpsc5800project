# Experiments

Each date-prefixed folder is a self-contained experiment with its own `README.md`, results notebook, and results.

| Date | Name | Status | Description |
|------|------|--------|-------------|
| 2026-01-01 | `2026-01-01_example` | Template | End-to-end sanity check of the project setup |
| 2026-11-17 | `2026-11-17_gqa-eda` | Scaffolded | EDA of GQA: paper Figures 5 and 6, token counts, scene graph plots |
| 2026-11-24 | `2026-11-24_image-datasets-eda` | Scaffolded | EuroSAT and PathMNIST: image grids, class balance, label budgets, RGB statistics |
| 2026-11-25 | `2026-11-25_resnet50-sscl` | Implemented | Frozen ImageNet ResNet-50 baseline, unlabeled SSCL adaptation, paired embeddings |
| 2026-12-01 | `2026-12-01_linear-probe` | Implemented | L2 logistic regression on frozen baseline and SSCL embeddings with 1% and 10% labels |
| 2026-12-01 | `2026-12-01_knn-probe` | Implemented | K-nearest-neighbor classification on frozen baseline and SSCL embeddings with 1% and 10% labels |
| 2026-12-01 | `2026-12-01_embedding-organization` | Implemented | K-means, ARI/NMI, and UMAP/t-SNE analysis of frozen encoder embeddings |
| 2026-12-03 | `2026-12-03_probe-full-labels` | Implemented | Linear and KNN probes at 1%, 10% and 100% labels, with scaled and cosine variants |
| 2026-12-15 | `2026-12-15_multi-seed-rerun` | Scaffolded | Rerun of the SSCL, probe and clustering experiments on seeds 43-46 |
| 2026-12-19 | `2026-12-19_ablations` | Scaffolded | Ablations of SSCL on EuroSAT and PathMNIST (seed 42): augmentation, duration, loss temperature and encoder checkpoint |
| 2026-12-19 | `2026-12-19_cross-domain-transfer` | Scaffolded | SSCL encoders adapted on one dataset, probed on the other, seeds 42-46 |

## Convention
- Create a new `YYYY-MM-DD_<short-name>/` folder for each experiment — don't rewrite old ones.
- Each folder contains: `README.md` (setup, results, observations), a results notebook, `results/`, `logs/`, and optionally `run.py`.
- Mirror it in `cli/<experiment>/` with sbatch scripts.
- This README should only contain brief descriptions of each experiment. Detailed setup, results, and observations belong in each experiment's own `README.md`.
