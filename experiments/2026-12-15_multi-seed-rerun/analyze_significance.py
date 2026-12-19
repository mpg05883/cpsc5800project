"""Mean, std and paired gains over seeds for the multi-seed rerun.

Reads finished runs from W&B (read only, no run is started). For every
probe cell, it reports the mean and sample std over seeds of the test
accuracy and macro F1 of the baseline (Base.) and SSCL encoders, and the
paired gain (SSCL minus Base., percentage points) with a 95% t interval and
a paired t-test p-value. For K-Means, it reports the mean and std of the
test ARI and NMI, plus the paired gain and its tests for them. Each paired
gain also gets an exact sign-flip p-value. Two Holm adjustments are written:
``p_holm`` covers the 12 accuracy comparisons of the main table (2 datasets
x 2 probes x 3 label fractions), ``p_holm_ablation`` covers the 12 accuracy
comparisons of the ablation probes (raw ``log-reg`` and Euclidean ``knn``),
``p_holm_cluster`` covers the 4 clustering cells (2 datasets x ARI and NMI),
and ``p_holm_all`` covers every endpoint
(48 probe cells and 4 clustering cells). Per-seed test predictions are not
logged, so there is no image-level bootstrap or McNemar test.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import wandb
from dotenv import load_dotenv
from scipy import stats

from cpsc5800project.utils.path import resolve_dotenv_file

EXPERIMENT = "2026-12-15_multi-seed-rerun"
MAIN_PROBES = ("logreg-scaled", "knn-cosine")
SPLIT_SEED = 42
ALPHA = 0.05

PROBE_SPEC = {
    "source": "2026-12-03_probe-full-labels",
    "seed_key": "label_seed",
    "record": "selected_probe",
    "keys": ["variant", "label_fraction"],
    "metrics": ["test_accuracy", "test_macro_f1"],
}
CLUSTER_SPEC = {
    "source": "2026-12-01_embedding-organization",
    "seed_key": "analysis_seed",
    "record": "cluster_metrics",
    "keys": [],
    "metrics": ["test_ari", "test_nmi"],
}


def parse_args() -> argparse.Namespace:
    """Parse the command line arguments."""
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46]
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=here / "results" / "significance.csv",
        help="CSV file to write.",
    )
    return parser.parse_args()


def load_records(api, project: str, spec: dict, seeds: list[int]):
    """One row per dataset, seed, encoder and cell, from the newest run.

    Seeds after the first come from this experiment's W&B group. The first
    seed also falls back to the source experiment's original group.
    """
    rows, seen = [], set()
    groups = (
        (f"{EXPERIMENT}/{spec['source']}", seeds),
        (spec["source"], seeds[:1]),
    )
    for group, allowed in groups:
        runs = api.runs(
            project,
            filters={"group": group, "state": "finished"},
            order="-created_at",
        )
        for run in runs:
            seed = run.config.get(spec["seed_key"])
            dataset = run.config.get("dataset")
            if seed not in allowed or run.config.get("split_seed") != (
                SPLIT_SEED
            ):
                continue
            # A run on another seed's encoder must not stand in for this one.
            source = run.config.get("source_config") or {}
            if source.get("seed") != seed or (dataset, seed) in seen:
                continue
            records = [
                row
                for row in run.scan_history()
                if row.get("record_type") == spec["record"]
                and row.get(spec["metrics"][0]) is not None
            ]
            if not records:
                continue
            seen.add((dataset, seed))
            for row in records:
                keep = ["encoder", *spec["keys"], *spec["metrics"]]
                rows.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        **{key: row.get(key) for key in keep},
                    }
                )
    return pd.DataFrame(rows)


def check_seeds(frame: pd.DataFrame, seeds: list[int], name: str) -> None:
    """Raise if a dataset lacks one of the expected seeds."""
    for dataset, part in frame.groupby("dataset"):
        found = sorted(part["seed"].unique())
        if found != sorted(seeds):
            raise SystemExit(f"{name}/{dataset}: seeds {found}, not {seeds}")


def paired_gain(gains: np.ndarray) -> dict:
    """Mean gain, 95% t interval, positive count and paired t-test p."""
    n = len(gains)
    mean, sd = gains.mean(), gains.std(ddof=1)
    half = stats.t.ppf(1 - ALPHA / 2, n - 1) * sd / np.sqrt(n)
    if sd == 0:
        p = 1.0 if mean == 0 else np.nan
    else:
        p = stats.ttest_1samp(gains, 0.0).pvalue
    return {
        "gain_mean": mean,
        "gain_ci_low": mean - half,
        "gain_ci_high": mean + half,
        "gain_sd": sd,
        "positive_seeds": int((gains > 0).sum()),
        "p_ttest": p,
        "p_signflip": sign_flip_p(gains),
    }


def sign_flip_p(gains: np.ndarray) -> float:
    """Exact two-sided sign-flip p-value for the mean gain.

    With n seeds its smallest value is 2 / 2**n, so 5 seeds give 0.0625.
    """
    n = len(gains)
    bits = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    null = np.abs(((2 * bits - 1) * gains).mean(axis=1))
    return float(np.mean(null >= abs(gains.mean()) - 1e-12))


def holm(p) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    scaled = (len(p) - np.arange(len(p))) * p[order]
    adjusted = np.minimum(1.0, np.maximum.accumulate(scaled))
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out


def summarize(frame, spec, kind, scale, with_gain):
    """Per-cell mean and std over seeds, and optionally the paired gain."""
    rows = []
    keys = ["dataset", *spec["keys"]]
    for metric in spec["metrics"]:
        wide = frame.pivot(
            index=[*keys, "seed"], columns="encoder", values=metric
        )
        for key, part in wide.groupby(level=keys):
            key = key if isinstance(key, tuple) else (key,)
            base = part["baseline"].to_numpy() * scale
            sscl = part["sscl"].to_numpy() * scale
            probe = key[1] if kind == "classification" else "kmeans"
            fraction = key[2] if kind == "classification" else np.nan
            row = {
                "kind": kind,
                "dataset": key[0],
                "probe": probe,
                "label_fraction": fraction,
                "metric": metric.removeprefix("test_"),
                "table": (
                    "clustering"
                    if kind == "clustering"
                    else "main"
                    if probe in MAIN_PROBES
                    else "ablation"
                ),
                "n_seeds": len(base),
                "base_mean": base.mean(),
                "base_std": base.std(ddof=1),
                "sscl_mean": sscl.mean(),
                "sscl_std": sscl.std(ddof=1),
            }
            if with_gain:
                row.update(paired_gain(sscl - base))
            rows.append(row)
    return rows


def main() -> None:
    """Load the runs, compute the statistics and write the CSV."""
    args = parse_args()
    load_dotenv(resolve_dotenv_file())
    project = f"{os.environ['WANDB_ENTITY']}/{os.environ['WANDB_PROJECT']}"
    api = wandb.Api()

    probes = load_records(api, project, PROBE_SPEC, args.seeds)
    clusters = load_records(api, project, CLUSTER_SPEC, args.seeds)
    check_seeds(probes, args.seeds, PROBE_SPEC["source"])
    check_seeds(clusters, args.seeds, CLUSTER_SPEC["source"])

    rows = summarize(probes, PROBE_SPEC, "classification", 100.0, True)
    rows += summarize(clusters, CLUSTER_SPEC, "clustering", 1.0, True)
    table = pd.DataFrame(rows).sort_values(
        ["kind", "dataset", "table", "probe", "label_fraction", "metric"],
        ascending=[True, True, True, True, False, True],
    )
    table["p_holm_all"] = holm(table["p_ttest"].fillna(1))
    family = (table["table"] == "main") & (table["metric"] == "accuracy")
    table["p_holm"] = np.nan
    table.loc[family, "p_holm"] = holm(table.loc[family, "p_ttest"].fillna(1))
    ablation = (table["table"] == "ablation") & (table["metric"] == "accuracy")
    table["p_holm_ablation"] = np.nan
    table.loc[ablation, "p_holm_ablation"] = holm(
        table.loc[ablation, "p_ttest"].fillna(1)
    )
    clustering = table["kind"] == "clustering"
    table["p_holm_cluster"] = np.nan
    table.loc[clustering, "p_holm_cluster"] = holm(
        table.loc[clustering, "p_ttest"].fillna(1)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False, float_format="%.6g")
    print(f"Wrote {len(table)} rows to {args.output}")


if __name__ == "__main__":
    main()
