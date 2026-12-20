"""Compare transferred, frozen and in-domain SSCL encoders from W&B.

For each target dataset, probe and label fraction, this script pulls the
final probe records of the cross-domain transfer runs and of the
in-domain SSCL runs. It writes the raw records and a summary table with
the paired gain of the transferred encoder over the frozen baseline, a
95% Student's t interval, and a Holm-corrected paired t-test p-value.

Needs WANDB_ENTITY and WANDB_PROJECT in the environment (.env).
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

TRANSFER_GROUPS = [
    "2026-12-19_cross-domain-transfer/2026-12-03_probe-full-labels",
]
IN_DOMAIN_GROUPS = [
    "2026-12-03_probe-full-labels",
    "2026-12-15_multi-seed-rerun/2026-12-03_probe-full-labels",
]
KEYS = ["dataset", "seed", "variant", "frac"]


def fetch_records(api, project, kind, groups):
    """Return the final probe record of every finished run in `groups`."""
    rows = []
    for group in groups:
        runs = api.runs(project, filters={"group": group, "state": "finished"})
        for run in runs:
            source = run.config.get("source_config") or {}
            for rec in run.scan_history():
                if rec.get("record_type") != "selected_probe":
                    continue
                rows.append(
                    {
                        "kind": kind,
                        "group": group,
                        "run": run.id,
                        "dataset": run.config["dataset"],
                        "seed": run.config.get("label_seed"),
                        "source": source.get("encoder_source_dataset"),
                        "variant": rec["variant"],
                        "encoder": rec["encoder"],
                        "frac": rec["label_fraction"],
                        "test_acc": rec["test_accuracy"],
                        "test_f1": rec["test_macro_f1"],
                        "val_acc": rec["val_accuracy"],
                    }
                )
    return pd.DataFrame(rows)


def holm(p_values):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p_values)
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, idx in enumerate(np.argsort(p)):
        running = max(running, (len(p) - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def pair_encoders(records):
    """One row per (dataset, seed, variant, frac) with three accuracies."""
    transfer = records[records.kind == "transfer"]
    in_domain = records[
        (records.kind == "in_domain") & (records.encoder == "sscl")
    ]
    frozen = transfer[transfer.encoder == "baseline"].rename(
        columns={"test_acc": "frozen"}
    )[KEYS + ["frozen"]]
    moved = transfer[transfer.encoder == "sscl"].rename(
        columns={"test_acc": "transfer"}
    )[KEYS + ["source", "transfer"]]
    own = in_domain.rename(columns={"test_acc": "in_domain"})[
        KEYS + ["in_domain"]
    ]
    return moved.merge(frozen, on=KEYS).merge(own, on=KEYS)


def summarize(paired):
    """Summarize each (dataset, variant, frac) cell over seeds."""
    rows = []
    for (dataset, variant, frac), cell in paired.groupby(
        ["dataset", "variant", "frac"]
    ):
        gain = (cell.transfer - cell.frozen).to_numpy() * 100
        n = len(gain)
        half = stats.t.ppf(0.975, n - 1) * gain.std(ddof=1) / np.sqrt(n)
        rows.append(
            {
                "target": dataset,
                "source": cell.source.iloc[0],
                "probe": variant,
                "frac": frac,
                "n_seeds": n,
                "frozen_mean": cell.frozen.mean() * 100,
                "frozen_std": cell.frozen.std(ddof=1) * 100,
                "transfer_mean": cell.transfer.mean() * 100,
                "transfer_std": cell.transfer.std(ddof=1) * 100,
                "in_domain_mean": cell.in_domain.mean() * 100,
                "in_domain_std": cell.in_domain.std(ddof=1) * 100,
                "gain_mean": gain.mean(),
                "gain_ci_low": gain.mean() - half,
                "gain_ci_high": gain.mean() + half,
                "positive_seeds": int((gain > 0).sum()),
                "p": stats.ttest_1samp(gain, 0).pvalue,
            }
        )
    table = pd.DataFrame(rows)
    table["holm_p"] = holm(table["p"])
    return table.sort_values(["target", "probe", "frac"]).reset_index(
        drop=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent / "results" / "analysis",
        help="Directory for records.csv and summary.csv.",
    )
    args = parser.parse_args()

    load_dotenv(resolve_dotenv_file())
    project = f"{os.environ['WANDB_ENTITY']}/{os.environ['WANDB_PROJECT']}"
    api = wandb.Api()
    records = pd.concat(
        [
            fetch_records(api, project, "transfer", TRANSFER_GROUPS),
            fetch_records(api, project, "in_domain", IN_DOMAIN_GROUPS),
        ],
        ignore_index=True,
    )
    table = summarize(pair_encoders(records))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records.to_csv(args.output_dir / "records.csv", index=False)
    table.to_csv(args.output_dir / "summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
