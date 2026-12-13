"""Upload saved domain shift tables and figures to Weights & Biases.

Reads a finished `analyze_domain_shift.py` output directory and logs its CSV
files as tables and its figure as an image. It does not recompute anything
and does not write to `data/`.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import wandb

from cpsc5800project.utils.wandb import init_run

TABLES = ("class_scores", "color_stats")
FIGURE = "color_histograms.png"


def upload(args: argparse.Namespace) -> None:
    """Log the saved tables and figure of one analysis run."""
    config = json.loads((args.analysis_dir / "config.json").read_text())
    run = init_run(
        args,
        job_type="domain-shift",
        name=f"{config['dataset']}-domain-shift-{args.analysis_dir.name}",
        group="2026-12-03_probe-full-labels",
        config={"analysis": config},
        tags=["domain-shift", config["dataset"]],
    )
    for name in TABLES:
        frame = pd.read_csv(args.analysis_dir / f"{name}.csv")
        run.log({name: wandb.Table(dataframe=frame)})
    run.log({"color_histograms": wandb.Image(str(args.analysis_dir / FIGURE))})
    print(f"Uploaded: {run.url}", flush=True)
    run.finish()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis-dir",
        type=Path,
        required=True,
        help="Finished domain-shift output directory.",
    )
    parser.add_argument(
        "--wandb-mode",
        choices=["online", "offline", "disabled"],
        default="disabled",
    )
    upload(parser.parse_args(argv))


if __name__ == "__main__":
    main()
