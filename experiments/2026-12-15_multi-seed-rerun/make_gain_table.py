"""Print the LaTeX rows of the paper's appendix table of paired gains.

Reads ``results/significance.csv`` (written by ``analyze_significance.py``).
Each row is the mean paired gain (SSCL minus Base., percentage points) with
its 95% t interval and the Holm-adjusted p-value of its family: the main
probes (``p_holm``), the ablation probes (``p_holm_ablation``) or K-Means
(``p_holm_cluster``). Macro-F1 cells belong to no Holm family and are left out.
"""

import argparse
from pathlib import Path

import pandas as pd

DATASETS = {"eurosat": "EuroSAT RGB", "pathmnist": "PathMNIST"}
PROBES = [
    ("logreg-scaled", "\\texttt{log-reg}", "p_holm"),
    ("knn-cosine", "\\texttt{knn}", "p_holm"),
    ("logreg-raw", "\\texttt{log-reg} (raw)", "p_holm_ablation"),
    ("knn-euclidean", "\\texttt{knn} (Euclidean)", "p_holm_ablation"),
]
FRACTIONS = [0.01, 0.1, 1.0]


def holm_text(p: float) -> str:
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def gain_text(row: pd.Series, scale: float) -> str:
    low, high = scale * row.gain_ci_low, scale * row.gain_ci_high
    return f"{scale * row.gain_mean:+.2f} [{low:.2f}, {high:.2f}]"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path(__file__).parent / "results" / "significance.csv",
    )
    table = pd.read_csv(parser.parse_args().csv)
    probes = table[
        (table.kind == "classification") & (table.metric == "accuracy")
    ]
    for block, label in (
        ("main", "Main probes"),
        ("ablation", "Ablation probes"),
    ):
        print(f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{label}}}}} \\\\")
        for dataset, name in DATASETS.items():
            first = True
            for probe, text, column in PROBES:
                part = probes[
                    (probes.dataset == dataset) & (probes.probe == probe)
                ]
                if part.empty or part.table.iloc[0] != block:
                    continue
                for i, fraction in enumerate(FRACTIONS):
                    row = part[
                        (part.label_fraction - fraction).abs() < 1e-9
                    ].iloc[0]
                    lead = [name if first else "", text if i == 0 else ""]
                    first = False
                    cells = lead + [
                        f"{int(100 * fraction)}\\%",
                        gain_text(row, 1.0),
                        holm_text(row[column]),
                    ]
                    print(" & ".join(cells) + " \\\\")
        print("\\midrule")
    print("\\multicolumn{5}{@{}l}{\\textit{$K$-Means}} \\\\")
    clusters = table[table.kind == "clustering"]
    for dataset, name in DATASETS.items():
        for i, metric in enumerate(("ari", "nmi")):
            row = clusters[
                (clusters.dataset == dataset) & (clusters.metric == metric)
            ].iloc[0]
            cells = [
                name if i == 0 else "",
                metric.upper(),
                "--",
                gain_text(row, 100.0),
                holm_text(row.p_holm_cluster),
            ]
            print(" & ".join(cells) + " \\\\")


if __name__ == "__main__":
    main()
