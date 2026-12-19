"""Print the LaTeX rows of the paper's validation and test results table.

Reads finished runs from W&B (read only). Each cell is the mean and sample
standard deviation over seeds of the probe's accuracy or macro-F1 (percent)
for the frozen baseline (Base.) and SSCL encoders.
"""

import numpy as np
from plot_label_fraction import DATASETS, load_selected

PROBES = [
    ("logreg-scaled", "\\texttt{log-reg}"),
    ("knn-cosine", "\\texttt{knn}"),
]
METRICS = [
    ("val", "accuracy", "Val Acc."),
    ("val", "macro_f1", "Val Macro-F1"),
    ("test", "accuracy", "Test Acc."),
    ("test", "macro_f1", "Test Macro-F1"),
]
FRACTIONS = [0.01, 0.1, 1.0]


def cell(values: list[float], bold: bool) -> str:
    text = f"{np.mean(values):.2f}$\\pm${np.std(values, ddof=1):.2f}"
    return f"\\textbf{{{text}}}" if bold else text


def main() -> None:
    scores = {
        (split, metric): load_selected(f"{split}_{metric}")
        for split, metric, _ in METRICS
    }
    for dataset, name in DATASETS.items():
        first = True
        for variant, probe in PROBES:
            for i, (split, metric, label) in enumerate(METRICS):
                data = scores[(split, metric)]
                cells = []
                for fraction in FRACTIONS:
                    base = data[(dataset, variant, "baseline", fraction)]
                    sscl = data[(dataset, variant, "sscl", fraction)]
                    better = np.mean(sscl) > np.mean(base)
                    cells += [cell(base, not better), cell(sscl, better)]
                lead = [name if first else "", probe if i == 0 else ""]
                first = False
                print(" & ".join(lead + [label] + cells) + " \\\\")
        print("\\midrule")


if __name__ == "__main__":
    main()
