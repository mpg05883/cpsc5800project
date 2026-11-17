"""GQA EDA: recreate paper Figures 5 and 6, count question tokens, and plot
scene graphs.

Outputs go to experiments/<experiment>/results/{figures,data}/. With
--wandb-mode online, the figures, tables, and raw data are uploaded to the
W&B group named after the experiment.

Usage:
    uv run python experiments/2026-11-17_gqa-eda/plot_gqa_figures.py \
        --split val --wandb-mode disabled
"""

import argparse
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import orjson  # noqa: E402
import pandas as pd  # noqa: E402
import wandb  # noqa: E402
from PIL import Image  # noqa: E402

from cpsc5800project.data.gqa import (  # noqa: E402
    answer_entropy,
    count_program_steps,
    get_group_labels,
    iter_questions,
    tokenize_question,
)
from cpsc5800project.utils.path import (  # noqa: E402
    resolve_gqa_dir,
    resolve_results_dir,
)
from cpsc5800project.utils.wandb import (  # noqa: E402
    create_slurm_config,
    init_run,
)

logger = logging.getLogger(__name__)

# Okabe-Ito colorblind-safe palette.
PALETTE = [
    "#E69F00",
    "#56B4E9",
    "#009E73",
    "#F0E442",
    "#0072B2",
    "#D55E00",
    "#CC79A7",
    "#000000",
]
# Palette entries that are light enough to need black text.
LIGHT_COLORS = {"#E69F00", "#56B4E9", "#F0E442"}
DPI = 300

PAPER_STRUCTURAL = {
    "query": 53,
    "verify": 22,
    "choose": 12,
    "logical": 10,
    "compare": 3,
}
PAPER_SEMANTIC = {
    "relation": 52,
    "attribute": 28,
    "object": 11,
    "category": 6,
    "global": 3,
}
PAPER_STEPS = {"1": 6, "2": 42, "3": 44, "4+": 8}
PAPER_ENTROPY_GAIN = 72.0
SEMANTIC_NAMES = {
    "rel": "relation",
    "attr": "attribute",
    "obj": "object",
    "cat": "category",
    "global": "global",
}
# Name fragments used to pick default groups from the printed candidates.
DEFAULT_GLOBAL_KEYWORDS = ["color", "material", "animal"]
DEFAULT_LOCAL_KEYWORDS = ["apple", "table", "shirt"]


def question_file(data_dir: Path, split: str, balanced: bool) -> Path:
    """Resolve a single question file under `data_dir`.

    Args:
        data_dir (Path): The GQA directory.
        split (str): The split name (e.g., "val").
        balanced (bool): Balanced file if True, all-questions otherwise.

    Returns:
        Path: The path to `<split>_{balanced,all}_questions.json`.
    """
    kind = "balanced" if balanced else "all"
    return data_dir / f"{split}_{kind}_questions.json"


def save_figure(fig: plt.Figure, figures_dir: Path, name: str) -> list[Path]:
    """Save a figure as PNG and PDF at 300 dpi, then close it.

    Args:
        fig (plt.Figure): The figure to save.
        figures_dir (Path): The output directory.
        name (str): The file name without an extension.

    Returns:
        list[Path]: The written PNG and PDF paths.
    """
    paths = []
    for ext in ("png", "pdf"):
        path = figures_dir / f"{name}.{ext}"
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    logger.info(f"Saved {name}.png and {name}.pdf")
    return paths


def count_answers(
    path: Path,
) -> tuple[Counter, dict[str, Counter], dict[str, Counter]]:
    """Count answers overall and per global and local group.

    Args:
        path (Path): A question file.

    Returns:
        tuple: The pooled answer counts, the counts per global group, and
            the counts per local group.
    """
    overall: Counter = Counter()
    by_global: dict[str, Counter] = defaultdict(Counter)
    by_local: dict[str, Counter] = defaultdict(Counter)
    for _, entry in iter_questions([path]):
        answer = entry["answer"]
        global_label, local_label = get_group_labels(entry)
        overall[answer] += 1
        if global_label:
            by_global[global_label][answer] += 1
        if local_label:
            by_local[local_label][answer] += 1
    return overall, by_global, by_local


def pick_groups(
    counts: dict[str, Counter], keywords: list[str], n: int
) -> list[str]:
    """Pick n groups. Prefer labels that contain a keyword, then fill with
    the most frequent labels.

    Args:
        counts (dict[str, Counter]): Answer counts per group label.
        keywords (list[str]): Name fragments to look for, in order.
        n (int): The number of groups to return.

    Returns:
        list[str]: The chosen group labels.
    """
    by_size = sorted(counts, key=lambda k: -sum(counts[k].values()))
    chosen: list[str] = []
    for keyword in keywords:
        for label in by_size:
            if keyword in label.lower() and label not in chosen:
                chosen.append(label)
                break
    for label in by_size:
        if len(chosen) >= n:
            break
        if label not in chosen:
            chosen.append(label)
    return chosen[:n]


def print_candidates(name: str, counts: dict[str, Counter]) -> None:
    """Log the 15 largest group labels so the user can swap them.

    Args:
        name (str): "global" or "local".
        counts (dict[str, Counter]): Answer counts per group label.
    """
    ranked = sorted(counts, key=lambda k: -sum(counts[k].values()))[:15]
    logger.info(f"Top {name} group candidates (all-questions set):")
    for label in ranked:
        logger.info(f"  {label}: {sum(counts[label].values())}")


def plot_balancing(
    before: dict[str, Counter],
    after: dict[str, Counter],
    groups: list[tuple[str, str]],
    split: str,
) -> plt.Figure:
    """Plot top-10 answer frequencies before and after balancing (paper
    Fig. 5). One row per group, one column per set, shared y within a row.

    Args:
        before (dict[str, Counter]): Counts per "kind:label", all set.
        after (dict[str, Counter]): Counts per "kind:label", balanced set.
        groups (list[tuple[str, str]]): (kind, label) pairs to plot.
        split (str): The split name, for the title.

    Returns:
        plt.Figure: The figure.
    """
    fig, axes = plt.subplots(
        len(groups),
        2,
        figsize=(11, 2.8 * len(groups)),
        sharey="row",
        squeeze=False,
    )
    for row, (kind, label) in enumerate(groups):
        key = f"{kind}:{label}"
        panels = [
            ("Before (all)", before[key], PALETTE[4]),
            ("After (balanced)", after[key], PALETTE[2]),
        ]
        for col, (title, counts, color) in enumerate(panels):
            ax = axes[row, col]
            total = sum(counts.values()) or 1
            top = counts.most_common(10)
            ax.bar(range(len(top)), [c / total for _, c in top], color=color)
            ax.set_xticks(range(len(top)))
            ax.set_xticklabels(
                [a for a, _ in top], rotation=45, ha="right", fontsize=9
            )
            ax.set_title(f"{kind}: {label} - {title}", fontsize=10)
            if col == 0:
                ax.set_ylabel("Relative frequency", fontsize=10)
    fig.suptitle(
        f"Answer distribution before and after balancing ({split})",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    return fig


def entropy_table(
    before: dict[str, Counter],
    after: dict[str, Counter],
    overall_before: Counter,
    overall_after: Counter,
) -> pd.DataFrame:
    """Compute answer entropy before and after balancing.

    Args:
        before (dict[str, Counter]): Counts per "kind:label", all set.
        after (dict[str, Counter]): Counts per "kind:label", balanced set.
        overall_before (Counter): Pooled answer counts, all set.
        overall_after (Counter): Pooled answer counts, balanced set.

    Returns:
        pd.DataFrame: Pooled and mean rows first, then one row per group.
            Columns: name, before_bits, after_bits, change_pct.
    """
    rows = [
        {
            "name": key,
            "before_bits": answer_entropy(before[key]),
            "after_bits": answer_entropy(after[key]),
        }
        for key in sorted(set(before) & set(after))
    ]
    frame = pd.DataFrame(rows)
    summary = [
        {
            "name": "POOLED (all answers)",
            "before_bits": answer_entropy(overall_before),
            "after_bits": answer_entropy(overall_after),
        }
    ]
    for kind in ("global", "local"):
        sub = frame[frame["name"].str.startswith(f"{kind}:")]
        if len(sub):
            summary.append(
                {
                    "name": f"MEAN over {kind} groups",
                    "before_bits": sub["before_bits"].mean(),
                    "after_bits": sub["after_bits"].mean(),
                }
            )
    frame = pd.concat([pd.DataFrame(summary), frame], ignore_index=True)
    frame["change_pct"] = (
        100
        * (frame["after_bits"] - frame["before_bits"])
        / frame["before_bits"]
    )
    return frame


def bin_steps(n: int) -> str:
    """Bin a step count into the paper's categories.

    Args:
        n (int): The number of steps.

    Returns:
        str: "1", "2", "3", or "4+".
    """
    return "4+" if n >= 4 else str(max(n, 1))


def percent(counter: Counter, keys: list[str]) -> dict[str, float]:
    """Convert counts to percentages of the total.

    Args:
        counter (Counter): The counts.
        keys (list[str]): The keys to report, in order.

    Returns:
        dict[str, float]: Percentage per key.
    """
    total = sum(counter.values()) or 1
    return {k: 100 * counter.get(k, 0) / total for k in keys}


def l1_distance(ours: dict[str, float], paper: dict[str, int]) -> float:
    """Sum the absolute percentage differences.

    Args:
        ours (dict[str, float]): Our percentages.
        paper (dict[str, int]): The paper's percentages.

    Returns:
        float: The L1 distance.
    """
    return sum(abs(ours[k] - paper[k]) for k in paper)


def build_question_table(path: Path) -> pd.DataFrame:
    """Build one row of features per question.

    Args:
        path (Path): The balanced question file.

    Returns:
        pd.DataFrame: Columns: question_id, image_id, structural,
            semantic, detailed, answer, group_global, group_local,
            n_words, n_tokens, steps_raw, steps_no_select, n_entailed,
            n_equivalent.
    """
    rows = []
    for qid, entry in iter_questions([path]):
        types = entry.get("types", {})
        semantic = entry.get("semantic", [])
        global_label, local_label = get_group_labels(entry)
        text = entry["question"]
        rows.append(
            {
                "question_id": qid,
                "image_id": entry["imageId"],
                "structural": types.get("structural"),
                "semantic": types.get("semantic"),
                "detailed": types.get("detailed"),
                "answer": entry["answer"],
                "group_global": global_label,
                "group_local": local_label,
                "n_words": len(text.rstrip("?. ").split()),
                "n_tokens": len(tokenize_question(text)),
                "steps_raw": count_program_steps(semantic),
                "steps_no_select": count_program_steps(
                    semantic, exclude_select=True
                ),
                "n_entailed": len(entry.get("entailed", [])),
                "n_equivalent": len(entry.get("equivalent", [])),
            }
        )
    return pd.DataFrame(rows)


def donut(ax: plt.Axes, pct: dict[str, float], title: str) -> None:
    """Draw a donut chart with percentage labels.

    Args:
        ax (plt.Axes): The axes.
        pct (dict[str, float]): Percentage per category.
        title (str): The chart title.
    """
    labels = list(pct)
    values = [pct[k] for k in labels]
    colors = PALETTE[: len(labels)]
    wedges, _ = ax.pie(
        values,
        colors=colors,
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.4, "edgecolor": "white"},
    )
    for wedge, color, value in zip(wedges, colors, values):
        if value < 2:
            continue
        angle = np.deg2rad((wedge.theta1 + wedge.theta2) / 2)
        ax.text(
            0.8 * np.cos(angle),
            0.8 * np.sin(angle),
            f"{value:.0f}%",
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="black" if color in LIGHT_COLORS else "white",
        )
    ax.legend(
        wedges,
        [f"{k} ({pct[k]:.1f}%)" for k in labels],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.02),
        fontsize=9,
        frameon=False,
        ncol=2,
    )
    ax.set_title(title, fontsize=12)


def plot_composition(
    structural: dict[str, float],
    semantic: dict[str, float],
    steps: dict[str, float],
    steps_title: str,
    n_words: pd.Series,
) -> plt.Figure:
    """Plot dataset composition (paper Fig. 6): three donuts and a
    question length line plot.

    Args:
        structural (dict[str, float]): Structural type percentages.
        semantic (dict[str, float]): Semantic type percentages.
        steps (dict[str, float]): Step-count percentages.
        steps_title (str): The title of the steps donut.
        n_words (pd.Series): The words per question.

    Returns:
        plt.Figure: The figure.
    """
    fig = plt.figure(figsize=(13, 8))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.3, 1])
    donut(fig.add_subplot(grid[0, 0]), structural, "Structural types")
    donut(fig.add_subplot(grid[0, 1]), semantic, "Semantic types")
    donut(fig.add_subplot(grid[0, 2]), steps, steps_title)
    ax = fig.add_subplot(grid[1, :])
    lengths = np.arange(0, 31)
    hist = np.array([(n_words == k).sum() for k in lengths], dtype=float)
    ax.plot(
        lengths,
        hist / max(hist.sum(), 1),
        color=PALETTE[4],
        marker="o",
        label=f"GQA (mean {n_words.mean():.1f}, std {n_words.std():.1f})",
    )
    ax.set_xlabel("Question length (words)", fontsize=11)
    ax.set_ylabel("Normalized frequency", fontsize=11)
    ax.set_xlim(0, 30)
    ax.legend(fontsize=10)
    fig.tight_layout()
    return fig


def plot_tokens(table: pd.DataFrame) -> plt.Figure:
    """Plot the nltk token count and the word count per question.

    Args:
        table (pd.DataFrame): The question table.

    Returns:
        plt.Figure: The figure.
    """
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.arange(0, 36) - 0.5
    ax.hist(
        table["n_tokens"],
        bins=bins,
        density=True,
        alpha=0.7,
        color=PALETTE[5],
        label=f"nltk tokens (mean {table['n_tokens'].mean():.1f})",
    )
    ax.hist(
        table["n_words"],
        bins=bins,
        density=True,
        alpha=0.7,
        color=PALETTE[1],
        label=f"words (mean {table['n_words'].mean():.1f})",
    )
    ax.set_xlabel("Length of question", fontsize=11)
    ax.set_ylabel("Normalized frequency", fontsize=11)
    ax.legend(fontsize=10)
    fig.tight_layout()
    return fig


def scene_graph_tables(
    graphs: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, Counter]]:
    """Compute per-image counts and name frequencies of scene graphs.

    Args:
        graphs (dict[str, dict[str, Any]]): Scene graphs by image ID.

    Returns:
        tuple[pd.DataFrame, dict[str, Counter]]: A per-image table
            (image_id, width, height, n_objects, n_attributes,
            n_relations, location, weather) and the name counts for
            "objects", "attributes", and "relations".
    """
    names: dict[str, Counter] = {
        "objects": Counter(),
        "attributes": Counter(),
        "relations": Counter(),
    }
    rows = []
    for image_id, graph in graphs.items():
        objects = graph.get("objects", {})
        n_attr = n_rel = 0
        for obj in objects.values():
            names["objects"][obj["name"]] += 1
            for attr in obj.get("attributes", []):
                names["attributes"][attr] += 1
                n_attr += 1
            for rel in obj.get("relations", []):
                names["relations"][rel["name"]] += 1
                n_rel += 1
        rows.append(
            {
                "image_id": image_id,
                "width": graph.get("width"),
                "height": graph.get("height"),
                "n_objects": len(objects),
                "n_attributes": n_attr,
                "n_relations": n_rel,
                "location": graph.get("location"),
                "weather": graph.get("weather"),
            }
        )
    return pd.DataFrame(rows), names


def plot_scene_graph_stats(frame: pd.DataFrame) -> plt.Figure:
    """Plot histograms of objects, attributes, and relations per image.

    Args:
        frame (pd.DataFrame): The per-image scene graph table.

    Returns:
        plt.Figure: The figure.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col, color in zip(
        axes,
        ["n_objects", "n_attributes", "n_relations"],
        [PALETTE[4], PALETTE[2], PALETTE[5]],
    ):
        ax.hist(frame[col], bins=40, color=color)
        ax.set_xlabel(col.replace("n_", "") + " per image", fontsize=11)
        ax.set_ylabel("Images", fontsize=11)
        ax.set_title(f"mean {frame[col].mean():.1f}", fontsize=11)
    fig.tight_layout()
    return fig


def plot_top_names(names: dict[str, Counter], top: int = 20) -> plt.Figure:
    """Plot the most frequent object, attribute, and relation names. The
    relations are shown with and without left/right.

    Args:
        names (dict[str, Counter]): Name counts by kind.
        top (int): The number of names per panel. Defaults to 20.

    Returns:
        plt.Figure: The figure.
    """
    no_lr = Counter(
        {
            k: v
            for k, v in names["relations"].items()
            if "left" not in k and "right" not in k
        }
    )
    panels = [
        ("Objects", names["objects"], PALETTE[4]),
        ("Attributes", names["attributes"], PALETTE[2]),
        ("Relations (all)", names["relations"], PALETTE[5]),
        ("Relations (no left/right)", no_lr, PALETTE[6]),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(18, 6))
    for ax, (title, counts, color) in zip(axes, panels):
        common = counts.most_common(top)[::-1]
        ax.barh([k for k, _ in common], [v for _, v in common], color=color)
        ax.set_title(title, fontsize=12)
        ax.tick_params(axis="y", labelsize=9)
    fig.tight_layout()
    return fig


def pick_images(
    graphs: dict[str, dict[str, Any]], n: int, seed: int
) -> list[str]:
    """Pick n images with a readable scene graph, using a fixed seed.

    Args:
        graphs (dict[str, dict[str, Any]]): Scene graphs by image ID.
        n (int): The number of images.
        seed (int): The random seed.

    Returns:
        list[str]: The chosen image IDs.
    """
    candidates = sorted(
        image_id
        for image_id, graph in graphs.items()
        if 6 <= len(graph.get("objects", {})) <= 20
        and sum(len(o.get("relations", [])) for o in graph["objects"].values())
        >= 4
    )
    return random.Random(seed).sample(candidates, min(n, len(candidates)))


def top_objects(graph: dict[str, Any], limit: int = 12) -> dict[str, Any]:
    """Keep the largest objects of a scene graph.

    Args:
        graph (dict[str, Any]): A scene graph.
        limit (int): The number of objects to keep. Defaults to 12.

    Returns:
        dict[str, Any]: The kept objects by object ID.
    """
    items = sorted(
        graph["objects"].items(), key=lambda kv: -kv[1]["w"] * kv[1]["h"]
    )
    return dict(items[:limit])


def plot_overlay(
    image_id: str, graph: dict[str, Any], images_dir: Path, ax: plt.Axes
) -> None:
    """Draw boxes, names, and relation arrows on an image. Left/right
    relations are skipped to keep the picture readable.

    Args:
        image_id (str): The image ID.
        graph (dict[str, Any]): The scene graph of the image.
        images_dir (Path): The GQA images directory.
        ax (plt.Axes): The axes.
    """
    path = images_dir / f"{image_id}.jpg"
    if path.exists():
        ax.imshow(Image.open(path).convert("RGB"))
    else:
        logger.warning(f"Missing image {path}; using a blank canvas.")
        ax.imshow(np.ones((graph["height"], graph["width"], 3)))
    objects = top_objects(graph)
    centers = {}
    for i, (oid, obj) in enumerate(objects.items()):
        color = PALETTE[i % len(PALETTE)]
        ax.add_patch(
            plt.Rectangle(
                (obj["x"], obj["y"]),
                obj["w"],
                obj["h"],
                fill=False,
                edgecolor=color,
                linewidth=2,
            )
        )
        ax.text(
            obj["x"] + 2,
            obj["y"] + 2,
            obj["name"],
            fontsize=7,
            va="top",
            color="white" if color not in LIGHT_COLORS else "black",
            bbox={"facecolor": color, "alpha": 0.85, "pad": 1},
        )
        centers[oid] = (obj["x"] + obj["w"] / 2, obj["y"] + obj["h"] / 2)
    for oid, obj in objects.items():
        for rel in obj.get("relations", []):
            target = rel["object"]
            if target not in centers:
                continue
            if "left" in rel["name"] or "right" in rel["name"]:
                continue
            ax.annotate(
                "",
                xy=centers[target],
                xytext=centers[oid],
                arrowprops={"arrowstyle": "->", "color": "white"},
            )
            mid = (
                (centers[oid][0] + centers[target][0]) / 2,
                (centers[oid][1] + centers[target][1]) / 2,
            )
            ax.text(
                *mid,
                rel["name"],
                fontsize=6,
                color="white",
                bbox={"facecolor": "black", "alpha": 0.6, "pad": 0.5},
            )
    ax.set_title(f"image {image_id}", fontsize=9)
    ax.axis("off")


def plot_graph(image_id: str, graph: dict[str, Any], ax: plt.Axes) -> None:
    """Draw a node-link diagram of a scene graph.

    Args:
        image_id (str): The image ID.
        graph (dict[str, Any]): The scene graph of the image.
        ax (plt.Axes): The axes.
    """
    objects = top_objects(graph)
    digraph = nx.DiGraph()
    for oid, obj in objects.items():
        digraph.add_node(oid, label=obj["name"])
    edge_labels = {}
    for oid, obj in objects.items():
        for rel in obj.get("relations", []):
            if rel["object"] in objects:
                digraph.add_edge(oid, rel["object"])
                edge_labels[(oid, rel["object"])] = rel["name"]
    pos = nx.spring_layout(digraph, seed=0)
    nx.draw_networkx_nodes(
        digraph, pos, ax=ax, node_color=PALETTE[1], node_size=500
    )
    nx.draw_networkx_labels(
        digraph,
        pos,
        labels=nx.get_node_attributes(digraph, "label"),
        font_size=7,
        ax=ax,
    )
    nx.draw_networkx_edges(
        digraph, pos, ax=ax, edge_color="gray", node_size=500
    )
    nx.draw_networkx_edge_labels(
        digraph, pos, edge_labels=edge_labels, font_size=5, ax=ax
    )
    ax.set_title(f"image {image_id}", fontsize=9)
    ax.axis("off")


def run_balancing(
    args: argparse.Namespace,
    data_dir: Path,
    figures_dir: Path,
    data: Path,
) -> list[Path]:
    """Create Figure A and the entropy table.

    Args:
        args (argparse.Namespace): The parsed arguments.
        data_dir (Path): The GQA directory.
        figures_dir (Path): The figure output directory.
        data (Path): The raw data output directory.

    Returns:
        list[Path]: The written figure files.
    """
    logger.info("Counting answers in the all-questions file (slow).")
    all_overall, all_global, all_local = count_answers(
        question_file(data_dir, args.split, balanced=False)
    )
    bal_overall, bal_global, bal_local = count_answers(
        question_file(data_dir, args.split, balanced=True)
    )
    print_candidates("global", all_global)
    print_candidates("local", all_local)

    before = {f"global:{k}": v for k, v in all_global.items()}
    before |= {f"local:{k}": v for k, v in all_local.items()}
    after = {f"global:{k}": v for k, v in bal_global.items()}
    after |= {f"local:{k}": v for k, v in bal_local.items()}

    # Pick only groups that exist in both files. The balanced file can
    # drop a group entirely, which would break the before/after plot.
    shared_global = {k: v for k, v in all_global.items() if k in bal_global}
    shared_local = {k: v for k, v in all_local.items() if k in bal_local}
    global_groups = args.global_groups or pick_groups(
        shared_global, DEFAULT_GLOBAL_KEYWORDS, 3
    )
    local_groups = args.local_groups or pick_groups(
        shared_local, DEFAULT_LOCAL_KEYWORDS, 3
    )
    logger.info(f"Global groups plotted: {global_groups}")
    logger.info(f"Local groups plotted: {local_groups}")
    groups = [("global", g) for g in global_groups]
    groups += [("local", g) for g in local_groups]

    fig = plot_balancing(before, after, groups, args.split)
    paths = save_figure(fig, figures_dir, "gqa_balancing")

    table = entropy_table(before, after, all_overall, bal_overall)
    table.to_csv(data / "entropy.csv", index=False)
    pooled = table.iloc[0]
    logger.info(
        f"Pooled entropy {pooled.before_bits:.3f} -> "
        f"{pooled.after_bits:.3f} bits ({pooled.change_pct:+.1f}%). "
        f"Paper: +{PAPER_ENTROPY_GAIN:.0f}%."
    )
    for _, row in table[table["name"].str.startswith("MEAN")].iterrows():
        logger.info(f"{row['name']}: {row['change_pct']:+.1f}%")
    plotted = [f"{kind}:{label}" for kind, label in groups]
    (data / "answer_counts.json").write_bytes(
        orjson.dumps(
            {
                "before": {k: dict(before[k]) for k in plotted},
                "after": {k: dict(after[k]) for k in plotted},
            }
        )
    )
    return paths


def run_composition(
    args: argparse.Namespace,
    data_dir: Path,
    figures_dir: Path,
    data: Path,
) -> list[Path]:
    """Create Figure B, the token figure, and the question tables.

    Args:
        args (argparse.Namespace): The parsed arguments.
        data_dir (Path): The GQA directory.
        figures_dir (Path): The figure output directory.
        data (Path): The raw data output directory.

    Returns:
        list[Path]: The written figure files.
    """
    table = build_question_table(
        question_file(data_dir, args.split, balanced=True)
    )
    logger.info(f"Balanced {args.split} questions: {len(table)}")
    table.to_csv(data / "questions_balanced.csv.gz", index=False)

    structural = percent(Counter(table["structural"]), list(PAPER_STRUCTURAL))
    mapped = Counter(table["semantic"].map(lambda s: SEMANTIC_NAMES.get(s, s)))
    semantic = percent(mapped, list(PAPER_SEMANTIC))
    steps_raw = percent(
        Counter(table["steps_raw"].map(bin_steps)), list(PAPER_STEPS)
    )
    steps_ns = percent(
        Counter(table["steps_no_select"].map(bin_steps)), list(PAPER_STEPS)
    )
    use_raw = l1_distance(steps_raw, PAPER_STEPS) <= l1_distance(
        steps_ns, PAPER_STEPS
    )
    steps = steps_raw if use_raw else steps_ns
    steps_label = "all ops" if use_raw else "without select"
    logger.info(f"Steps definition used in the figure: {steps_label}")

    rows = []
    for axis, ours, paper in [
        ("structural", structural, PAPER_STRUCTURAL),
        ("semantic", semantic, PAPER_SEMANTIC),
        ("steps_all_ops", steps_raw, PAPER_STEPS),
        ("steps_no_select", steps_ns, PAPER_STEPS),
    ]:
        for key in paper:
            rows.append(
                {
                    "axis": axis,
                    "category": key,
                    "ours_pct": ours[key],
                    "paper_pct": paper[key],
                    "diff_pct": ours[key] - paper[key],
                }
            )
            logger.info(
                f"{axis:16s} {key:10s} ours {ours[key]:5.1f}  "
                f"paper {paper[key]:3d}"
            )
    pd.DataFrame(rows).to_csv(data / "paper_comparison.csv", index=False)
    other = sorted(set(table["structural"].dropna()) - set(PAPER_STRUCTURAL))
    other += sorted(set(mapped) - set(PAPER_SEMANTIC))
    if other:
        logger.warning(f"Types not in the paper's lists: {other}")

    fig = plot_composition(
        structural,
        semantic,
        steps,
        f"Semantic steps ({steps_label})",
        table["n_words"],
    )
    paths = save_figure(fig, figures_dir, "gqa_composition")

    summary = table[["n_words", "n_tokens"]].describe(
        percentiles=[0.05, 0.5, 0.95]
    )
    summary.to_csv(data / "question_length_summary.csv")
    logger.info(
        f"Words: mean {table.n_words.mean():.2f} std "
        f"{table.n_words.std():.2f} (paper 7.9 +/- 3.1). "
        f"Tokens: mean {table.n_tokens.mean():.2f}."
    )
    paths += save_figure(plot_tokens(table), figures_dir, "gqa_tokens")
    return paths


def run_scene_graphs(
    args: argparse.Namespace,
    data_dir: Path,
    figures_dir: Path,
    data: Path,
) -> list[Path]:
    """Create the scene graph statistics, overlays, and graph drawings.

    Args:
        args (argparse.Namespace): The parsed arguments.
        data_dir (Path): The GQA directory.
        figures_dir (Path): The figure output directory.
        data (Path): The raw data output directory.

    Returns:
        list[Path]: The written figure files.
    """
    graphs = orjson.loads(
        (data_dir / f"{args.split}_sceneGraphs.json").read_bytes()
    )
    logger.info(f"Scene graphs ({args.split}): {len(graphs)} images")
    frame, names = scene_graph_tables(graphs)
    frame.to_csv(data / "scene_graph_stats.csv.gz", index=False)
    for kind, counts in names.items():
        pd.DataFrame(counts.most_common(), columns=["name", "count"]).to_csv(
            data / f"names_{kind}.csv", index=False
        )
    logger.info(
        f"location coverage {frame.location.notna().mean():.1%}, "
        f"weather coverage {frame.weather.notna().mean():.1%}"
    )
    paths = save_figure(
        plot_scene_graph_stats(frame), figures_dir, "scene_graph_stats"
    )
    paths += save_figure(plot_top_names(names), figures_dir, "scene_names")

    chosen = pick_images(graphs, args.num_images, args.seed)
    (data / "sample_images.json").write_bytes(orjson.dumps(chosen))
    images_dir = data_dir / "images"
    cols = 3
    rows = int(np.ceil(len(chosen) / cols))
    for kind in ("overlays", "graphs"):
        fig, axes = plt.subplots(
            rows, cols, figsize=(6 * cols, 5 * rows), squeeze=False
        )
        for ax in axes.ravel():
            ax.axis("off")
        for ax, image_id in zip(axes.ravel(), chosen):
            if kind == "overlays":
                plot_overlay(image_id, graphs[image_id], images_dir, ax)
            else:
                plot_graph(image_id, graphs[image_id], ax)
        fig.tight_layout()
        paths += save_figure(fig, figures_dir, f"scene_graph_{kind}")
    return paths


def main(args: argparse.Namespace) -> None:
    logging.basicConfig(level=args.level, format=args.format)
    random.seed(args.seed)
    np.random.seed(args.seed)
    plt.rcParams.update({"font.size": 11})

    data_dir = Path(args.data_dir) if args.data_dir else resolve_gqa_dir()
    figures_dir = resolve_results_dir(args.experiment, ["figures"])
    data = resolve_results_dir(args.experiment, ["data"])

    run = init_run(
        args,
        job_type="eda",
        name="gqa-figures",
        config={"data_dir": str(data_dir), **create_slurm_config()},
    )

    figure_paths: list[Path] = []
    if not args.skip_balancing:
        figure_paths += run_balancing(args, data_dir, figures_dir, data)
    if not args.skip_questions:
        figure_paths += run_composition(args, data_dir, figures_dir, data)
    if not args.skip_scene_graphs:
        figure_paths += run_scene_graphs(args, data_dir, figures_dir, data)

    if run.disabled:
        logger.info("W&B is disabled; skipping upload.")
        return
    for path in figure_paths:
        if path.suffix == ".png":
            run.log({f"figures/{path.stem}": wandb.Image(str(path))})
    for csv in sorted(data.glob("*.csv")):
        table = wandb.Table(dataframe=pd.read_csv(csv))
        run.log({f"tables/{csv.stem}": table})
    artifact = wandb.Artifact(name=f"gqa-eda-{run.id}", type="eda-results")
    artifact.add_dir(str(data), name="data")
    artifact.add_dir(str(figures_dir), name="figures")
    run.log_artifact(artifact)
    run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="2026-11-17_gqa-eda")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="GQA directory. Defaults to data/gqa in the repo.",
    )
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument(
        "--global-groups",
        nargs="*",
        default=None,
        help="Global group labels for Figure A. Default: auto-pick.",
    )
    parser.add_argument(
        "--local-groups",
        nargs="*",
        default=None,
        help="Local group labels for Figure A. Default: auto-pick.",
    )
    parser.add_argument("--num-images", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-balancing", action="store_true")
    parser.add_argument("--skip-questions", action="store_true")
    parser.add_argument("--skip-scene-graphs", action="store_true")
    parser.add_argument("--level", default="INFO")
    parser.add_argument("--format", default="%(levelname)s: %(message)s")
    parser.add_argument(
        "--wandb-mode",
        default="disabled",
        choices=["disabled", "online", "offline"],
    )
    main(parser.parse_args())
