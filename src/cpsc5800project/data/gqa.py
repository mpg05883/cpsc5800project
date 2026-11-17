"""Loaders and helpers for the GQA dataset."""

import math
import random
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import orjson
from nltk.tokenize import TreebankWordTokenizer

from cpsc5800project.utils.path import resolve_gqa_scene_graphs_file

_TOKENIZER = TreebankWordTokenizer()


def iter_questions(
    paths: list[Path],
    sample_size: int | None = None,
    seed: int = 0,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Iterate over the questions in GQA question files.

    Each file is one JSON object that maps a question ID to a question
    entry. The files are parsed one at a time with `orjson`, so the peak
    memory is one file (one shard for the train all-questions set).

    Args:
        paths (list[Path]): The question files to read, in order.
        sample_size (int | None): If set, yield a uniform random sample of
            this many questions across all files (reservoir sampling).
            If None, yield every question. Defaults to None.
        seed (int): The seed of the sampler. Defaults to 0.

    Yields:
        tuple[str, dict[str, Any]]: The question ID and the question entry.
    """
    if sample_size is None:
        for path in paths:
            yield from orjson.loads(path.read_bytes()).items()
        return

    rng = random.Random(seed)
    reservoir: list[tuple[str, dict[str, Any]]] = []
    seen = 0
    for path in paths:
        for item in orjson.loads(path.read_bytes()).items():
            seen += 1
            if len(reservoir) < sample_size:
                reservoir.append(item)
            else:
                j = rng.randrange(seen)
                if j < sample_size:
                    reservoir[j] = item
    yield from reservoir


def load_scene_graphs(split: str) -> dict[str, dict[str, Any]]:
    """Load the scene graphs of a split.

    Args:
        split (str): The split name. Must be "train" or "val".

    Returns:
        dict[str, dict[str, Any]]: A map from image ID to scene graph.
    """
    path = resolve_gqa_scene_graphs_file(split)
    return orjson.loads(path.read_bytes())


def get_group_labels(entry: dict[str, Any]) -> tuple[str | None, str | None]:
    """Get the global and local group labels of a question.

    The release docs show a single `group` field, but the paper's files
    use `groups` with `global` and `local` keys. This function reads
    `groups` and returns None for a missing label.

    Args:
        entry (dict[str, Any]): A question entry.

    Returns:
        tuple[str | None, str | None]: The global and local labels.
    """
    groups = entry.get("groups")
    if not isinstance(groups, dict):
        return None, None
    return groups.get("global"), groups.get("local")


def count_program_steps(
    semantic: list[dict[str, Any]], exclude_select: bool = False
) -> int:
    """Count the steps of a question's functional program.

    Args:
        semantic (list[dict[str, Any]]): The `semantic` field of a
            question: a list of operations.
        exclude_select (bool): If True, do not count `select` operations.
            Defaults to False.

    Returns:
        int: The number of steps.
    """
    if exclude_select:
        return sum(1 for op in semantic if op.get("operation") != "select")
    return len(semantic)


def tokenize_question(text: str) -> list[str]:
    """Split a question into tokens with the nltk Treebank tokenizer.

    This tokenizer needs no downloaded nltk data. Punctuation such as "?"
    is its own token.

    Args:
        text (str): The question text.

    Returns:
        list[str]: The tokens.
    """
    return _TOKENIZER.tokenize(text)


def answer_entropy(counts: Counter[str]) -> float:
    """Compute the Shannon entropy of an answer distribution.

    Args:
        counts (Counter[str]): The number of questions for each answer.

    Returns:
        float: The entropy in bits. It is 0.0 for an empty counter.
    """
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return -sum(
        (c / total) * math.log2(c / total) for c in counts.values() if c
    )
