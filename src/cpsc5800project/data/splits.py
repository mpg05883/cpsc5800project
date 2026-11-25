"""Deterministic stratified image splits and labeled training subsets."""

import math
import random
from collections import defaultdict
from collections.abc import Sequence


def _group_indices(targets: Sequence[int]) -> dict[int, list[int]]:
    """Group original indices by class, without reordering each class."""
    if len(targets) == 0:
        raise ValueError("Cannot stratify an empty dataset.")
    groups: dict[int, list[int]] = defaultdict(list)
    for index, target in enumerate(targets):
        groups[int(target)].append(index)
    return dict(sorted(groups.items()))


def stratified_split_indices(
    targets: Sequence[int], seed: int = 42
) -> dict[str, list[int]]:
    """Partition class indices into 80% train, 10% val, and 10% test.

    A local ``random.Random(seed)`` shuffles each class independently of
    global random state. Within each class, the train and validation counts
    round down; the test split receives the remainder. EuroSAT class counts
    give exact 80/10/10 proportions. Returned indices use original order.
    """
    groups = _group_indices(targets)
    rng = random.Random(seed)
    splits: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for indices in groups.values():
        rng.shuffle(indices)
        train_count = len(indices) * 8 // 10
        val_end = train_count + len(indices) // 10
        splits["train"].extend(indices[:train_count])
        splits["val"].extend(indices[train_count:val_end])
        splits["test"].extend(indices[val_end:])
    return {name: sorted(indices) for name, indices in splits.items()}


def stratified_subset_indices(
    targets: Sequence[int], fraction: float, seed: int = 42
) -> list[int]:
    """Select a labeled fraction of a training pool with class balance.

    Select ``round(len(targets) * fraction)`` images. Allocate class counts
    proportionally using largest remainders, subject to at least one image
    per class. A local seeded shuffle selects each class's images. Returned
    indices refer to the supplied training pool and use original order.

    Raises:
        ValueError: If the pool is empty, the fraction is outside (0, 1], or
            the requested sample count cannot include every present class.
    """
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("The labeled fraction must be finite and in (0, 1].")
    groups = _group_indices(targets)
    sample_count = round(len(targets) * fraction)
    if sample_count < len(groups):
        raise ValueError(
            f"The labeled budget of {sample_count} images cannot include "
            f"all {len(groups)} classes. Increase the labeled fraction."
        )

    quotas = {
        label: len(indices) * fraction for label, indices in groups.items()
    }
    allocated = {
        label: max(1, math.floor(quota)) for label, quota in quotas.items()
    }
    while sum(allocated.values()) < sample_count:
        label = max(
            (
                label
                for label in groups
                if allocated[label] < len(groups[label])
            ),
            key=lambda label: quotas[label] - allocated[label],
        )
        allocated[label] += 1
    while sum(allocated.values()) > sample_count:
        label = max(
            (label for label in groups if allocated[label] > 1),
            key=lambda label: allocated[label] - quotas[label],
        )
        allocated[label] -= 1

    rng = random.Random(seed)
    selected = []
    for label, indices in groups.items():
        rng.shuffle(indices)
        selected.extend(indices[: allocated[label]])
    return sorted(selected)
