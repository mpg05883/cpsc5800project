"""Tests for stratified partitions and scarce-label training subsets."""

import random
from collections import Counter

import pytest

from cpsc5800project.data.splits import (
    stratified_split_indices,
    stratified_subset_indices,
)


@pytest.fixture
def eurosat_targets():
    counts = [3000, 3000, 3000, 2500, 2500, 2000, 2500, 3000, 2500, 3000]
    return [label for label, count in enumerate(counts) for _ in range(count)]


def test_eurosat_splits_preserve_class_counts_and_cover_all(eurosat_targets):
    splits = stratified_split_indices(eurosat_targets)
    assert {name: len(indices) for name, indices in splits.items()} == {
        "train": 21600,
        "val": 2700,
        "test": 2700,
    }
    original_counts = Counter(eurosat_targets)
    for name, indices in splits.items():
        numerator = 8 if name == "train" else 1
        assert Counter(eurosat_targets[i] for i in indices) == {
            label: count * numerator // 10
            for label, count in original_counts.items()
        }
        assert indices == sorted(indices)
    sets = [set(indices) for indices in splits.values()]
    assert sets[0].isdisjoint(sets[1])
    assert sets[0].isdisjoint(sets[2])
    assert sets[1].isdisjoint(sets[2])
    assert set.union(*sets) == set(range(27000))


def test_splits_are_reproducible_and_ignore_global_random_state():
    targets = [label for label in range(3) for _ in range(20)]
    first = stratified_split_indices(targets, seed=42)
    random.seed(7)
    random.random()
    assert stratified_split_indices(targets, seed=42) == first
    assert stratified_split_indices(targets, seed=43) != first


def test_split_rounding_keeps_the_remainder_in_test():
    splits = stratified_split_indices([0] * 11 + [1] * 11)
    assert {name: len(indices) for name, indices in splits.items()} == {
        "train": 16,
        "val": 2,
        "test": 4,
    }


@pytest.mark.parametrize("fraction,expected", [(0.01, 216), (0.1, 2160)])
def test_eurosat_labeled_subsets_use_training_pool_only(
    eurosat_targets, fraction, expected
):
    train = stratified_split_indices(eurosat_targets)["train"]
    train_targets = [eurosat_targets[index] for index in train]
    selected = stratified_subset_indices(train_targets, fraction)
    assert len(selected) == expected
    assert len(set(selected)) == expected
    assert selected == sorted(selected)
    assert set(selected) <= set(range(len(train)))
    assert Counter(train_targets[i] for i in selected) == {
        label: round(count * fraction)
        for label, count in Counter(train_targets).items()
    }


def test_eurosat_one_percent_is_inside_ten_percent(eurosat_targets):
    train = stratified_split_indices(eurosat_targets)["train"]
    targets = [eurosat_targets[index] for index in train]
    small = stratified_subset_indices(targets, 0.01)
    large = stratified_subset_indices(targets, 0.1)
    assert set(small) <= set(large)


def test_labeled_subset_is_reproducible_and_changes_with_seed():
    targets = [label for label in range(3) for _ in range(100)]
    first = stratified_subset_indices(targets, 0.1, seed=42)
    assert stratified_subset_indices(targets, 0.1, seed=42) == first
    assert stratified_subset_indices(targets, 0.1, seed=43) != first


def test_labeled_budget_uses_largest_remainders():
    targets = [0] * 23 + [1] * 15 + [2] * 12
    selected = stratified_subset_indices(targets, 0.1)
    assert len(selected) == 5
    counts = Counter(targets[index] for index in selected)
    assert counts == {0: 2, 1: 2, 2: 1}


def test_tiny_class_remains_present_when_budget_allows():
    targets = [0] * 98 + [1, 2]
    selected = stratified_subset_indices(targets, 0.03)
    counts = Counter(targets[index] for index in selected)
    assert counts == {0: 1, 1: 1, 2: 1}


def test_full_fraction_returns_every_training_index():
    targets = [0] * 15 + [1] * 7
    assert stratified_subset_indices(targets, 1.0) == list(range(22))


@pytest.mark.parametrize(
    "fraction", [0, -0.1, 1.1, float("inf"), float("nan")]
)
def test_invalid_labeled_fraction_raises(fraction):
    with pytest.raises(ValueError, match="finite and in"):
        stratified_subset_indices([0] * 10, fraction)


def test_labeled_budget_smaller_than_class_count_raises():
    with pytest.raises(ValueError, match="cannot include all 3 classes"):
        stratified_subset_indices([0] * 10 + [1] * 10 + [2] * 10, 0.01)


def test_empty_pools_raise():
    with pytest.raises(ValueError, match="empty dataset"):
        stratified_split_indices([])
    with pytest.raises(ValueError, match="empty dataset"):
        stratified_subset_indices([], 0.1)
