"""Deterministic subject-level train/validation/test partitions."""

import random
from math import floor
from typing import Sequence


def build_subject_splits(
    subjects: Sequence[str],
    seed: int = 42,
    fractions: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> dict[str, tuple[str, ...]]:
    """Partition subjects without allowing one subject into multiple splits."""
    names = ("train", "validation", "test")
    if len(fractions) != len(names) or any(value <= 0 for value in fractions):
        raise ValueError("Provide positive fractions for train, validation, and test.")
    if not abs(sum(fractions) - 1.0) < 1e-9:
        raise ValueError("Split fractions must sum to 1.")

    unique_subjects = sorted(set(subjects))
    if len(unique_subjects) < len(names):
        raise ValueError("At least three unique subjects are required.")

    exact_counts = [len(unique_subjects) * fraction for fraction in fractions]
    counts = [floor(count) for count in exact_counts]
    remainder = len(unique_subjects) - sum(counts)
    remainder_order = sorted(
        range(len(names)),
        key=lambda index: (exact_counts[index] - counts[index], -index),
        reverse=True,
    )
    for index in remainder_order[:remainder]:
        counts[index] += 1
    if any(count == 0 for count in counts):
        for empty_index in (index for index, count in enumerate(counts) if count == 0):
            donors = [index for index, count in enumerate(counts) if count > 1]
            if not donors:
                raise ValueError("Each split must contain at least one subject.")
            donor_index = max(
                donors,
                key=lambda index: (
                    counts[index] - exact_counts[index],
                    counts[index],
                    -index,
                ),
            )
            counts[donor_index] -= 1
            counts[empty_index] = 1

    shuffled_subjects = unique_subjects[:]
    random.Random(seed).shuffle(shuffled_subjects)
    result: dict[str, tuple[str, ...]] = {}
    offset = 0
    for name, count in zip(names, counts):
        result[name] = tuple(sorted(shuffled_subjects[offset : offset + count]))
        offset += count
    return result
