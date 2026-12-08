"""Which problems of a Benchmark's split a run asks: the full split, a Subset or a range."""

import random

# Fixed for good: changing it changes every subset, and old results could no longer be compared.
SUBSET_SEED = 20261116


def subset_indices(total: int, size: int) -> list[int]:
    """A fixed, reproducible subset of ``size`` problems out of ``total``, in index order.

    The split is shuffled once with a fixed seed and the first ``size``
    problems are taken, so every machine gets the same subset, and a smaller
    subset is always part of a larger one.
    """
    if not 0 < size <= total:
        raise ValueError(f"A subset needs between 1 and {total} problems, not {size}")
    order = list(range(total))
    random.Random(SUBSET_SEED).shuffle(order)
    return sorted(order[:size])


def select_problems(
    total: int, *, subset: int | None = None, start: int | None = None, count: int | None = None
) -> tuple[list[int], str]:
    """The problem indices to run and a label naming the selection for the result file.

    No options: the full split. ``subset``: a fixed subset of that size.
    ``start``/``count``: a contiguous range (``count`` defaults to the rest).
    """
    if subset is not None:
        if start is not None or count is not None:
            raise ValueError("Pick either a subset or a range (start/count), not both")
        return subset_indices(total, subset), f"subset-{subset}"
    if start is None and count is None:
        return list(range(total)), "full-split"
    first = start or 0
    end = total if count is None else min(first + count, total)
    if not 0 <= first < end:
        raise ValueError(f"No problems to run: the range starts at {first} in a {total}-problem split")
    return list(range(first, end)), f"range-{first}-{end - 1}"
