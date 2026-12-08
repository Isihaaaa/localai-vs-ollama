import pytest

from harness.selection import select_problems, subset_indices


def test_a_subset_is_the_same_on_every_machine_and_spread_over_the_split() -> None:
    subset = subset_indices(total=1319, size=100)

    assert subset == subset_indices(total=1319, size=100)
    assert subset == sorted(set(subset)) and len(subset) == 100
    assert subset != list(range(100))  # not just the first problems
    assert all(0 <= i < 1319 for i in subset)


def test_a_smaller_subset_is_contained_in_a_larger_one() -> None:
    assert set(subset_indices(total=1319, size=50)) <= set(subset_indices(total=1319, size=500))


def test_a_subset_cannot_be_larger_than_the_split() -> None:
    with pytest.raises(ValueError, match="1319"):
        subset_indices(total=1319, size=2000)


def test_without_options_the_full_split_is_selected() -> None:
    assert select_problems(total=1319) == (list(range(1319)), "full-split")


def test_a_subset_is_selected_by_its_size() -> None:
    assert select_problems(total=1319, subset=100) == (subset_indices(1319, 100), "subset-100")


def test_a_range_is_selected_by_start_and_count() -> None:
    assert select_problems(total=1319, start=10, count=3) == ([10, 11, 12], "range-10-12")
    assert select_problems(total=1319, start=1300) == (list(range(1300, 1319)), "range-1300-1318")


def test_a_subset_and_a_range_cannot_be_combined() -> None:
    with pytest.raises(ValueError, match="subset"):
        select_problems(total=1319, subset=100, start=5)
