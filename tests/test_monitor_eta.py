from datetime import datetime

import pytest

from harness.monitor.eta import ASSUMED, MEASURED, PRIOR, Band, describe_band, item_band, remaining_band


def test_without_measurements_or_a_prior_the_estimate_is_an_assumption_with_a_wide_band() -> None:
    band = item_band([], prior=None, estimate=60.0)

    assert band == Band(30.0, 120.0, ASSUMED)
    assert band.assumed


def test_a_prior_from_earlier_results_beats_the_rough_estimate() -> None:
    band = item_band([], prior=100.0, estimate=60.0)

    assert band.source == PRIOR
    assert (band.low, band.high) == pytest.approx((75.0, 135.0))


def test_measured_item_times_replace_the_prior_as_the_run_progresses() -> None:
    few = item_band([40.0, 40.0], prior=100.0, estimate=60.0)
    many = item_band([40.0] * 10, prior=100.0, estimate=60.0)

    assert few.source == PRIOR
    assert 40.0 < (few.low + few.high) / 2 < 100.0
    assert many == Band(pytest.approx(34.0), pytest.approx(46.0), MEASURED)  # type: ignore[arg-type]


def test_the_running_item_counts_against_the_remaining_time() -> None:
    per_item = Band(10.0, 20.0, MEASURED)

    assert remaining_band(per_item, 3, running_elapsed=None) == Band(30.0, 60.0, MEASURED)
    assert remaining_band(per_item, 3, running_elapsed=5.0) == Band(25.0, 55.0, MEASURED)
    assert remaining_band(per_item, 0, running_elapsed=5.0).high == 0


def test_adding_bands_keeps_the_weakest_source() -> None:
    assert (Band(1, 2, MEASURED) + Band(1, 2, ASSUMED)).source == ASSUMED


def test_the_band_reads_as_a_duration_and_a_finish_window() -> None:
    now = datetime(2026, 12, 8, 23, 0)

    text = describe_band(Band(3 * 3600 + 600, 4 * 3600 + 2400, MEASURED), now)

    assert text == "3 h 10 min – 4 h 40 min, done tomorrow between 02:10 and 03:40"


def test_an_assumed_band_says_so() -> None:
    text = describe_band(Band(600, 2400, ASSUMED), datetime(2026, 12, 8, 10, 0))

    assert text == "10 min – 40 min, done today between 10:10 and 10:40 (partly assumed: some of it has nothing measured yet)"


def test_a_band_spanning_midnight_names_both_days() -> None:
    text = describe_band(Band(1800, 7200, MEASURED), datetime(2026, 12, 8, 23, 0))

    assert text.endswith("done between today 23:30 and tomorrow 01:00")


def test_a_single_measurement_is_enough_to_stop_calling_it_an_assumption() -> None:
    band = item_band([50.0], prior=None, estimate=60.0)

    assert band.source == MEASURED
    assert not band.assumed
