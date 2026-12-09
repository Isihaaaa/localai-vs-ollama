"""The remaining-time band of a Measurement session.

Per Run configuration, the time of one Work item is estimated from, in order of trust:

1. the item times measured in this session,
2. a prior from this machine's earlier results with the same settings (``prior_key``),
3. the kind of work's rough estimate from the Run plan, an assumption with no measurement behind it.

Measured times replace the prior gradually: after ``FULL_TRUST_ITEMS`` items only they count.
The band is wider the less is known.
"""

import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

FULL_TRUST_ITEMS = 10

# (low, high) factors around the per-item estimate.
MEASURED_SPREAD = (0.85, 1.15)
PRIOR_SPREAD = (0.75, 1.35)
ASSUMED_SPREAD = (0.5, 2.0)

MEASURED = "measured"
PRIOR = "prior"
ASSUMED = "assumed"


@dataclass(frozen=True)
class Band:
    low: float
    high: float
    source: str
    """``measured``, ``prior`` or ``assumed``: what the estimate mostly rests on."""

    @property
    def assumed(self) -> bool:
        return self.source == ASSUMED

    def __add__(self, other: "Band") -> "Band":
        worst = max((self.source, other.source), key=[MEASURED, PRIOR, ASSUMED].index)
        return Band(self.low + other.low, self.high + other.high, worst)

    def scaled(self, items: float) -> "Band":
        return Band(self.low * items, self.high * items, self.source)


ZERO = Band(0.0, 0.0, MEASURED)


def item_band(measured: Sequence[float], prior: float | None, estimate: float) -> Band:
    """How long one more Work item of a Run configuration will take."""
    base, spread, source = (prior, PRIOR_SPREAD, PRIOR) if prior is not None else (estimate, ASSUMED_SPREAD, ASSUMED)
    weight = min(1.0, len(measured) / FULL_TRUST_ITEMS)
    if weight == 0:
        return Band(base * spread[0], base * spread[1], source)
    centre = weight * statistics.fmean(measured) + (1 - weight) * base
    low = weight * MEASURED_SPREAD[0] + (1 - weight) * spread[0]
    high = weight * MEASURED_SPREAD[1] + (1 - weight) * spread[1]
    # Any measurement means it is no longer only an assumption; a prior keeps the lead until half-trusted.
    return Band(centre * low, centre * high, PRIOR if source == PRIOR and weight < 0.5 else MEASURED)


def remaining_band(per_item: Band, remaining_items: int, running_elapsed: float | None) -> Band:
    """The rest of a Run configuration: its remaining items, less what the running one has done."""
    if remaining_items <= 0:
        return ZERO
    band = per_item.scaled(remaining_items)
    if running_elapsed:
        band = Band(
            max(0.0, band.low - min(running_elapsed, per_item.low)),
            max(0.0, band.high - min(running_elapsed, per_item.high)),
            band.source,
        )
    return band


def format_duration(seconds: float) -> str:
    """``3 h 10 min``, ``12 min``, ``40 s``."""
    seconds = max(0, round(seconds))
    if seconds < 60:
        return f"{seconds} s"
    minutes = round(seconds / 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min" if hours else f"{minutes} min"


def _day(moment: datetime, now: datetime) -> str:
    days = (moment.date() - now.date()).days
    if days == 0:
        return "today"
    if days == 1:
        return "tomorrow"
    return moment.strftime("%a %d %b")


def describe_band(band: Band, now: datetime) -> str:
    """``3 h 10 min – 4 h 40 min, done tomorrow between 05:20 and 06:50``, in ``now``'s time zone."""
    if band.high <= 0:
        return "done"
    early, late = now + timedelta(seconds=band.low), now + timedelta(seconds=band.high)
    duration = f"{format_duration(band.low)} – {format_duration(band.high)}"
    if _day(early, now) == _day(late, now):
        finish = f"done {_day(early, now)} between {early:%H:%M} and {late:%H:%M}"
    else:
        finish = f"done between {_day(early, now)} {early:%H:%M} and {_day(late, now)} {late:%H:%M}"
    suffix = " (partly assumed: some of it has nothing measured yet)" if band.assumed else ""
    return f"{duration}, {finish}{suffix}"
