"""Paired bootstrap confidence intervals over recordings.

See ``docs/metrics/bootstrap.md`` for the specification.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

from ._native import bootstrap_event_f1, bootstrap_psds, bootstrap_segment_f1
from ._tracks import ScoreTracks, score_tracks

__all__ = ["BootstrapResult", "Interval", "event_f1", "psds", "segment_f1"]


@dataclass(frozen=True)
class Interval:
    """Value on all recordings with its percentile interval.

    ``None`` stands for an undefined value, or for an interval without any valid
    draw.
    """

    estimate: float | None
    low: float | None
    high: float | None

    def to_dict(self) -> dict[str, float | None]:
        return {"estimate": self.estimate, "low": self.low, "high": self.high}


@dataclass(frozen=True)
class Difference(Interval):
    """Interval of a paired difference.

    ``fraction_positive`` is the share of valid draws in which the difference is
    above zero. It is not a p-value.
    """

    fraction_positive: float | None

    def to_dict(self) -> dict[str, float | None]:
        return {**super().to_dict(), "fraction_positive": self.fraction_positive}


@dataclass(frozen=True)
class BootstrapResult:
    """Estimates and draws of every system.

    Attributes
    ----------
    systems:
        ``{name: Interval}`` in input order.
    n_valid:
        Draws on which every system has a defined value. Only these are used,
        for all systems, so every comparison stays paired.
    draws:
        ``{name: values}`` on the valid draws, aligned between systems.
    config:
        Statistic, metric options, number of draws, seed, confidence level and
        number of resampled groups.
    """

    systems: Mapping[str, Interval]
    n_valid: int
    draws: Mapping[str, tuple[float, ...]] = field(repr=False)
    config: Mapping[str, Any]

    def difference(self, system: str, baseline: str) -> Difference:
        """``system`` minus ``baseline``, paired by draw."""
        values = [a - b for a, b in zip(self.draws[system], self.draws[baseline], strict=True)]
        left, right = self.systems[system].estimate, self.systems[baseline].estimate
        low, high = _percentile_interval(values, self.config["confidence"])
        return Difference(
            None if left is None or right is None else left - right,
            low,
            high,
            sum(value > 0 for value in values) / len(values) if values else None,
        )

    def to_dict(self) -> dict[str, Any]:
        """Intervals without the draws; differences are later minus earlier systems."""
        return {
            "systems": {name: interval.to_dict() for name, interval in self.systems.items()},
            "differences": [
                {"system": system, "baseline": baseline,
                 **self.difference(system, baseline).to_dict()}
                for baseline, system in combinations(self.systems, 2)
            ],
            "n_valid": self.n_valid,
            "config": dict(self.config),
            "specification": "bootstrap/1",
        }


def _percentile_interval(
    values: Iterable[float], confidence: float
) -> tuple[float | None, float | None]:
    """Equal-tailed interval, interpolating linearly between order statistics."""
    ordered = sorted(values)
    if not ordered:
        return None, None

    def quantile(q: float) -> float:
        position = q * (len(ordered) - 1)
        below = int(position)
        above = min(below + 1, len(ordered) - 1)
        return ordered[below] + (ordered[above] - ordered[below]) * (position - below)

    tail = (1.0 - confidence) / 2.0
    return quantile(tail), quantile(1.0 - tail)


def _group_numbers(recordings: Mapping[int, float], groups: Mapping[int, Any] | None) -> list[int]:
    """Resampling unit of each recording, by ascending recording id."""
    if groups is None:
        numbers = list(range(len(recordings)))
    else:
        if set(groups) != set(recordings):
            raise ValueError("groups must name exactly the evaluated recordings")
        seen: dict[Any, int] = {}
        numbers = [seen.setdefault(groups[key], len(seen)) for key in sorted(recordings)]
    if len(set(numbers)) < 2:
        raise ValueError("the bootstrap needs at least two recordings or groups")
    return numbers


def _run(
    native: Callable[..., tuple[list[float | None], list[list[float | None]]]],
    references: Iterable[Any],
    systems: Mapping[str, Any],
    recordings: Mapping[int, float],
    groups: Mapping[int, Any] | None,
    draws: int,
    seed: int,
    confidence: float,
    metric: str,
    options: Mapping[str, Any],
) -> BootstrapResult:
    if not systems:
        raise ValueError("at least one system is required")
    if draws < 1:
        raise ValueError("draws must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    numbers = _group_numbers(recordings, groups)
    estimates, rows = native(
        list(systems.values()),
        references,
        dict(recordings),
        numbers,
        draws,
        seed,
        **options,
    )
    valid = [row for row in rows if None not in row]
    columns = {
        name: tuple(row[index] for row in valid) for index, name in enumerate(systems)
    }
    return BootstrapResult(
        systems={
            name: Interval(estimate, *_percentile_interval(columns[name], confidence))
            for name, estimate in zip(systems, estimates, strict=True)
        },
        n_valid=len(valid),
        draws=columns,
        config={
            "metric": metric,
            **options,
            "draws": draws,
            "seed": seed,
            "confidence": confidence,
            "n_groups": len(set(numbers)),
        },
    )


def psds(
    references: Iterable[Any],
    systems: Mapping[str, ScoreTracks],
    *,
    recordings: Mapping[int, float],
    groups: Mapping[int, Any] | None = None,
    draws: int = 1000,
    seed: int = 0,
    confidence: float = 0.95,
    dtc_threshold: float = 0.7,
    gtc_threshold: float = 0.7,
    cttc_threshold: float | None = None,
    alpha_ct: float = 0.0,
    alpha_st: float = 1.0,
    max_efpr: float = 100.0,
    time_decimals: int = 6,
    unit: str = "hour",
) -> BootstrapResult:
    """Bootstrap PSDS of one or more systems over recordings.

    Every draw picks recordings with replacement and evaluates all systems on
    the same picks. A draw in which some class has no reference event has no
    PSDS and is left out; ``n_valid`` counts the others.

    Parameters
    ----------
    references:
        Reference events, as in :func:`sedmetrics.psds.psds`.
    systems:
        ``{system_name: scores}`` with score tracks as in
        :func:`sedmetrics.psds.psds`.
    recordings:
        ``{recording_id: duration_seconds}``.
    groups:
        Optional ``{recording_id: group}``. Recordings of a group, such as clips
        cut from one source file, are drawn together.
    draws, seed, confidence:
        Number of draws, their seed and the level of the percentile interval.
    dtc_threshold, ..., unit:
        PSDS options; ``**sedmetrics.psds.PSDS2`` selects PSDS2.
    """
    return _run(
        bootstrap_psds,
        references,
        {name: score_tracks(scores) for name, scores in systems.items()},
        recordings,
        groups,
        draws,
        seed,
        confidence,
        "psds",
        {
            "dtc_threshold": dtc_threshold,
            "gtc_threshold": gtc_threshold,
            "cttc_threshold": cttc_threshold,
            "alpha_ct": alpha_ct,
            "alpha_st": alpha_st,
            "max_efpr": max_efpr,
            "time_decimals": time_decimals,
            "unit": unit,
        },
    )


def event_f1(
    references: Iterable[Any],
    systems: Mapping[str, Iterable[Any]],
    *,
    recordings: Mapping[int, float],
    statistic: str = "f1",
    groups: Mapping[int, Any] | None = None,
    draws: int = 1000,
    seed: int = 0,
    confidence: float = 0.95,
    onset_collar: float = 0.2,
    offset_collar: float = 0.2,
    offset_ratio: float = 0.2,
    evaluate_offset: bool = True,
    time_tolerance: float = 0.0,
    average: str = "micro",
) -> BootstrapResult:
    """Bootstrap an event metric of one or more systems over recordings.

    ``systems`` maps names to predicted events. ``statistic`` is ``"f1"``,
    ``"precision"``, ``"recall"`` or ``"error_rate"``. The remaining options are
    those of :func:`psds` and :func:`sedmetrics.event.f1`. ``recordings`` is
    required, so that recordings without events are drawn too.
    """
    return _run(
        bootstrap_event_f1,
        references,
        systems,
        recordings,
        groups,
        draws,
        seed,
        confidence,
        "event_f1",
        {
            "statistic": statistic,
            "onset_collar": onset_collar,
            "offset_collar": offset_collar,
            "offset_ratio": offset_ratio,
            "evaluate_offset": evaluate_offset,
            "time_tolerance": time_tolerance,
            "average": average,
        },
    )


def segment_f1(
    references: Iterable[Any],
    systems: Mapping[str, Iterable[Any]],
    *,
    recordings: Mapping[int, float],
    statistic: str = "f1",
    groups: Mapping[int, Any] | None = None,
    draws: int = 1000,
    seed: int = 0,
    confidence: float = 0.95,
    segment_length: float = 1.0,
    time_tolerance: float = 0.0,
    average: str = "micro",
) -> BootstrapResult:
    """Bootstrap a segment metric of one or more systems over recordings.

    The options are those of :func:`event_f1` and :func:`sedmetrics.segment.f1`.
    """
    return _run(
        bootstrap_segment_f1,
        references,
        systems,
        recordings,
        groups,
        draws,
        seed,
        confidence,
        "segment_f1",
        {
            "statistic": statistic,
            "segment_length": segment_length,
            "time_tolerance": time_tolerance,
            "average": average,
        },
    )
