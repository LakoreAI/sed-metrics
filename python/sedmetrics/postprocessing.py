"""From frame scores to events.

See ``docs/postprocessing.md`` for the specification. Every function takes and
returns score tracks ``{recording: (boundaries, {class: per_frame_scores})}``
with recordings and classes given as ids or names.
"""

from __future__ import annotations

from array import array
from bisect import bisect_left
from collections.abc import Mapping
from typing import Any

from ._native import active_runs, median_filter as _median_filter
from ._tracks import ScoreTracks, float_bytes

__all__ = ["fit_durations", "median_filter", "to_events"]


def _per_class(value: Any, klass: Any, name: str) -> Any:
    """``value`` itself, or its entry for ``klass`` when it is a mapping."""
    if not isinstance(value, Mapping):
        return value
    if klass not in value:
        raise ValueError(f"{name} has no entry for class {klass!r}")
    return value[klass]


def _floats(data: bytes) -> array:
    values = array("d")
    values.frombytes(data)
    return values


def _checked_boundaries(recording: Any, boundaries: Any, columns: Mapping[Any, Any]) -> array:
    edges = _floats(float_bytes(boundaries))
    if any(not a < b for a, b in zip(edges, edges[1:])):
        raise ValueError(f"recording {recording!r}: boundaries must strictly increase")
    if any(len(series) != len(edges) - 1 for series in columns.values()):
        raise ValueError(f"recording {recording!r}: score series length must match frame count")
    return edges


def to_events(
    scores: ScoreTracks, threshold: float | Mapping[Any, float]
) -> list[tuple[Any, Any, float, float]]:
    """Events ``(recording, class, onset, offset)`` at a decision threshold.

    An event is a maximal run of frames whose score is at least ``threshold``,
    which is one number or ``{class: number}``. Events follow the order of
    recordings, classes and time.
    """
    events = []
    for recording, (boundaries, columns) in scores.items():
        edges = _checked_boundaries(recording, boundaries, columns)
        for klass, series in columns.items():
            limit = float(_per_class(threshold, klass, "threshold"))
            events.extend(
                (recording, klass, edges[start], edges[end])
                for start, end in active_runs(float_bytes(series), limit)
            )
    return events


def median_filter(
    scores: ScoreTracks, width: int | Mapping[Any, int]
) -> dict[Any, tuple[Any, dict[Any, array]]]:
    """Score tracks after a centred median over ``width`` frames.

    ``width`` is an odd number of frames, or ``{class: frames}``; 1 changes
    nothing. Past the ends, the nearest frame is repeated. The filter sees
    future frames, so it is not causal, and it counts frames whatever their
    length.
    """
    return {
        recording: (
            boundaries,
            {
                klass: _floats(
                    _median_filter(float_bytes(series), _per_class(width, klass, "width"))
                )
                for klass, series in columns.items()
            },
        )
        for recording, (boundaries, columns) in scores.items()
    }


def fit_durations(
    scores: ScoreTracks, durations: Mapping[Any, float], *, max_gap: float
) -> dict[Any, tuple[array, dict[Any, Any]]]:
    """Make tracks end exactly at their recording duration.

    Models that pad or round to whole frames give tracks a little longer or
    shorter than the recording. Frames past the duration are cut. A track that
    ends at most ``max_gap`` seconds early has its last frame extended; a larger
    gap raises, because the scores there are unknown.
    """
    fitted = {}
    for recording, (boundaries, columns) in scores.items():
        edges = _checked_boundaries(recording, boundaries, columns)
        if recording not in durations:
            raise ValueError(f"no duration for recording {recording!r}")
        duration = float(durations[recording])
        if len(edges) < 2 or edges[0] >= duration:
            raise ValueError(f"recording {recording!r}: no frame before {duration} s")
        if duration - edges[-1] > max_gap:
            raise ValueError(
                f"recording {recording!r}: scores end at {edges[-1]} s, more than "
                f"{max_gap} s before the duration {duration} s"
            )
        frames = min(bisect_left(edges, duration), len(edges) - 1)
        kept = edges[:frames]
        kept.append(duration)
        fitted[recording] = (kept, {klass: series[:frames] for klass, series in columns.items()})
    return fitted
