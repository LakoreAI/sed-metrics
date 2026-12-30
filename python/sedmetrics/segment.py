"""Segment-based (frame-block) evaluation.

See ``docs/metrics/segment_f1.md`` for the specification.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Protocol, Union

from ._native import (
    ClassSegmentMetrics,
    SegmentResult,
    frame_binary,
    partial_auroc,
    segment_f1 as _segment_f1,
    validate_events,
)
from .dataset import _unpack

__all__ = ["ClassSegmentMetrics", "SegmentResult", "ap_auroc", "f1"]


class EventRecord(Protocol):
    """Anything exposing the four event fields as attributes."""

    recording_id: int
    class_id: int
    onset: float
    offset: float


EventInput = Union[Sequence[float], Mapping[str, Any], EventRecord]
"""Accepted event spellings: a 4-item sequence, a mapping or an object."""


def f1(
    references: Iterable[EventInput],
    predictions: Iterable[EventInput],
    *,
    segment_length: float = 1.0,
    time_tolerance: float = 0.0,
    average: str = "micro",
    recordings: Mapping[int, float] | None = None,
) -> SegmentResult:
    """Compute segment-based precision, recall, F1 and S/D/I error counts.

    A segment ``[k * segment_length, (k + 1) * segment_length)`` is active for a
    class when any event of that class overlaps it; segment indices use
    ``floor(onset / length)`` and ``ceil(offset / length)``. Per segment, the
    reference and predicted class sets give TP/FP/FN and the
    substitution/deletion/insertion counts.

    Parameters
    ----------
    references, predictions:
        Iterables of events in the same spellings as :func:`sedmetrics.event.f1`.
    segment_length:
        Segment length in seconds (default 1.0, the DCASE baseline).
    time_tolerance:
        Overlap in seconds up to which an event does not activate a segment, for
        example ``1e-9``. It absorbs rounding when the boundaries are not exact
        in binary; the default 0 compares exactly.
    average:
        ``"micro"`` (pool counts over classes, default) or ``"macro"`` (mean of
        per-class ratios over the classes where the ratio is defined).
    recordings:
        Optional ``{recording_id: duration_seconds}``. When given, a recording
        is evaluated over its full duration; otherwise over the latest event
        offset. Events outside their recording are rejected.

    Returns
    -------
    SegmentResult
        Precision/recall/F1, TP/FP/FN, ``n_substitutions``/``n_deletions``/
        ``n_insertions``, the error rate and its S/D/I decomposition, per-class
        statistics and the configuration used. Undefined ratios are ``None``.

    Notes
    -----
    ``error_rate = (S + D + I) / n_reference`` can exceed 1. A substitution
    produces one S but two class-level errors, so
    ``FP + FN = 2 S + D + I``; that identity is tested.

    Examples
    --------
    >>> import sedmetrics as sm
    >>> result = sm.segment.f1(
    ...     references=[(0, 0, 0.5, 1.5)],
    ...     predictions=[(0, 0, 0.6, 1.6)],
    ... )
    >>> round(result.f1, 6)
    1.0
    """
    return _segment_f1(
        references,
        predictions,
        segment_length=segment_length,
        time_tolerance=time_tolerance,
        average=average,
        recordings=None if recordings is None else dict(recordings),
    )


def ap_auroc(
    references: Iterable[EventInput],
    scores: Mapping[int, tuple[Sequence[float], Mapping[int, Sequence[float]]]],
    *,
    recordings: Mapping[int, float],
    segment_length: float = 1.0,
    max_fpr: float | None = None,
    time_tolerance: float = 0.0,
) -> dict[str, Any]:
    """Segment-based average precision and AUROC from score tracks.

    Each segment is one binary sample per class: it is positive when a reference
    event of that class overlaps it, and its score is the maximum frame score
    over the frames that overlap it. The values are ranked over all segments and
    recordings, per class, pooled over classes (micro) and averaged over classes
    (macro). This follows the segment-based ranking measures of
    ``sed_scores_eval``.

    Parameters
    ----------
    references:
        Events in the same spellings as :func:`sedmetrics.event.f1`.
    scores:
        ``{recording_id: (boundaries, {class_id: per_frame_scores})}``. Frame
        ``i`` covers ``[boundaries[i], boundaries[i+1])``. Every evaluated
        recording needs a track spanning zero to its duration.
    recordings:
        ``{recording_id: duration_seconds}``.
    segment_length:
        Segment length in seconds (default 1.0).
    max_fpr:
        Also report ``partial_auroc``: the area under the ROC curve up to this
        false-positive rate, divided by it. A random ranking scores
        ``max_fpr / 2``.
    time_tolerance:
        As in :func:`f1`; also applied to the overlap of frames and segments.

    Returns
    -------
    dict
        ``classes`` maps class id to ``average_precision`` and ``auroc``;
        ``micro`` pools segments over classes and ``macro`` averages the defined
        class values. Undefined values are ``None``.
    """
    from math import ceil, isfinite

    if not isfinite(segment_length) or segment_length <= 0:
        raise ValueError("segment_length must be finite and positive")
    if not 0 <= time_tolerance < segment_length / 2:
        raise ValueError("time_tolerance must be nonnegative and below half a segment")
    if max_fpr is not None and not 0 < max_fpr <= 1:
        raise ValueError("max_fpr must be in (0, 1]")
    if not recordings or set(scores) != set(recordings):
        raise ValueError("scores must contain exactly one track per recording")

    refs = [_unpack(event, index) for index, event in enumerate(references)]
    if any(recording not in recordings for recording, _, _, _ in refs):
        raise ValueError("reference contains an unknown recording")
    validate_events(refs, dict(recordings))

    grouped: dict[tuple[Any, Any], list[tuple[Any, Any, float, float]]] = {}
    for ref in refs:
        grouped.setdefault((ref[0], ref[1]), []).append(ref)

    vocabulary: set[int] | None = None
    labels_by_class: dict[int, list[bool]] = {}
    scores_by_class: dict[int, list[float]] = {}
    for recording_id, (boundaries, columns) in scores.items():
        classes = set(columns)
        if not classes or (vocabulary is not None and classes != vocabulary):
            raise ValueError("every track must contain the same nonempty class vocabulary")
        vocabulary = classes
        duration = recordings[recording_id]
        if len(boundaries) < 2 or boundaries[0] != 0.0 or boundaries[-1] != duration:
            raise ValueError("boundaries must span zero to the recording duration")
        if any(not isfinite(b) or a >= b for a, b in zip(boundaries, boundaries[1:])):
            raise ValueError("boundaries must strictly increase")
        frame_count = len(boundaries) - 1
        if any(len(series) != frame_count for series in columns.values()):
            raise ValueError("score series length must match frame count")
        segment_count = max(ceil((duration - time_tolerance) / segment_length), 1)
        for class_id, series in columns.items():
            events = grouped.get((recording_id, class_id), [])
            labels: list[bool] = []
            values: list[float] = []
            for segment in range(segment_count):
                start = segment * segment_length
                end = start + segment_length - time_tolerance
                start += time_tolerance
                labels.append(any(onset < end and offset > start for _, _, onset, offset in events))
                first = _bisect_right(boundaries, start) - 1
                last = _bisect_left(boundaries, end) - 1
                if first < 0:
                    first = 0
                if last >= frame_count:
                    last = frame_count - 1
                values.append(max(series[first:last + 1]) if first <= last else 0.0)
            labels_by_class.setdefault(class_id, []).extend(labels)
            scores_by_class.setdefault(class_id, []).extend(values)

    if vocabulary is None:
        raise ValueError("scores must not be empty")
    if any(class_id not in vocabulary for _, class_id, _, _ in refs):
        raise ValueError("reference contains a class absent from the score vocabulary")

    names = ["average_precision", "auroc"]
    if max_fpr is not None:
        names.append("partial_auroc")

    def ranking(labels: list[bool], values: list[float]) -> dict[str, float | None]:
        result = frame_binary(labels, values, [1.0] * len(labels), 0.5)
        if max_fpr is not None:
            result["partial_auroc"] = partial_auroc(labels, values, max_fpr)
        return {name: result[name] for name in names}

    classes = {
        class_id: ranking(labels_by_class[class_id], scores_by_class[class_id])
        for class_id in sorted(vocabulary)
    }
    labels = [value for class_id in sorted(vocabulary) for value in labels_by_class[class_id]]
    values = [value for class_id in sorted(vocabulary) for value in scores_by_class[class_id]]
    macro = {}
    for name in names:
        defined = [result[name] for result in classes.values() if result[name] is not None]
        macro[name] = sum(defined) / len(defined) if defined else None
    return {
        "classes": classes,
        "micro": ranking(labels, values),
        "macro": macro,
        "segment_length": segment_length,
        "max_fpr": max_fpr,
        "time_tolerance": time_tolerance,
        "specification": "segment_ranking/1",
    }


def _bisect_left(values: Sequence[float], target: float) -> int:
    """Index of the first value >= target."""
    low, high = 0, len(values)
    while low < high:
        middle = (low + high) // 2
        if values[middle] < target:
            low = middle + 1
        else:
            high = middle
    return low


def _bisect_right(values: Sequence[float], target: float) -> int:
    """Index of the first value > target."""
    low, high = 0, len(values)
    while low < high:
        middle = (low + high) // 2
        if values[middle] <= target:
            low = middle + 1
        else:
            high = middle
    return low
