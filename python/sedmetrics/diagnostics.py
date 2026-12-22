"""What went wrong with each reference and each prediction.

See ``docs/metrics/diagnostics.md`` for the specification.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from math import inf, isfinite
from statistics import mean
from typing import Any

from ._native import event_errors as _event_errors
from .dataset import _unpack

__all__ = ["PREDICTION_OUTCOMES", "REFERENCE_OUTCOMES", "event_errors"]

REFERENCE_OUTCOMES = (
    "correct", "boundary", "fragmented", "merged", "tangled", "covered", "confused", "missed",
)
PREDICTION_OUTCOMES = (
    "correct", "boundary", "fragment", "merge", "tangled", "duplicate", "confused", "false_alarm",
)


def event_errors(
    references: Iterable[Any],
    predictions: Iterable[Any],
    *,
    recordings: Mapping[int, float] | None = None,
    onset_collar: float = 0.2,
    offset_collar: float = 0.2,
    offset_ratio: float = 0.2,
    evaluate_offset: bool = True,
    time_tolerance: float = 0.0,
    confusion_iou: float = 0.5,
    duration_edges: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Give every reference and every prediction exactly one outcome.

    Correct events are those of :func:`sedmetrics.event.f1` with the same
    collars. The others are explained by their overlap with unmatched events of
    the same class, then by a match with another class, and are missed or false
    alarms otherwise.

    Parameters
    ----------
    references, predictions, recordings:
        As in :func:`sedmetrics.event.f1`.
    onset_collar, offset_collar, offset_ratio, evaluate_offset, time_tolerance:
        Collars, as in :func:`sedmetrics.event.f1`.
    confusion_iou:
        Smallest intersection over union at which events of different classes
        count as confused.
    duration_edges:
        Optional increasing durations in seconds. The counts are then also given
        for events shorter than the first edge, between consecutive edges, and
        from the last edge on.

    Returns
    -------
    dict
        ``references`` and ``predictions`` count the outcomes, ``classes`` does
        so per class and ``durations`` per duration range. ``confusions`` lists
        reference class, predicted class and count. ``boundary_errors`` holds
        the mean signed onset and offset errors, prediction minus reference, of
        the ``boundary`` pairs. ``reference_outcomes``, ``prediction_outcomes``
        and the ``*_pairs`` follow the input order.
    """
    edges = [] if duration_edges is None else [float(edge) for edge in duration_edges]
    if any(not isfinite(edge) or edge <= 0 for edge in edges) or any(
        a >= b for a, b in zip(edges, edges[1:])
    ):
        raise ValueError("duration_edges must be positive, finite and increasing")
    refs = [_unpack(event, index) for index, event in enumerate(references)]
    preds = [_unpack(event, index) for index, event in enumerate(predictions)]
    native = _event_errors(
        refs, preds, onset_collar, offset_collar, offset_ratio, evaluate_offset, time_tolerance,
        confusion_iou, None if recordings is None else dict(recordings),
    )
    ref_outcomes, pred_outcomes = native["reference_outcomes"], native["prediction_outcomes"]

    def counts(keep) -> dict[str, dict[str, int]]:
        found = Counter(o for event, o in zip(refs, ref_outcomes, strict=True) if keep(event))
        made = Counter(o for event, o in zip(preds, pred_outcomes, strict=True) if keep(event))
        return {
            "references": {name: found[name] for name in REFERENCE_OUTCOMES},
            "predictions": {name: made[name] for name in PREDICTION_OUTCOMES},
        }

    classes = sorted({event[1] for event in refs} | {event[1] for event in preds})
    result: dict[str, Any] = {
        **counts(lambda _: True),
        "classes": {
            class_id: counts(lambda event, class_id=class_id: event[1] == class_id)
            for class_id in classes
        },
    }
    if duration_edges is not None:
        limits = [0.0, *edges, inf]
        result["durations"] = [
            {
                "low": limits[index],
                "high": None if limits[index + 1] == inf else limits[index + 1],
                **counts(
                    lambda event, index=index: bisect_right(edges, event[3] - event[2]) == index
                ),
            }
            for index in range(len(limits) - 1)
        ]
    confusions = Counter((refs[i][1], preds[j][1]) for i, j in native["confused_pairs"])
    result["confusions"] = [
        {"reference_class": pair[0], "predicted_class": pair[1], "count": count}
        for pair, count in sorted(confusions.items(), key=lambda item: (-item[1], item[0]))
    ]
    pairs = native["boundary_pairs"]
    result["boundary_errors"] = {
        "mean_onset_error": mean(preds[j][2] - refs[i][2] for i, j in pairs) if pairs else None,
        "mean_offset_error": mean(preds[j][3] - refs[i][3] for i, j in pairs) if pairs else None,
    }
    return {
        **result,
        **native,
        "config": {
            "onset_collar": onset_collar,
            "offset_collar": offset_collar,
            "offset_ratio": offset_ratio,
            "evaluate_offset": evaluate_offset,
            "time_tolerance": time_tolerance,
            "confusion_iou": confusion_iou,
        },
        "specification": "event_errors/1",
    }
