"""Reproducible evaluation reports.

``evaluate`` runs the requested metrics over a dataset and a prediction list and
returns a JSON-serialisable report: dataset identity, metric configurations,
counts and per-class statistics. ``read_event_table`` reads predictions from a
tab- or comma-separated file and ``read_score_directory`` reads score tracks, so
a run can be evaluated from an artifact.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from . import __version__
from ._tables import read_event_table, read_score_directory
from .dataset import Dataset

__all__ = [
    "EVENT_METRICS",
    "METRICS",
    "evaluate",
    "evaluate_file",
    "read_event_table",
    "read_score_directory",
    "write_report",
]

EVENT_METRICS = ("event_f1", "segment_f1")
METRICS = EVENT_METRICS + ("psds",)

# Specification identifiers describe the implemented contracts; they are not
# claims that upstream protocols have the same versioning scheme.
METRIC_SPECIFICATIONS = {
    "event_f1": "event_f1/1",
    "segment_f1": "segment_f1/1",
    "psds": "psds/1",
}

def evaluate(
    dataset: Dataset,
    predictions: Iterable[Any] | None,
    *,
    scores: Mapping[Any, Any] | None = None,
    metrics: Iterable[str] = EVENT_METRICS,
    event_f1_kwargs: Mapping[str, Any] | None = None,
    segment_f1_kwargs: Mapping[str, Any] | None = None,
    psds_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate ``predictions`` and return a JSON-serialisable report.

    Parameters
    ----------
    dataset:
        Loaded reference data.
    predictions:
        Events using recording and class names or ids; unknown names raise.
        ``None`` when only score-based metrics are requested.
    scores:
        Per-frame score tracks for ``"psds"``, in the form accepted by
        :func:`sedmetrics.psds.psds` (names or ids). Required only for PSDS.
    metrics:
        Subset of ``METRICS``: ``"event_f1"``, ``"segment_f1"`` and ``"psds"``.
    event_f1_kwargs, segment_f1_kwargs, psds_kwargs:
        Extra keyword arguments forwarded to the metric, for example
        ``{"onset_collar": 0.2}``, ``{"segment_length": 0.5}`` or
        ``{"dtc_threshold": 0.7}``.

    Returns
    -------
    dict
        ``{"sedmetrics_version", "dataset", "predictions", "metrics"}`` where
        each metric entry is the metric's ``to_dict()`` output: configuration,
        counts, ratios and per-class statistics. Undefined ratios are ``None``
        and the report is valid JSON with no ``NaN``.
    """
    from . import event, segment

    metrics = list(metrics)
    if predictions is None and set(metrics) & set(EVENT_METRICS):
        raise ValueError(f"{EVENT_METRICS} require predictions")
    encoded = None if predictions is None else dataset.encode(predictions)
    report: dict[str, Any] = {
        "sedmetrics_version": __version__,
        "report_schema_version": 1,
        "dataset": {
            "name": dataset.name,
            "source": dataset.source,
            "n_recordings": dataset.n_recordings,
            "n_events": dataset.n_events,
            "n_classes": dataset.n_classes,
            "class_names": dict(dataset.class_names),
            "recording_names": dict(dataset.recording_names),
        },
        "predictions": {"n_events": None if encoded is None else len(encoded)},
        "metrics": {},
    }

    for name in metrics:
        if name == "event_f1":
            result = event.f1(
                dataset.references,
                encoded,
                recordings=dataset.durations,
                **dict(event_f1_kwargs or {}),
            )
        elif name == "segment_f1":
            result = segment.f1(
                dataset.references,
                encoded,
                recordings=dataset.durations,
                **dict(segment_f1_kwargs or {}),
            )
        elif name == "psds":
            if scores is None:
                raise ValueError("the 'psds' metric requires per-frame scores")
            result = dataset.psds(scores, **dict(psds_kwargs or {}))
        else:
            raise ValueError(f"unknown metric {name!r}; available metrics: {METRICS}")
        report["metrics"][name] = result.to_dict()
        report["metrics"][name]["specification"] = METRIC_SPECIFICATIONS[name]

    return report


def evaluate_file(
    dataset: Dataset,
    predictions_path: str | Path | None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Read predictions from a TSV/CSV file and evaluate them.

    Score-based metrics still need ``scores`` passed explicitly.
    """
    predictions = None if predictions_path is None else read_event_table(predictions_path)
    return evaluate(dataset, predictions, **kwargs)


def write_report(report: Mapping[str, Any], path: str | Path) -> Path:
    """Write a report as JSON (no NaN, deterministic key order)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path
