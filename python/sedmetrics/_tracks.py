"""Conversion of score tracks for the native module."""

from __future__ import annotations

from array import array
from collections.abc import Mapping, Sequence
from typing import Any

ScoreTracks = Mapping[Any, tuple[Sequence[float], Mapping[Any, Sequence[float]]]]
"""``{recording: (boundaries, {class: per_frame_scores})}``."""


def float_bytes(values: Any) -> bytes:
    """One-dimensional numbers as native 64-bit floats.

    NumPy arrays and pandas series are converted as a whole; any other iterable
    is read value by value.
    """
    values = values.to_numpy() if hasattr(values, "to_numpy") else values
    if hasattr(values, "astype") and hasattr(values, "tobytes"):
        if values.ndim != 1:
            raise ValueError(f"expected one-dimensional values, got shape {values.shape}")
        return values.astype("f8").tobytes()
    return array("d", values).tobytes()


def score_tracks(scores: ScoreTracks) -> list[tuple[int, list[int], bytes, list[bytes]]]:
    """Tracks in the layout the native module reads."""
    return [
        (
            recording_id,
            list(columns),
            float_bytes(boundaries),
            [float_bytes(series) for series in columns.values()],
        )
        for recording_id, (boundaries, columns) in scores.items()
    ]
