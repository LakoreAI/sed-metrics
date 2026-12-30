"""Datasets built from one list of events per recording."""

from __future__ import annotations

import pytest

import sedmetrics as sm


def test_vocabulary_ids_and_predicted_only_labels() -> None:
    dataset = sm.Dataset.from_recordings(
        [[{"onset": 1.0, "offset": 2.0, "label": "dog"}], []],
        [10.0, 5.0],
        labels=["car"],
    )
    assert dict(dataset.class_names) == {0: "car", 1: "dog"}
    assert dataset.references == ((0, 1, 1.0, 2.0),)
    assert dict(dataset.durations) == {0: 10.0, 1: 5.0}
    assert dataset.event_f1([(1, "car", 0.0, 1.0)]).n_insertions == 1


def test_recording_counts_must_agree() -> None:
    with pytest.raises(ValueError, match="one item per recording"):
        sm.Dataset.from_recordings([[]], [1.0, 2.0])
