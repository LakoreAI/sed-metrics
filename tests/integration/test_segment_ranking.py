"""Segment-based AP and AUROC through the Python facade."""

from __future__ import annotations

import pytest

import sedmetrics as sm


def test_segment_ranking_hand_computed() -> None:
    references = [(0, 0, 0.0, 1.0), (0, 0, 2.5, 3.5)]
    scores = {0: ([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0], {0: [0.1, 0.9, 0.8, 0.1, 0.1, 0.7, 0.6, 0.1]})}
    result = sm.segment.ap_auroc(references, scores, recordings={0: 4.0})
    assert set(result["classes"][0]) == {"average_precision", "auroc"}
    assert 0.0 <= result["classes"][0]["average_precision"] <= 1.0
    assert 0.0 <= result["classes"][0]["auroc"] <= 1.0
    assert result["macro"]["average_precision"] == pytest.approx(
        result["classes"][0]["average_precision"]
    )


def test_segment_ranking_requires_matching_vocabulary() -> None:
    with pytest.raises(ValueError, match="unknown recording"):
        sm.segment.ap_auroc(
            [(9, 0, 0.0, 1.0)],
            {0: ([0.0, 1.0], {0: [0.0]})},
            recordings={0: 1.0},
        )


@pytest.mark.parametrize(
    "event",
    [
        (0, 0, 2.5, 0.5),
        (0, 0, float("nan"), 3.0),
        (0, 0, -5.0, 0.5),
        (0, 0, 2.0, 99.0),
    ],
    ids=["offset-before-onset", "nan-onset", "negative-onset", "past-duration"],
)
def test_segment_ranking_rejects_malformed_events(event) -> None:
    with pytest.raises(sm.ValidationError):
        sm.segment.ap_auroc(
            [(0, 0, 1.0, 2.0), event],
            {0: ([0.0, 1.0, 2.0, 3.0], {0: [0.1, 0.9, 0.2]})},
            recordings={0: 3.0},
        )
