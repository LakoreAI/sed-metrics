"""Intersection-based F1 through the Python facade."""

from __future__ import annotations

import pytest

import sedmetrics as sm


def test_intersection_fscore_perfect_detection() -> None:
    references = [(0, 0, 1.0, 2.0)]
    scores = {0: ([0.0, 1.0, 2.0, 3.0], {0: [0.0, 0.9, 0.0]})}
    result = sm.psds.fscore(
        references, scores, recordings={0: 3.0}, threshold=0.5
    )
    assert result["n_true_positive"] == 1
    assert result["n_false_positive"] == 0
    assert result["f1"] == 1.0
    assert result["macro_f1"] == 1.0


def test_intersection_fscore_empty_system_is_zero() -> None:
    references = [(0, 0, 1.0, 2.0)]
    scores = {0: ([0.0, 1.0, 2.0, 3.0], {0: [0.0, 0.1, 0.0]})}
    result = sm.psds.fscore(
        references, scores, recordings={0: 3.0}, threshold=0.5
    )
    assert result["f1"] == 0.0
    assert result["macro_f1"] == 0.0
