"""Segment-based AP and AUROC parity against `sed_scores_eval` 0.0.4."""

from __future__ import annotations

import pytest

sed_scores_eval = pytest.importorskip(
    "sed_scores_eval.segment_based",
    reason="install sedmetrics[parity] in an environment with a working SciPy",
    exc_type=ImportError,
)
np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")

import sedmetrics as sm


def build_case(seed: int):
    rng = np.random.default_rng(seed)
    boundaries = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    scores = {}
    for recording_id in range(2):
        columns = {class_id: list(rng.random(len(boundaries) - 1)) for class_id in range(2)}
        scores[recording_id] = (boundaries, columns)
    references = [
        (0, 0, 0.2, 1.2),
        (0, 1, 1.5, 2.8),
        (1, 0, 0.5, 1.5),
        (1, 1, 2.5, 3.9),
    ]
    ground_truth = {
        0: [(0.2, 1.2, "0"), (1.5, 2.8, "1")],
        1: [(0.5, 1.5, "0"), (2.5, 3.9, "1")],
    }
    data_frames = {}
    for recording_id, (edges, columns) in scores.items():
        data = {"onset": edges[:-1], "offset": edges[1:]}
        for class_id, values in columns.items():
            data[str(class_id)] = values
        data_frames[recording_id] = pd.DataFrame(data)
    return references, scores, ground_truth, data_frames


def test_segment_ranking_matches_reference() -> None:
    references, scores, ground_truth, data_frames = build_case(7)
    ours = sm.segment.ap_auroc(
        references, scores, recordings={0: 4.0, 1: 4.0}, segment_length=1.0
    )
    average_precision, _ = sed_scores_eval.average_precision(
        data_frames, ground_truth, {0: 4.0, 1: 4.0}, segment_length=1.0
    )
    auroc, _ = sed_scores_eval.auroc(
        data_frames, ground_truth, {0: 4.0, 1: 4.0}, segment_length=1.0
    )
    for class_id in (0, 1):
        assert ours["classes"][class_id]["average_precision"] == pytest.approx(
            average_precision[str(class_id)], abs=1e-12
        )
        assert ours["classes"][class_id]["auroc"] == pytest.approx(
            auroc[str(class_id)], abs=1e-12
        )
    assert ours["macro"]["average_precision"] == pytest.approx(
        average_precision["mean"], abs=1e-12
    )
    assert ours["macro"]["auroc"] == pytest.approx(auroc["mean"], abs=1e-12)
