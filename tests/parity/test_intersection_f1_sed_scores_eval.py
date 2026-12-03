"""Intersection-based F1 parity against `sed_scores_eval` 0.0.4."""

from __future__ import annotations

import pytest

sed_scores_eval = pytest.importorskip(
    "sed_scores_eval.intersection_based",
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


@pytest.mark.parametrize("threshold", [0.3, 0.5, 0.7])
def test_intersection_fscore_matches_reference(threshold: float) -> None:
    references, scores, ground_truth, data_frames = build_case(11)
    ours = sm.psds.fscore(
        references, scores, recordings={0: 4.0, 1: 4.0}, threshold=threshold
    )
    fscore, precision, recall, _ = sed_scores_eval.fscore(
        data_frames,
        ground_truth,
        threshold,
        dtc_threshold=0.7,
        gtc_threshold=0.7,
    )
    assert ours["f1"] == pytest.approx(fscore["micro_average"], abs=1e-12)
    assert ours["macro_f1"] == pytest.approx(fscore["macro_average"], abs=1e-12)
    assert ours["precision"] == pytest.approx(precision["micro_average"], abs=1e-12)
    assert ours["recall"] == pytest.approx(recall["micro_average"], abs=1e-12)
    for class_id, stats in enumerate(ours["classes"]):
        name = str(stats["class_id"])
        assert stats["f1"] == pytest.approx(fscore[name], abs=1e-12)
