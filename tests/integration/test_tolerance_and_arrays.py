"""Rounding tolerances, double-precision scores and array input."""
import math

import pytest

import sedmetrics as sm
from sedmetrics.experimental.streaming import evaluate as streaming


def test_event_and_segment_tolerance():
    refs, preds = [(0, 0, 0.6, 5.0)], [(0, 0, 0.8, 5.0)]
    assert sm.event.f1(refs, preds).n_correct == 0
    tolerant = sm.event.f1(refs, preds, time_tolerance=1e-9)
    assert tolerant.n_correct == 1 and tolerant.config["time_tolerance"] == 1e-9
    event = [(0, 0, 0.3, 0.4)]
    assert sm.segment.f1(event, event, segment_length=0.1).n_reference == 2
    assert sm.segment.f1(event, event, segment_length=0.1, time_tolerance=1e-9).n_reference == 1


def test_streaming_tolerance_and_classes():
    config = dict(recordings={0: 10.0}, class_ids=[0, 4], matching_window=0.3, deadlines=[0.3], horizon=1.0, clock="simulated")
    refs, alerts = [(0, 0, 1.0, 2.0)], [(0, 1, 0, 1.3, 1.3, None), (0, 2, 4, 5.0, 5.0, None)]
    assert streaming(refs, alerts, **config)["n_matched"] == 0
    result = streaming(refs, alerts, time_tolerance=1e-9, **config)
    assert result["n_matched"] == 1 and result["deadline_recall"] == [1.0]
    assert result["classes"][0]["n_false_alerts"] == 0 and result["classes"][4]["n_false_alerts"] == 1
    assert result["classes"][4]["audr"] is None


def test_scores_keep_double_precision():
    refs = [(0, 0, 1.0, 2.0)]
    scores = {0: ([0.0, 1.0, 2.0], {0: [0.5, 0.500000001]})}
    assert sm.psds.psds(refs, scores, recordings={0: 2.0}).psds == 1.0
    at = {0: ([0.0, 1.0, 2.0], {0: [0.1, 0.7]})}
    assert sm.psds.fscore(refs, at, recordings={0: 2.0}, threshold=0.7)["f1"] == 1.0


def test_partial_auroc_in_segment_ranking():
    scores = {0: ([0.0, 1.0, 2.0, 3.0, 4.0], {0: [0.9, 0.8, 0.7, 0.1]})}
    refs = [(0, 0, 0.0, 1.0), (0, 0, 2.0, 3.0)]
    result = sm.segment.ap_auroc(refs, scores, recordings={0: 4.0}, max_fpr=0.75)
    assert result["classes"][0]["partial_auroc"] == pytest.approx(2 / 3)
    assert result["macro"]["partial_auroc"] == result["micro"]["partial_auroc"]
    assert "partial_auroc" not in sm.segment.ap_auroc(refs, scores, recordings={0: 4.0})["macro"]
    with pytest.raises(ValueError):
        sm.segment.ap_auroc(refs, scores, recordings={0: 4.0}, max_fpr=0.0)
    fine = {0: ([0.0, 0.3, 0.4, 1.0], {0: [0.1, 0.9, 0.1]})}
    exact = sm.segment.ap_auroc([(0, 0, 0.3, 0.4)], fine, recordings={0: 1.0}, segment_length=0.1)
    tolerant = sm.segment.ap_auroc([(0, 0, 0.3, 0.4)], fine, recordings={0: 1.0}, segment_length=0.1, time_tolerance=1e-9)
    assert exact["classes"][0]["auroc"] == tolerant["classes"][0]["auroc"] == 1.0


def test_numpy_input_equals_lists():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    boundaries = np.linspace(0.0, 10.0, 51)
    refs = [(0, 0, 1.0, 2.0), (0, 1, 4.0, 7.0)]
    for dtype in (np.float64, np.float32, np.float16):
        matrix = rng.random((50, 2)).astype(dtype)
        arrays = {0: (boundaries, {c: matrix[:, c] for c in range(2)})}
        lists = {0: (boundaries.tolist(), {c: matrix[:, c].tolist() for c in range(2)})}
        kwargs = dict(recordings={0: 10.0}, **sm.psds.PSDS2)
        assert sm.psds.psds(refs, arrays, **kwargs).to_dict() == sm.psds.psds(refs, lists, **kwargs).to_dict()
        assert sm.postprocessing.to_events(arrays, 0.5) == sm.postprocessing.to_events(lists, 0.5)
    big_endian = {0: (boundaries, {c: matrix[:, c].astype(">f8") for c in range(2)})}
    assert sm.psds.psds(refs, big_endian, **kwargs).psds == sm.psds.psds(refs, lists, **kwargs).psds
    with pytest.raises(ValueError, match="one-dimensional"):
        sm.psds.psds(refs, {0: (boundaries, {0: matrix, 1: matrix})}, recordings={0: 10.0})


def test_presets_and_class_mismatch_message():
    refs = [(0, 0, 1.0, 2.0)]
    scores = {0: ([0.0, 1.0, 2.0], {0: [0.1, 0.9]})}
    default = sm.psds.psds(refs, scores, recordings={0: 2.0})
    assert sm.psds.psds(refs, scores, recordings={0: 2.0}, **sm.psds.PSDS1).to_dict() == default.to_dict()
    extra = {0: ([0.0, 1.0, 2.0], {0: [0.1, 0.9], 3: [0.1, 0.1]})}
    with pytest.raises(sm.ValidationError, match=r"without references: \[3\]"):
        sm.psds.psds(refs, extra, recordings={0: 2.0})
    assert math.isfinite(default.psds)
