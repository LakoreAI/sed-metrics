import pytest

import sedmetrics as sm

EDGES = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


def test_events_match_the_detections_behind_the_intersection_f1():
    scores = {0: (EDGES, {0: [0.7, 0.2, 0.7, 0.8, 0.1], 1: [0.1] * 5})}
    assert sm.postprocessing.to_events(scores, 0.7) == [(0, 0, 0.0, 1.0), (0, 0, 2.0, 4.0)]
    assert sm.postprocessing.to_events(scores, {0: 0.75, 1: 0.1}) == [(0, 0, 3.0, 4.0), (0, 1, 0.0, 5.0)]
    references = [(0, 0, 0.0, 1.0), (0, 0, 2.0, 4.0), (0, 1, 0.0, 1.0)]
    assert sm.psds.fscore(references, scores, recordings={0: 5.0}, threshold=0.7)["n_true_positive"] == 2


def test_names_pass_through_and_median_filter_removes_spikes():
    scores = {"clip.wav": (EDGES, {"dog": [0.0, 0.9, 0.0, 0.0, 0.8], "cat": [0.0, 0.9, 0.0, 0.0, 0.8]})}
    filtered = sm.postprocessing.median_filter(scores, {"dog": 3, "cat": 1})
    # The last frame is repeated past the end, so a run there survives.
    assert list(filtered["clip.wav"][1]["dog"]) == [0.0, 0.0, 0.0, 0.0, 0.8]
    assert list(filtered["clip.wav"][1]["cat"]) == [0.0, 0.9, 0.0, 0.0, 0.8]
    assert sm.postprocessing.to_events(filtered, 0.5)[0] == ("clip.wav", "dog", 4.0, 5.0)
    for width in (0, 2):
        with pytest.raises(ValueError):
            sm.postprocessing.median_filter(scores, width)
    with pytest.raises(ValueError, match="cat"):
        sm.postprocessing.median_filter(scores, {"dog": 3})
    with pytest.raises(ValueError):
        sm.postprocessing.to_events({0: (EDGES, {0: [0.1]})}, 0.5)
    with pytest.raises(ValueError):
        sm.postprocessing.to_events({0: ([0.0, 1.0], {0: [float("nan")]})}, 0.5)


def test_fit_durations_cuts_and_extends():
    scores = {0: (EDGES, {0: [1, 2, 3, 4, 5]})}

    def fit(duration, max_gap=0.5):
        edges, columns = sm.postprocessing.fit_durations(scores, {0: duration}, max_gap=max_gap)[0]
        return list(edges), columns[0]

    assert fit(5.0) == (EDGES, [1, 2, 3, 4, 5])
    assert fit(5.5) == ([0.0, 1.0, 2.0, 3.0, 4.0, 5.5], [1, 2, 3, 4, 5])
    assert fit(3.0) == ([0.0, 1.0, 2.0, 3.0], [1, 2, 3])
    assert fit(2.5) == ([0.0, 1.0, 2.0, 2.5], [1, 2, 3])
    with pytest.raises(ValueError, match="before the duration"):
        fit(5.6)
