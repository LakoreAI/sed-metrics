"""Paired bootstrap: intervals, pairing and agreement with real resampling."""
import random

import pytest

import sedmetrics as sm

BOUNDARIES = [0.5 * k for k in range(21)]


def build(seed: int, n_recordings: int = 8):
    rng = random.Random(seed)
    references = []
    systems = {"a": {}, "b": {}}
    for recording in range(n_recordings):
        for class_id in range(2):
            if rng.random() < 0.7:
                onset = rng.randrange(0, 14) * 0.5
                references.append((recording, class_id, onset, onset + 1.0 + rng.randrange(4) * 0.5))
        for tracks in systems.values():
            tracks[recording] = (BOUNDARIES, {c: [rng.random() for _ in BOUNDARIES[1:]] for c in range(2)})
    return references, systems, {recording: 10.0 for recording in range(n_recordings)}


def test_estimates_equal_the_metrics_and_draws_are_repeatable():
    references, systems, recordings = build(1)
    result = sm.bootstrap.psds(references, systems, recordings=recordings, draws=200, seed=5, **sm.psds.PSDS2)
    for name, scores in systems.items():
        expected = sm.psds.psds(references, scores, recordings=recordings, **sm.psds.PSDS2).psds
        interval = result.systems[name]
        assert interval.estimate == expected
        assert min(result.draws[name]) <= interval.low <= interval.high <= max(result.draws[name])
    assert result.n_valid == len(result.draws["a"]) == len(result.draws["b"]) <= 200
    again = sm.bootstrap.psds(references, systems, recordings=recordings, draws=200, seed=5, **sm.psds.PSDS2)
    assert again == result
    other = sm.bootstrap.psds(references, systems, recordings=recordings, draws=200, seed=6, **sm.psds.PSDS2)
    assert other.draws != result.draws


def test_draws_do_not_depend_on_the_thread_count(monkeypatch):
    references, systems, recordings = build(4)
    results = []
    for threads in ("1", "3", "8"):
        monkeypatch.setenv("SEDMETRICS_NUM_THREADS", threads)
        results.append(sm.bootstrap.psds(references, systems, recordings=recordings, draws=64))
    assert results[0] == results[1] == results[2]


def test_a_system_never_differs_from_itself():
    references, systems, recordings = build(2)
    copies = {"x": systems["a"], "y": systems["a"], "z": systems["b"]}
    result = sm.bootstrap.psds(references, copies, recordings=recordings, draws=100)
    same = result.difference("x", "y")
    assert (same.estimate, same.low, same.high, same.fraction_positive) == (0.0, 0.0, 0.0, 0.0)
    forward, backward = result.difference("x", "z"), result.difference("z", "x")
    assert forward.estimate == -backward.estimate
    assert forward.low == pytest.approx(-backward.high) and forward.high == pytest.approx(-backward.low)


def test_event_and_segment_draws_are_values_of_resampled_data():
    references = [(0, 0, 1.0, 2.0), (1, 0, 1.0, 2.0), (2, 0, 1.0, 2.0)]
    predictions = [(0, 0, 1.0, 2.0), (1, 0, 5.0, 6.0)]
    recordings = {0: 10.0, 1: 10.0, 2: 10.0}
    # All ways to draw three recordings out of three.
    for function, metric in ((sm.bootstrap.event_f1, sm.event.f1), (sm.bootstrap.segment_f1, sm.segment.f1)):
        possible = set()
        for picks in ((a, b, c) for a in range(3) for b in range(3) for c in range(3)):
            refs = [(new, *e[1:]) for new, old in enumerate(picks) for e in references if e[0] == old]
            preds = [(new, *e[1:]) for new, old in enumerate(picks) for e in predictions if e[0] == old]
            possible.add(metric(refs, preds, recordings=recordings).f1)
        result = function(references, {"s": predictions}, recordings=recordings, draws=2000)
        assert set(result.draws["s"]) == possible
        assert result.systems["s"].estimate == metric(references, predictions, recordings=recordings).f1


def test_undefined_draws_are_left_out_for_every_system():
    # The class has references in one recording of three: a draw misses it with
    # probability (2/3)^3 = 0.296.
    references = [(0, 0, 1.0, 2.0)]
    tracks = {r: ([0.0, 1.0, 2.0, 10.0], {0: [0.1, 0.9, 0.1]}) for r in range(3)}
    result = sm.bootstrap.psds(references, {"s": tracks}, recordings={r: 10.0 for r in range(3)}, draws=4000)
    assert 0.27 < 1 - result.n_valid / 4000 < 0.33
    # Without references or predictions F1 is undefined; here for "empty" only.
    result = sm.bootstrap.event_f1(
        references, {"empty": [], "full": [(1, 0, 1.0, 2.0), (2, 0, 1.0, 2.0)]},
        recordings={r: 10.0 for r in range(3)}, draws=500,
    )
    assert len(result.draws["empty"]) == len(result.draws["full"]) == result.n_valid < 500


def test_groups_are_drawn_together():
    # Recording 1 holds only a false alarm. Tied to recording 0, F1 is constant.
    references = [(0, 0, 1.0, 2.0), (2, 0, 1.0, 2.0)]
    predictions = [(0, 0, 1.0, 2.0), (1, 0, 5.0, 6.0), (2, 0, 1.0, 2.0), (3, 0, 5.0, 6.0)]
    recordings = {r: 10.0 for r in range(4)}
    kwargs = dict(recordings=recordings, draws=300)
    free = sm.bootstrap.event_f1(references, {"s": predictions}, **kwargs)
    tied = sm.bootstrap.event_f1(references, {"s": predictions}, groups={0: "x", 1: "x", 2: "y", 3: "y"}, **kwargs)
    assert len(set(free.draws["s"])) > 1
    assert set(tied.draws["s"]) == {tied.systems["s"].estimate}
    assert tied.config["n_groups"] == 2


def test_interval_covers_the_true_value_about_as_often_as_stated():
    rng = random.Random(11)
    covered = 0
    for trial in range(200):
        # Each recording has one event, detected with probability 0.6.
        predictions = [(r, 0, 1.0, 2.0) for r in range(60) if rng.random() < 0.6]
        result = sm.bootstrap.event_f1(
            [(r, 0, 1.0, 2.0) for r in range(60)], {"s": predictions},
            recordings={r: 10.0 for r in range(60)}, statistic="recall", draws=400, seed=trial,
        )
        covered += result.systems["s"].low <= 0.6 <= result.systems["s"].high
    assert 0.88 <= covered / 200 <= 0.99


def test_result_serialises_and_rejects_bad_input():
    import json

    references, systems, recordings = build(3)
    result = sm.bootstrap.psds(references, systems, recordings=recordings, draws=50)
    payload = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert payload["differences"][0]["system"] == "b" and payload["differences"][0]["baseline"] == "a"
    assert payload["config"]["draws"] == 50
    for bad in ({"draws": 0}, {"confidence": 1.0}, {"groups": {0: 0}}, {"groups": {r: 0 for r in recordings}}):
        with pytest.raises(ValueError):
            sm.bootstrap.psds(references, systems, recordings=recordings, **bad)
    with pytest.raises(ValueError):
        sm.bootstrap.psds(references, {}, recordings=recordings)
    with pytest.raises(ValueError, match="statistic"):
        sm.bootstrap.event_f1(references, {"s": []}, recordings=recordings, statistic="auc")
