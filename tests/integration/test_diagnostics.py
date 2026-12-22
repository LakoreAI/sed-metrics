import random

import pytest

import sedmetrics as sm


def test_outcomes_counts_and_strata():
    references = [(0, 0, 0.0, 0.5), (0, 0, 2.0, 6.0), (0, 1, 7.0, 9.0), (1, 1, 0.0, 1.0)]
    predictions = [(0, 0, 0.0, 0.5), (0, 0, 2.5, 6.5), (0, 0, 7.0, 9.0), (1, 0, 4.0, 5.0)]
    result = sm.diagnostics.event_errors(
        references, predictions, recordings={0: 10.0, 1: 10.0}, offset_ratio=0.0, duration_edges=[1.0, 3.0]
    )
    assert result["reference_outcomes"] == ["correct", "boundary", "confused", "missed"]
    assert result["prediction_outcomes"] == ["correct", "boundary", "confused", "false_alarm"]
    assert result["confusions"] == [{"reference_class": 1, "predicted_class": 0, "count": 1}]
    assert result["boundary_errors"] == {"mean_onset_error": 0.5, "mean_offset_error": 0.5}
    assert result["classes"][1]["references"]["missed"] == 1
    assert sum(result["classes"][1]["predictions"].values()) == 0
    # A duration equal to an edge belongs to the range above it.
    durations = [(d["low"], d["high"], sum(d["references"].values())) for d in result["durations"]]
    assert durations == [(0.0, 1.0, 1), (1.0, 3.0, 2), (3.0, None, 1)]
    with pytest.raises(ValueError):
        sm.diagnostics.event_errors(references, predictions, duration_edges=[2.0, 1.0])


def test_every_event_has_one_outcome_and_correct_matches_event_f1():
    rng = random.Random(8)
    for _ in range(300):
        def events():
            made = []
            for _ in range(rng.randrange(12)):
                onset = rng.randrange(0, 80) / 10
                made.append((rng.randrange(2), rng.randrange(3), onset, onset + rng.randrange(1, 30) / 10))
            return made

        references, predictions = events(), events()
        result = sm.diagnostics.event_errors(references, predictions)
        f1 = sm.event.f1(references, predictions)
        assert sum(result["references"].values()) == len(references)
        assert sum(result["predictions"].values()) == len(predictions)
        assert result["references"]["correct"] == result["predictions"]["correct"] == f1.n_correct
        assert result["references"]["confused"] == result["predictions"]["confused"]
        assert result["references"]["boundary"] == result["predictions"]["boundary"]
        # A missed reference overlaps no prediction of its class, and the other
        # way round for false alarms.
        for events_, others, outcomes, plain in (
            (references, predictions, result["reference_outcomes"], "missed"),
            (predictions, references, result["prediction_outcomes"], "false_alarm"),
        ):
            for event, outcome in zip(events_, outcomes):
                overlaps = any(
                    event[:2] == o[:2] and min(event[3], o[3]) > max(event[2], o[2]) for o in others
                )
                if outcome == plain:
                    assert not overlaps
