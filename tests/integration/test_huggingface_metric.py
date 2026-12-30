"""The Hugging Face Evaluate module against direct library calls."""

from __future__ import annotations

from pathlib import Path

import pytest

import sedmetrics as sm

evaluate = pytest.importorskip("evaluate")

_MODULE = (
    Path(__file__).parents[2]
    / "integrations/huggingface/sound_event_detection/sound_event_detection.py"
)
_DURATIONS = [10.0, 5.0, 4.0]


def _event(onset: float, offset: float, label: str) -> dict:
    return {"onset": onset, "offset": offset, "label": label}


_REFERENCES = [[_event(1.0, 3.0, "dog"), _event(4.0, 6.0, "cat")], [_event(0.5, 2.0, "dog")], []]
_PREDICTIONS = [[_event(1.1, 3.0, "dog"), _event(4.9, 6.0, "cat")], [], [_event(1.0, 2.0, "car")]]
_IDS = {"car": 0, "cat": 1, "dog": 2}


def _tuples(examples: list) -> list:
    return [
        (recording, _IDS[e["label"]], e["onset"], e["offset"])
        for recording, events in enumerate(examples)
        for e in events
    ]


def test_events_match_the_library_across_batches() -> None:
    metric = evaluate.load(str(_MODULE))
    metric.add_batch(predictions=_PREDICTIONS[:2], references=_REFERENCES[:2], durations=_DURATIONS[:2])
    metric.add(predictions=_PREDICTIONS[2], references=_REFERENCES[2], durations=_DURATIONS[2])
    result = metric.compute()

    recordings = dict(enumerate(_DURATIONS))
    event = sm.event.f1(_tuples(_REFERENCES), _tuples(_PREDICTIONS), recordings=recordings)
    segment = sm.segment.f1(_tuples(_REFERENCES), _tuples(_PREDICTIONS), recordings=recordings)
    for name, expected in (("event", event), ("segment", segment)):
        for ratio in ("f1", "precision", "recall", "error_rate"):
            assert result[f"{name}_{ratio}"] == getattr(expected, ratio)
    assert set(result["per_class"]) == set(_IDS)
    assert result["per_class"]["dog"]["event_f1"] == pytest.approx(2 / 3)


def test_options_reach_the_library() -> None:
    metric = evaluate.load(str(_MODULE))
    references = [[_event(1.0, 3.0, "dog")]]
    predictions = [[_event(1.3, 3.0, "dog")]]
    strict = metric.compute(predictions=predictions, references=references, durations=[10.0])
    loose = metric.compute(
        predictions=predictions,
        references=references,
        durations=[10.0],
        event_options={"onset_collar": 0.5},
    )
    assert (strict["event_f1"], loose["event_f1"]) == (0.0, 1.0)


def test_scores_match_the_library() -> None:
    metric = evaluate.load(str(_MODULE), "scores")
    boundaries = [0.0, 1.0, 3.0, 4.0, 10.0]
    series = {"dog": [0.1, 0.9, 0.2, 0.4], "cat": [0.6, 0.2, 0.3, 0.8]}
    result = metric.compute(
        predictions=[{"boundaries": boundaries, "labels": list(series), "scores": list(series.values())}],
        references=[[_event(1.0, 3.0, "dog"), _event(4.0, 9.0, "cat")]],
        durations=[10.0],
    )
    references = [(0, 1, 1.0, 3.0), (0, 0, 4.0, 9.0)]
    tracks = {0: (boundaries, {1: series["dog"], 0: series["cat"]})}
    for name, profile in (("psds1", sm.psds.PSDS1), ("psds2", sm.psds.PSDS2)):
        expected = sm.psds.psds(references, tracks, recordings={0: 10.0}, **profile)
        assert result[name] == expected.psds


def test_malformed_events_are_rejected() -> None:
    metric = evaluate.load(str(_MODULE))
    with pytest.raises(sm.ValidationError):
        metric.compute(
            predictions=[[_event(2.0, 1.0, "dog")]],
            references=[[_event(1.0, 2.0, "dog")]],
            durations=[10.0],
        )
