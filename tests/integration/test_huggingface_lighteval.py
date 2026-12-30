"""The LightEval task file against direct library calls."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

import sedmetrics as sm

pytest.importorskip("lighteval")

_FILE = (
    Path(__file__).parents[2]
    / "integrations/huggingface/sound_event_detection_lighteval/sound_event_detection_task.py"
)
_spec = importlib.util.spec_from_file_location("sound_event_detection_task", _FILE)
task = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(task)

_DOG = {"onset": 1.0, "offset": 3.0, "label": "dog"}


def test_events_are_read_from_prose_and_code_fences() -> None:
    answer = 'Heard [1] sound:\n```json\n[{"onset": 1, "offset": 3, "label": " Dog "}]\n```'
    assert task.parse_events(answer, 10.0) == [_DOG]
    assert task.parse_events("[]", 10.0) == []


@pytest.mark.parametrize(
    "answer",
    [
        "no events",
        '[{"onset": 3.0, "offset": 1.0, "label": "dog"}]',
        '[{"onset": 1.0, "offset": 11.0, "label": "dog"}]',
        '[{"onset": "1", "offset": 3.0, "label": "dog"}]',
        '[{"onset": 1.0, "offset": NaN, "label": "dog"}]',
        '[{"onset": 1.0, "offset": 3.0, "label": "dog"}, {"onset": 1.0}]',
    ],
)
def test_invalid_answers_are_not_partly_accepted(answer: str) -> None:
    assert task.parse_events(answer, 10.0) is None


def test_pooled_metrics_match_the_library() -> None:
    records = [
        task.record([_DOG], '[{"onset": 1.0, "offset": 3.0, "label": "dog"}]', 10.0),
        task.record([_DOG], "nothing", 10.0),
    ]
    references = [(0, 0, 1.0, 3.0), (1, 0, 1.0, 3.0)]
    predictions = [(0, 0, 1.0, 3.0)]
    recordings = {0: 10.0, 1: 10.0}
    event = sm.event.f1(references, predictions, recordings=recordings)
    segment = sm.segment.f1(references, predictions, recordings=recordings)
    assert task.pooled_event_f1(records) == {"sed_event_f1": event.f1}
    assert task.pooled_segment_f1(records) == {"sed_segment_f1": segment.f1}
    assert [item["parsed"] for item in records] == [True, False]
