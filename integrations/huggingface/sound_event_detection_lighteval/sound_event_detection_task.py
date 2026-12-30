"""Sound event detection for LightEval, scored by SEDMetrics.

The model answers in text with a JSON array of events. Pass this file to
``--custom-tasks``. The task ``sound_event_detection`` exists when the
environment variable ``SED_DATASET`` names a dataset (a Hub repository or a
local directory) with the columns ``prompt``, ``events`` and ``duration``.
``SED_SUBSET`` (default ``default``) and ``SED_SPLIT`` (default ``test``) select
its part.
"""

import json
import math
import os

import numpy
import sedmetrics
from lighteval.metrics.metrics_sample import SampleLevelComputation
from lighteval.metrics.utils.metric_utils import SampleLevelMetricGrouping
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc, SamplingMethod

INSTRUCTION = (
    "Answer with only a JSON array of the sound events, for example "
    '[{"onset": 1.0, "offset": 2.5, "label": "dog"}]. Times are in seconds. '
    "Answer [] when there is no event."
)


def _as_event(item, duration):
    """The event in ``item``, or ``None`` when it is not a valid one."""
    if not isinstance(item, dict):
        return None
    onset, offset, label = item.get("onset"), item.get("offset"), item.get("label")
    for time in (onset, offset):
        if isinstance(time, bool) or not isinstance(time, (int, float)):
            return None
    if not isinstance(label, str) or not label.strip():
        return None
    if not 0 <= onset < offset <= duration:
        return None
    return {"onset": float(onset), "offset": float(offset), "label": label.strip().casefold()}


def parse_events(text, duration):
    """Events of the first JSON array of objects in ``text``.

    Returns ``None`` when there is no such array, or when one of its items is not
    an event inside the recording: the answer is then not partly accepted.
    """
    decoder = json.JSONDecoder()
    start = text.find("[")
    while start != -1:
        try:
            value, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            value = None
        if isinstance(value, list) and all(isinstance(item, dict) for item in value):
            events = [_as_event(item, duration) for item in value]
            return None if None in events else events
        start = text.find("[", start + 1)
    return None


def record(references, answer, duration):
    """What one answer contributes to the pooled metrics."""
    predictions = parse_events(answer, duration)
    return {
        "references": [
            {**event, "label": event["label"].strip().casefold()} for event in references
        ],
        "predictions": predictions or [],
        "duration": float(duration),
        "parsed": predictions is not None,
    }


def _inputs(records):
    dataset = sedmetrics.Dataset.from_recordings(
        [item["references"] for item in records],
        [item["duration"] for item in records],
        labels={event["label"] for item in records for event in item["predictions"]},
        name="lighteval",
        source="lighteval",
    )
    predictions = [
        (recording, event["label"], event["onset"], event["offset"])
        for recording, item in enumerate(records)
        for event in item["predictions"]
    ]
    return dataset, predictions


def _number(value):
    # LightEval averages metric values, so an undefined ratio cannot be None.
    return math.nan if value is None else value


# The pooled functions return a dict: LightEval then reports no bootstrap standard
# error, which it could not compute for a file loaded with --custom-tasks (its
# worker processes cannot import the function).
def pooled_event_f1(records):
    """Collar-based event F1 over all recordings."""
    dataset, predictions = _inputs(records)
    return {"sed_event_f1": _number(dataset.event_f1(predictions).f1)}


def pooled_segment_f1(records):
    """1 s segment F1 over all recordings."""
    dataset, predictions = _inputs(records)
    return {"sed_segment_f1": _number(dataset.segment_f1(predictions).f1)}


class SoundEvents(SampleLevelComputation):
    def compute(self, doc, model_response, **kwargs):
        item = record(
            doc.specific["events"], model_response.final_text[0], doc.specific["duration"]
        )
        return {"sed_event_f1": item, "sed_segment_f1": item, "sed_parsed": item["parsed"]}


sound_event_metrics = SampleLevelMetricGrouping(
    metric_name=["sed_event_f1", "sed_segment_f1", "sed_parsed"],
    higher_is_better={"sed_event_f1": True, "sed_segment_f1": True, "sed_parsed": True},
    category=SamplingMethod.GENERATIVE,
    sample_level_fn=SoundEvents(),
    corpus_level_fn={
        "sed_event_f1": pooled_event_f1,
        "sed_segment_f1": pooled_segment_f1,
        # Share of answers that held a valid array of events.
        "sed_parsed": numpy.mean,
    },
)


def prompt_fn(line, task_name):
    events = [
        {"onset": event["onset"], "offset": event["offset"], "label": event["label"]}
        for event in line["events"]
    ]
    return Doc(
        task_name=task_name,
        query=f"{line['prompt']}\n\n{INSTRUCTION}\n",
        choices=[json.dumps(events)],
        gold_index=0,
        specific={"events": events, "duration": line["duration"]},
    )


TASKS_TABLE = []
if os.environ.get("SED_DATASET"):
    _SPLIT = os.environ.get("SED_SPLIT", "test")
    TASKS_TABLE.append(
        LightevalTaskConfig(
            name="sound_event_detection",
            prompt_function=prompt_fn,
            hf_repo=os.environ["SED_DATASET"],
            hf_subset=os.environ.get("SED_SUBSET", "default"),
            hf_avail_splits=[_SPLIT],
            evaluation_splits=[_SPLIT],
            metrics=[sound_event_metrics],
            generation_size=1024,
        )
    )
