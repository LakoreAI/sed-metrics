"""Sound event detection metrics for Hugging Face Evaluate, computed by SEDMetrics."""

import datasets
import evaluate
import sedmetrics

_DESCRIPTION = """\
Sound event detection metrics computed by SEDMetrics. The default configuration
scores detected events (collar-based event F1 and 1 s segment F1). The "scores"
configuration scores per-frame class scores (PSDS1 and PSDS2).
"""

_CITATION = """\
@misc{2612.sedmetrics-sound-event-detection,
      title={SEDMetrics: A Toolkit for Evaluating Sound Event Detection},
      author={Le Duc Minh},
      year={2026},
      publisher={alphaXiv},
      doi={10.83249/1zxz-hj30},
      url={https://www.alphaxiv.org/abs/2612.sedmetrics-sound-event-detection},
}
"""

_KWARGS_DESCRIPTION = """\
One item per recording in every input, in the same order.

Args:
    references: list of events, {"onset": seconds, "offset": seconds, "label": str}.
    durations: length of the recording in seconds.
    predictions:
        default configuration: list of events, as in references.
        "scores" configuration: {"boundaries": [frames + 1 times], "labels": [str],
        "scores": [one list of frame scores per label]}.
    event_options, segment_options: keyword arguments of sedmetrics.event.f1 and
        sedmetrics.segment.f1 (default configuration).
    psds_options: keyword arguments of sedmetrics.psds.psds that replace the
        values of both profiles ("scores" configuration).

Returns:
    default configuration: event_f1, event_precision, event_recall,
        event_error_rate, the same four for segment_, and per_class.
    "scores" configuration: psds1, psds2 and per_class.
    An undefined ratio is None.

Examples:
    >>> metric = evaluate.load("path/to/sound_event_detection")
    >>> events = [[{"onset": 1.0, "offset": 2.0, "label": "dog"}]]
    >>> metric.compute(predictions=events, references=events, durations=[10.0])["event_f1"]
    1.0
"""

_RATIOS = ("f1", "precision", "recall", "error_rate")


def _event_features():
    # A list of dicts. ``Sequence`` of a dict would ask for one dict of columns.
    return [
        {
            "onset": datasets.Value("float64"),
            "offset": datasets.Value("float64"),
            "label": datasets.Value("string"),
        }
    ]


def _score_columns(prediction):
    labels, series = prediction["labels"], prediction["scores"]
    if len(set(labels)) != len(labels) or len(labels) != len(series):
        raise ValueError("labels must be unique, with one list of scores per label")
    return dict(zip(labels, series, strict=True))


@evaluate.utils.file_utils.add_start_docstrings(_DESCRIPTION, _KWARGS_DESCRIPTION)
class SoundEventDetection(evaluate.Metric):
    def _info(self):
        if self.config_name == "default":
            predictions = _event_features()
        elif self.config_name == "scores":
            predictions = {
                "boundaries": datasets.Sequence(datasets.Value("float64")),
                "labels": datasets.Sequence(datasets.Value("string")),
                "scores": datasets.Sequence(datasets.Sequence(datasets.Value("float64"))),
            }
        else:
            raise ValueError(f"configuration must be 'default' or 'scores', got {self.config_name!r}")
        return evaluate.MetricInfo(
            module_type="metric",
            description=_DESCRIPTION,
            citation=_CITATION,
            inputs_description=_KWARGS_DESCRIPTION,
            features=datasets.Features(
                {
                    "predictions": predictions,
                    "references": _event_features(),
                    "durations": datasets.Value("float64"),
                }
            ),
            homepage="https://lakoreai.github.io/sed-metrics/",
            codebase_urls=["https://github.com/LakoreAI/sed-metrics"],
        )

    def _compute(
        self,
        predictions,
        references,
        durations,
        event_options=None,
        segment_options=None,
        psds_options=None,
    ):
        scored = self.config_name == "scores"
        if scored and (event_options or segment_options):
            raise ValueError("event_options and segment_options belong to the default configuration")
        if not scored and psds_options:
            raise ValueError("psds_options belongs to the 'scores' configuration")

        if scored:
            columns = [_score_columns(prediction) for prediction in predictions]
            predicted_labels = {label for recording in columns for label in recording}
        else:
            predicted_labels = {event["label"] for example in predictions for event in example}
        dataset = sedmetrics.Dataset.from_recordings(
            references,
            durations,
            labels=predicted_labels,
            name="evaluate",
            source="huggingface-evaluate",
        )
        labels = list(dataset.class_names.values())

        if scored:
            tracks = {
                recording: (prediction["boundaries"], columns[recording])
                for recording, prediction in enumerate(predictions)
            }
            profiles = {"psds1": sedmetrics.psds.PSDS1, "psds2": sedmetrics.psds.PSDS2}
            output = {"per_class": {label: {} for label in labels}}
            for name, profile in profiles.items():
                result = dataset.psds(tracks, **{**profile, **(psds_options or {})})
                output[name] = result.psds
                for entry in result.classes:
                    output["per_class"][labels[entry.class_id]][name] = entry.psds
            return output

        events = [
            (recording, event["label"], event["onset"], event["offset"])
            for recording, example in enumerate(predictions)
            for event in example
        ]
        results = {
            "event": dataset.event_f1(events, **(event_options or {})),
            "segment": dataset.segment_f1(events, **(segment_options or {})),
        }
        output = {"per_class": {label: {} for label in labels}}
        for name, result in results.items():
            for ratio in _RATIOS:
                output[f"{name}_{ratio}"] = getattr(result, ratio)
            for entry in result.classes:
                output["per_class"][labels[entry.class_id]][f"{name}_f1"] = entry.f1
        return output
