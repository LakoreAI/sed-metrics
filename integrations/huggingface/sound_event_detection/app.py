"""Space widget: score events given as JSON."""

import json
from pathlib import Path

import evaluate
import gradio as gr

metric = evaluate.load(str(Path(__file__).with_name("sound_event_detection.py")))

_EVENT = {"onset": 1.0, "offset": 3.0, "label": "dog"}
_EXAMPLE = [
    json.dumps([[{**_EVENT, "onset": 1.1}]]),
    json.dumps([[_EVENT]]),
    json.dumps([10.0]),
]


def compute(predictions, references, durations):
    try:
        return metric.compute(
            predictions=json.loads(predictions),
            references=json.loads(references),
            durations=json.loads(durations),
        )
    except (ValueError, TypeError, KeyError) as error:
        raise gr.Error(str(error)) from error


demo = gr.Interface(
    fn=compute,
    inputs=[
        gr.Textbox(label="predictions: one list of events per recording", value=_EXAMPLE[0], lines=4),
        gr.Textbox(label="references: one list of events per recording", value=_EXAMPLE[1], lines=4),
        gr.Textbox(label="durations: seconds per recording", value=_EXAMPLE[2]),
    ],
    outputs=gr.JSON(label="results"),
    title="Sound Event Detection metrics",
    description="Event F1 and segment F1, computed by SEDMetrics.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
