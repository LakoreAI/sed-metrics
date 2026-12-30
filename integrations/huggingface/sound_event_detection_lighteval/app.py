"""Space widget: score one text answer the way the LightEval task does."""

import json

import gradio as gr

from sound_event_detection_task import pooled_event_f1, pooled_segment_f1, record

_EVENTS = [{"onset": 1.0, "offset": 3.0, "label": "dog"}]
_ANSWER = 'The events are [{"onset": 1.1, "offset": 3.0, "label": "Dog"}].'


def compute(answer, references, duration):
    try:
        item = record(json.loads(references), answer, duration)
        return {
            "parsed": item["parsed"],
            "predictions": item["predictions"],
            **pooled_event_f1([item]),
            **pooled_segment_f1([item]),
        }
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        raise gr.Error(str(error)) from error


demo = gr.Interface(
    fn=compute,
    inputs=[
        gr.Textbox(label="model answer (text)", value=_ANSWER, lines=4),
        gr.Textbox(label="reference events (JSON)", value=json.dumps(_EVENTS), lines=3),
        gr.Number(label="recording length in seconds", value=10.0),
    ],
    outputs=gr.JSON(label="results"),
    title="Sound Event Detection for LightEval",
    description="Parses a model's text answer and scores it with SEDMetrics.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
