---
title: Sound Event Detection LightEval
sdk: gradio
sdk_version: 5.49.1
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
tags:
  - lighteval
  - metric
short_description: Sound event detection metrics as a LightEval custom task.
---

# Sound event detection for LightEval

A [LightEval](https://github.com/huggingface/lighteval) custom task that scores
text answers to sound event detection with
[SEDMetrics](https://github.com/LakoreAI/sed-metrics).

LightEval evaluates text generation and passes no audio to a model. Use this
task for a model that reads a text prompt, such as a description or a transcript
of the sounds, or with your own custom model that loads the audio itself.

## Dataset

One row per recording:

| Column | Content |
| --- | --- |
| `prompt` | text shown to the model |
| `events` | reference events: `[{"onset": 1.0, "offset": 3.0, "label": "dog"}]` |
| `duration` | length of the recording in seconds |

## Run

LightEval 0.13.0 does not run with the newest releases of two of its
dependencies, so pin them:

```bash
pip install "lighteval==0.13.0" "huggingface_hub<1.0" "xxhash<3.6" "sedmetrics>=0.3.1"
hf download <namespace>/sound_event_detection_lighteval sound_event_detection_task.py \
    --type space --local-dir .
export SED_DATASET=<your dataset repository or directory>
lighteval accelerate "model_name=<model>" "sound_event_detection|0" \
    --custom-tasks sound_event_detection_task.py
```

`SED_SUBSET` (default `default`) and `SED_SPLIT` (default `test`) choose the part
of the dataset.

## Metrics

| Metric | Meaning |
| --- | --- |
| `sed_event_f1` | collar-based event F1 (200 ms onset, 200 ms or 20 % offset), pooled over recordings |
| `sed_segment_f1` | 1 s segment F1, pooled over recordings |
| `sed_parsed` | share of answers that held a valid array of events |

An answer is read from its first JSON array of objects. When there is none, or
when one of its events is malformed or lies outside the recording, the answer
counts as no detections and lowers `sed_parsed`. Labels are compared without
case and outer spaces. A ratio that is undefined, with no reference and no
detection, is reported as `nan`. LightEval reports no standard error for the two
F1 values.
