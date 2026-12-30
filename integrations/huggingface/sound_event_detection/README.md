---
title: Sound Event Detection
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: false
license: apache-2.0
tags:
  - evaluate
  - metric
description: Event F1, segment F1 and PSDS for sound event detection.
---

# Metric: sound_event_detection

## Description

Scores a sound event detector, which reports which sounds occur in a recording
and when. The values are computed by
[SEDMetrics](https://github.com/LakoreAI/sed-metrics).

| Configuration | Predictions | Results |
| --- | --- | --- |
| default | detected events | collar-based event F1 and 1 s segment F1, with precision, recall and error rate |
| `scores` | per-frame class scores | PSDS1 and PSDS2 |

## How to use

Install `evaluate==0.4.6` and `sedmetrics>=0.3.1`. Replace `<namespace>` with the owner
of this Space. Every input holds one item per recording, in the same order.
Times are in seconds.

```python
import evaluate

metric = evaluate.load("<namespace>/sound_event_detection")
references = [[{"onset": 1.0, "offset": 3.0, "label": "dog"}]]
predictions = [[{"onset": 1.1, "offset": 3.0, "label": "dog"}]]
results = metric.compute(predictions=predictions, references=references, durations=[10.0])
print(results["event_f1"], results["segment_f1"])  # 1.0 1.0
```

PSDS needs scores, with `boundaries` covering each recording from 0 to its
duration:

```python
metric = evaluate.load("<namespace>/sound_event_detection", "scores")
predictions = [{
    "boundaries": [0.0, 1.0, 3.0, 10.0],
    "labels": ["dog"],
    "scores": [[0.1, 0.9, 0.2]],
}]
results = metric.compute(predictions=predictions, references=references, durations=[10.0])
print(results["psds1"], results["psds2"])  # 1.0 1.0
```

`add` and `add_batch` collect recordings before `compute`, as for any
`evaluate` metric.

## Inputs and options

- `event_options`: for example `{"onset_collar": 0.1, "evaluate_offset": False}`.
- `segment_options`: for example `{"segment_length": 0.5, "average": "macro"}`.
- `psds_options`: for example `{"max_efpr": 50.0}`; applies to PSDS1 and PSDS2.

## Output

An undefined ratio is `None`. `per_class` holds the F1 or PSDS of each label.

## Limitations

- Events must lie inside their recording; malformed events raise an error.
- For PSDS, every scored label needs at least one reference event.

## Citation

```
@misc{2612.sedmetrics-sound-event-detection,
      title={SEDMetrics: A Toolkit for Evaluating Sound Event Detection},
      author={Le Duc Minh},
      year={2026},
      publisher={alphaXiv},
      doi={10.83249/1zxz-hj30},
      url={https://www.alphaxiv.org/abs/2612.sedmetrics-sound-event-detection},
}
```

## Further references

- [Metric specifications](https://lakoreai.github.io/sed-metrics/)
- [Creating and sharing an evaluation module](https://huggingface.co/docs/evaluate/creating_and_sharing)
