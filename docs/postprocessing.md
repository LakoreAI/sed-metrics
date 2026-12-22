---
title: "From frame scores to events"
description: "Threshold score tracks into events, apply a median filter per class, and fit track ends to recording durations."
faq:
  - q: "Is the median filter causal?"
    a: "No. It is centred, so each frame depends on later frames. Do not use it for streaming claims."
---

# Post-processing score tracks

`sedmetrics.postprocessing` turns frame scores into events and smooths them with a median filter. It exists so that event metrics and PSDS can start from the same score tracks with the same threshold convention.

All functions take score tracks `{recording: (boundaries, {class: scores})}`,
with ids or names, and return names or ids unchanged.

```python
import sedmetrics as sm

scores = {"clip": ([0.0, 0.5, 1.0, 1.5, 2.0], {"dog": [0.9, 0.1, 0.8, 0.9]})}
print(sm.postprocessing.to_events(scores, threshold=0.5))
# [('clip', 'dog', 0.0, 0.5), ('clip', 'dog', 1.0, 2.0)]

smooth = sm.postprocessing.median_filter(scores, width=3)
print(sm.postprocessing.to_events(smooth, threshold=0.5))
# [('clip', 'dog', 0.0, 2.0)]
```

## Threshold

An event is a maximal run of frames whose score is at least the threshold. This
is the rule behind [PSDS](metrics/psds.md) and its intersection-based F1.
`threshold` is one number, or `{class: number}`.

## Median filter

Each frame gets the median of the `width` frames centred on it. `width` is an
odd number of frames, or `{class: frames}`; 1 changes nothing. Past the ends of
the track the nearest frame is repeated. Frames count equally whatever their
length, so use it on uniform frames.

`sed_scores_eval` 0.0.4 filters in continuous time and pads with minus infinity
instead. On uniform frames both agree wherever the window lies inside the track.

Several filtered versions of one detector can be passed to
[piPSDS](metrics/pipsds.md).

## Fit track ends

PSDS needs tracks that end exactly at the recording duration, but models often
pad or round to whole frames. `fit_durations(scores, durations, max_gap=...)`
cuts frames past the duration and extends the last frame over a gap of at most
`max_gap` seconds. A larger gap raises, because the scores there are unknown.

## Verification

Tests compare the thresholding and the filter with `sed_scores_eval` 0.0.4, and
the filter with sorting every window on 10,000 random cases.
