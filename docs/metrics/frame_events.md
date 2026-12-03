---
title: "Frame metrics from sound events"
description: "Map reference sound events to frame labels by any positive overlap, then compute classwise, micro and macro frame metrics."
faq:
  - q: "When is a frame labelled positive?"
    a: "When it has strictly positive overlap with at least one reference event of the same class."
---

# Frame evaluation from events, version 1

Frame evaluation from events turns reference events into frame labels: a frame is positive when a reference of that class overlaps it. SEDMetrics then reports classwise, micro and macro frame metrics for multi-class score tracks.

## How do late scores affect frame metrics?

A score curve that is right but late loses frames at both ends of every event,
and its ranking degrades with it. Delay the scores and watch all five numbers.

<div class="pen" data-figure="frame" data-scenarios="shift"></div>

## Label mapping

Uses the binary definitions and undefined values in [frame_binary.md](frame_binary.md).
The score interval $[b_i, b_{i+1})$ is labelled positive for class $c$ if it has
strictly positive overlap with at least one same-class reference event $G$ in the
recording:

$$
y_{i,c} = \Bigl[\, \exists\, G \in \mathcal{G}_c :\;
\min(b_{i+1}, G_{\text{off}}) - \max(b_i, G_{\text{on}}) > 0 \,\Bigr]
$$

Intervals are half-open, so touching endpoints alone do not count. This
*any-overlap* policy can amplify very short events; it is an explicit SEDMetrics
convention, not a claim of universal benchmark parity.

Inputs require every evaluated recording and duration, including recordings with
no events; one score track must cover each full recording from zero to its exact
duration. All tracks must have the same explicit nonempty class vocabulary.
Every reference must use a known recording and class, have valid boundaries,
and fit the recording. Scores must be finite, with one score per frame per
class. Threshold equality is active. Frame and duration weighting follow the
binary specification.

## Aggregation

Classwise results include absent reference classes: AP and AUROC are undefined
as specified in frame_binary. Macro computes the unweighted mean separately for
each metric over classes where that metric is defined. Micro pools all
frame-class samples, including durations once per class, then computes each
metric; it is not the mean of classwise metrics. Per-class counts and pooled
counts are returned. There is no implicit class vocabulary or resampling.

## Example, cost and verification

Boundaries `[0, 1, 2]` with the reference `[0.9, 1.0)` activate only the first
frame. With scores `[0.8, 0.2]` and threshold 0.5, TP=1 and TN=1. Overlapping
reference events do not add duplicate positives.

`frame.events` groups the references by recording and class once, and each
label mapping receives only its own group. The frames an event overlaps form a
contiguous range, found by two binary searches and marked in a difference array,
so mapping costs $O(E \log F + F)$ for $E$ events and $F$ frames; AP and AUROC
then sort the scores. A test compares the labels with a scan of every frame and
event on 3,000 pseudo-random cases.

On 2,000 clips of 10 s with 10 classes and 40 ms frames, `frame.events` took
about 0.7 s, against 1.45 s for per-class AP and AUROC with scikit-learn. Both
times include label mapping, and `frame.events` also computes precision, recall,
F1 and the micro and macro results. These are single runs per synthetic detector
variant on an Apple M5 under background load, measured on 3 December 2026 with
`sedmetrics` 0.1.3; release 0.1.1 took 15.3 s on the same inputs.

Reference-label and pooled-score fixtures should be
compared with an independent implementation; no event-to-frame parity claim is
made for a particular external benchmark.
