---
title: "Paired bootstrap confidence intervals for SED"
description: "Confidence intervals for PSDS, event F1 and segment F1 by resampling recordings, with paired differences between systems."
faq:
  - q: "Do these intervals cover training randomness?"
    a: "No. They describe the choice of test recordings for fixed system outputs. Seeds and training runs need repeated training."
  - q: "Why are some draws left out?"
    a: "PSDS is undefined when a class has no reference event in the draw. Such draws are dropped for every system and the number of valid draws is reported."
  - q: "Is fraction_positive a p-value?"
    a: "No. It is the share of valid draws in which one system scored above the other."
---

# Paired bootstrap over recordings

The paired bootstrap estimates how much a score depends on which recordings are in the test set. It draws recordings with replacement, scores every system on the same draws, and reports percentile intervals for each system and for the difference between two systems.

Specification identifier: `bootstrap/1`.

Status: standard percentile bootstrap (Efron and Tibshirani, *An Introduction
to the Bootstrap*, 1993) applied to `psds/1`, `event_f1/1` and `segment_f1/1`.

## Usage

```python
import sedmetrics as sm

references = [(r, 0, 1.0, 2.0) for r in range(20)]
recordings = {r: 10.0 for r in range(20)}
strong = [(r, 0, 1.0, 2.0) for r in range(18)]
weak = [(r, 0, 1.0, 2.0) for r in range(10)]

result = sm.bootstrap.event_f1(
    references, {"weak": weak, "strong": strong}, recordings=recordings, seed=0
)
print(result.systems["strong"])               # estimate, low, high
print(result.difference("strong", "weak"))    # paired difference
print(result.n_valid, result.config["draws"])
```

`bootstrap.psds` takes score tracks instead of events, and the PSDS options:
`sm.bootstrap.psds(references, {"a": scores_a, "b": scores_b},
recordings=recordings, **sm.psds.PSDS2)`. With a `Dataset`, pass
`dataset.references`, `dataset.durations`, and predictions through
`dataset.encode` or `dataset.encode_scores`.

## 1. Definition

Let the test set hold recordings $1, \dots, N$ and let $\theta_s$ be the metric
of system $s$ on all of them. Draw $b$ picks $N$ recordings independently and
uniformly with replacement. If recording $i$ is picked $w_i^{(b)}$ times, the
value $\theta_s^{(b)}$ is the metric of a dataset that contains recording $i$
exactly $w_i^{(b)}$ times, each copy as a separate recording.

All systems use the same $w^{(b)}$. The difference of two systems in draw $b$ is
$\theta_s^{(b)} - \theta_t^{(b)}$.

The interval at level $1 - \alpha$ (`confidence`, default 0.95) runs from the
$\alpha/2$ to the $1 - \alpha/2$ quantile of the valid draws, with linear
interpolation between order statistics. The estimate is the metric on all
recordings, not the mean of the draws.

## 2. Groups

Clips cut from one source file are not independent. `groups` maps every
recording to its source; whole groups are then drawn, as many as there are
groups. At least two groups are required.

## 3. Undefined values

- PSDS needs a reference event of every class. A draw without one has no PSDS.
- Event and segment ratios are undefined when their denominator is zero.

A draw in which any system is undefined is dropped for all systems, so the
comparison stays paired. `n_valid` counts the draws that remain; always report
it. With rare classes, dropping draws conditions the interval on test sets that
contain every class. If many draws are dropped, the test set is too small for
this interval.

## 4. Output

`BootstrapResult` holds `systems` (`estimate`, `low`, `high` per system),
`n_valid`, the valid `draws` per system, and `config`. `difference(a, b)`
returns the paired interval of `a` minus `b` with `fraction_positive`, the share
of valid draws above zero. `to_dict()` leaves out the draws and lists each pair
once.

`event_f1` and `segment_f1` take `statistic`: `"f1"` (default), `"precision"`,
`"recall"` or `"error_rate"`. The error rate is always pooled over classes.

## 5. Verification and complexity

- Rust tests compare every statistic with the metric computed on a dataset in
  which the recordings are really repeated: 1,200 random selections for PSDS1
  and PSDS2, 1,500 for event and segment ratios, with ties, empty recordings and
  undefined cases. PSDS agrees to `1e-9`; the counts are the same integers.
- The draws depend only on the seed and the draw index, not on the number of
  threads.
- PSDS runs the threshold sweep once per system and keeps the count changes per
  recording. A draw only adds them up again, which costs one pass over the
  changes. On an Apple M5 with 10 threads, 200 draws of two systems on 1,000
  clips of 500 frames and 10 classes took about 1 s including the sweeps.
- `sed_scores_eval` 0.0.4 has `bootstrapped_psds`, which leaves out a fifth of
  the clips at a time. That is a different procedure, so it is not used as a
  reference here.

## Limitations

- The intervals describe the test recordings for fixed outputs. They do not
  cover training seeds, checkpoint choice, annotation errors or a threshold
  tuned on the same data.
- Percentile intervals are approximate and can be too narrow with few
  recordings.
- Several comparisons need a correction, which is left to the caller.
