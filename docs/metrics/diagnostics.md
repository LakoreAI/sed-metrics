---
title: "Error analysis for sound event detection"
description: "Label every missed, split, merged, shifted, duplicated and confused event, with counts by class and by duration."
faq:
  - q: "Do the outcomes add up?"
    a: "Yes. Every reference and every prediction has exactly one outcome, so the counts sum to the number of events."
  - q: "Is this an established metric?"
    a: "No. The outcomes are defined by this library. Only the correct ones follow event F1."
---

# Event error analysis

`diagnostics.event_errors` says what went wrong with each event. It gives every reference and every prediction exactly one outcome, such as correct, boundary error, split, merged, wrong class or missed, and counts them overall, per class and per duration.

Specification identifier: `event_errors/1`.

Status: defined by this library. There is no reference implementation, so the
numbers are for analysis, not for comparison with published results.

## Usage

```python
import sedmetrics as sm

result = sm.diagnostics.event_errors(
    references=[(0, 0, 0.0, 10.0), (0, 1, 12.0, 14.0)],
    predictions=[(0, 0, 0.0, 3.0), (0, 0, 5.0, 10.0), (0, 2, 12.0, 14.0)],
    recordings={0: 20.0},
    duration_edges=[1.0, 5.0],
)
print(result["reference_outcomes"])   # ['fragmented', 'confused']
print(result["prediction_outcomes"])  # ['fragment', 'fragment', 'confused']
print(result["confusions"])
# [{'reference_class': 1, 'predicted_class': 2, 'count': 1}]
```

## 1. Outcomes

| Reference | Prediction | Meaning |
| --- | --- | --- |
| `correct` | `correct` | Matched under the collars |
| `boundary` | `boundary` | One reference and one prediction overlap, but miss the collars |
| `fragmented` | `fragment` | One reference overlaps several predictions |
| `merged` | `merge` | One prediction overlaps several references |
| `tangled` | `tangled` | Several references and several predictions overlap in one group |
| `covered` | | Overlaps only predictions that are matched to another reference |
| | `duplicate` | Overlaps only references that already have their match |
| `confused` | `confused` | Right time, wrong class |
| `missed` | `false_alarm` | None of the above |

## 2. Procedure

Each step looks only at the events the steps before it left.

1. Match with the collars of [event F1](event_f1.md). These are the `correct`
   events, and their number equals `n_correct` of `event.f1` with the same
   options.
2. Within one recording and class, connect every unmatched reference with every
   unmatched prediction that shares a positive amount of time with it. Each
   connected group is `boundary`, `fragmented`, `merged` or `tangled` by its
   number of references and predictions.
3. An unmatched event that overlaps only matched events of its class is
   `covered` or `duplicate`.
4. Among what is left in a recording, pairs of different classes with an
   intersection over union of at least `confusion_iou` (default 0.5) are
   `confused`. Pairs are taken one to one, highest intersection over union
   first; ties go to the earlier reference, then the earlier prediction in input
   order.
5. The rest is `missed` or `false_alarm`.

Events that only touch do not overlap.

## 3. Output

`references` and `predictions` count the outcomes and always list all of them.
`classes` repeats both per class. With `duration_edges`, `durations` does so for
events shorter than the first edge, between consecutive edges (lower edge
included), and from the last edge on; references are placed by their own
duration, predictions by theirs. `confusions` lists class pairs, most frequent
first. `boundary_errors` is the mean signed onset and offset difference,
prediction minus reference, over the `boundary` pairs. `reference_outcomes`,
`prediction_outcomes`, `correct_pairs`, `boundary_pairs` and `confused_pairs`
follow the input order, to look up single events.

## 4. Verification

Tests fix one hand-made example of every outcome. On random events they check
that the outcomes add up, that `correct` equals event F1, and that no `missed`
reference or `false_alarm` overlaps an event of its class.

## Limitations

- The outcomes depend on the collars and on `confusion_iou`; report both.
- Any positive overlap connects two events. A very long prediction can
  therefore turn many unrelated errors into one `merged` or `tangled` group.
- The matching has the most pairs possible, but other matchings can have as
  many. Which of two equal candidates is `correct` is then a convention.
