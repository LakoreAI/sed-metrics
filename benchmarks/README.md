# Metric checks

Four scripts that check the metric algorithms: their values against the
reference toolkits, how they react to controlled errors, and what they cost.
Each declares its own dependencies, so [`uv`](https://docs.astral.sh/uv/) can run
it directly; `common.py` holds the shared helpers. Outputs go to
`benchmarks/runs/`, which git ignores. No detector model is involved anywhere:
every score track is built from annotations or drawn at random.

| Script | What it does |
| --- | --- |
| `perturbation_study.py` | Scores synthetic detectors that each contain one error |
| `check_parity.py` | Compares scores and running times with `sed_eval`, `sed_scores_eval` and scikit-learn |
| `measure_error.py` | Measures the difference from `sed_eval`, `sed_scores_eval`, `psds_eval` and scikit-learn, metric by metric |
| `psds_scaling.py` | Times PSDS and measures peak memory as the class count grows |

To measure a local build instead of the published package, run a script with a
Python that has that build installed (`python -I benchmarks/<script>.py ...`).

## Synthetic detectors and the cross-check

`perturbation_study.py` needs the extracted `URBAN-SED_v2.0.0` directory
(CC BY 4.0). It writes score tracks built from the test annotations, one file
per error, together with the annotations they were built from. `check_parity.py`
reads those files, so it no longer needs the dataset.

```bash
uv run benchmarks/perturbation_study.py --urban-sed DIR
uv run benchmarks/check_parity.py \
  --scores benchmarks/runs/scores/synthetic-urban-sed-test --repeats 5 \
  --output benchmarks/runs/results/parity-synthetic.json
```

`--repeats` times every variant several times; the compared values come from the
first run, and a repeated run that gives different values stops the script.

## Differences from other libraries

```bash
uv run benchmarks/measure_error.py --output benchmarks/runs/results/errors.json \
  --scores benchmarks/runs/scores/synthetic-urban-sed-test
```

It scores random cases, one set with millisecond times and one on a 0.1 s grid,
and optionally the saved score tracks (`psds_eval` on their first 300 clips,
because its memory use on all 2000 is very large). For each metric and reference library it
reports the mean and largest absolute difference. These differences are expected:

- Collar event scores differ from `sed_scores_eval`, mostly on the 0.1 s grid,
  because it rounds collar excesses to 6 decimals. A row with a 1 ns slack on
  the collars shows the effect of removing that rounding difference.
- Segment AUROC differs from `sed_scores_eval` 0.0.4, which re-sorts its ROC
  points with an unstable sort. The scikit-learn row is the independent check.
- `psds_eval` only sees the operating points it is given. With one per distinct
  score it can be compared exactly; with 50 thresholds the difference is the
  cost of the approximation. The random clips are dense enough that the point
  with every frame active passes the PSDS2 criteria, so missing that one point
  moves PSDS2 a lot there.
- `psds_eval` does not round the DTC, GTC and CTTC sums, so on the 0.1 s grid a
  few cases that sit exactly on a threshold differ even with every threshold.
- The macro intersection F1 of `psds_eval` (`compute_macro_f_score`) leaves a
  class without a true positive out of the mean; `sedmetrics` and
  `sed_scores_eval` count it as 0.

## PSDS cost against the number of classes

```bash
uv run benchmarks/psds_scaling.py --repeats 5 \
  --output benchmarks/runs/results/scaling.json
```

Synthetic scores on 100 clips of 250 frames with two reference events per clip,
at 10, 25, 50 and 100 classes. `random` scores give PSDS 0 in both tools;
`structured` scores raise the frames inside each reference, so PSDS is above 0.
Every run is a fresh process, and peak memory covers the whole process.

## Things that change the numbers

- URBAN-SED annotates overlapping events of one class. Frame scores cannot
  separate them, so event F1 has an error-free value below 1.
- PSDS here uses references with those events merged, as `sed_scores_eval`
  requires. `sedmetrics` merges them itself, so its PSDS is the same either way.
- Some offsets are stored as `10.000000000000002`. Times are rounded to
  microseconds so that they do not open an eleventh segment.
