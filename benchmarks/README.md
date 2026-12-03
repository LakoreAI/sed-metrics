# Metric checks

Three scripts that check the metric algorithms: their values against the
reference toolkits, how they react to controlled errors, and what they cost.
Each declares its own dependencies, so [`uv`](https://docs.astral.sh/uv/) can run
it directly; `common.py` holds the shared helpers. Outputs go to
`benchmarks/runs/`, which git ignores. No detector model is involved anywhere:
every score track is built from annotations or drawn at random.

| Script | What it does |
| --- | --- |
| `perturbation_study.py` | Scores synthetic detectors that each contain one error |
| `check_parity.py` | Compares scores and running times with `sed_eval`, `sed_scores_eval` and scikit-learn |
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
