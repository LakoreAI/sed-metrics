---
title: "Dataset adapters and the command line"
description: "Load URBAN-SED, AudioSet Strong or any TSV or CSV event table into a validated dataset, and evaluate events or scores from the command line."
faq:
  - q: "Are clips without events kept?"
    a: "Yes. They stay in the dataset durations, so false alarms on them and their exposure still count."
---

# Dataset adapters

Dataset adapters load URBAN-SED v2.0.0, AudioSet Strong and generic event tables into a validated `sedmetrics.Dataset` with class names, recording durations and integer ids.

Adapters turn on-disk reference data into a `sedmetrics.Dataset`: validated
reference events with stable integer ids, recording durations, a class
vocabulary and human-readable names. They are separate from the metrics, so the
core never depends on pandas, pyarrow or a file layout.

```python
import sedmetrics as sm

dataset = sm.adapters.load_urban_sed("data/raw/URBAN-SED_v2.0.0.tar.gz", split="test")
# One (recording, class, onset, offset) tuple per detection, by name or id.
predictions = [("soundscape_test_bimodal0", "siren", 1.05, 2.45)]
result = dataset.event_f1(predictions)
print(result.f1, result.n_correct, result.n_insertions, result.n_deletions)
```

`Dataset.event_f1` forwards to `sm.event.f1` with the dataset's recording
durations, so events outside their recording are rejected rather than clipped.

## Names, reports and the command line

Predictions can use the dataset's class and recording names. Continuing from the
example above:

```python
print(dataset.recording_names[0])  # the name of recording id 0
print(dataset.event_f1(predictions, average="macro").f1)
print(dataset.segment_f1(predictions, segment_length=1.0).error_rate)
```

`sedmetrics.report` writes a JSON report of event and segment metrics:

```python
report = sm.report.evaluate(dataset, predictions, metrics=["event_f1", "segment_f1"])
sm.report.write_report(report, "results/run.json")
```

The same report is available from the command line, with predictions in a TSV or
CSV table:

```bash
sedmetrics evaluate --dataset urban-sed --root data/raw/URBAN-SED_v2.0.0.tar.gz \
    --predictions preds.tsv --out results/run.json
```

For any other dataset, give the references and durations as tables, and score
tracks as files to add PSDS:

```bash
sedmetrics evaluate --dataset table --references validation.tsv \
    --durations validation_durations.tsv --predictions preds.tsv \
    --scores scores/ --fit-scores 0.1 --psds-profile psds2 --out results/run.json
```

`--scores` names a directory with one tab-separated file per recording, as
`sed_scores_eval` writes them: columns `onset`, `offset` and one per class, one
row per frame, each frame starting where the last one ended. The file is named
after the recording, with or without the audio extension (`a.tsv` for `a.wav`).
Every evaluated recording and class needs scores, and every scored class a
reference event. `--fit-scores` cuts or extends tracks to the recording duration
as described in [post-processing](postprocessing.md#fit-track-ends).

Without `--metrics`, the command computes event and segment metrics when it gets
`--predictions` and PSDS when it gets `--scores`. Invalid input ends with exit
code 2 and a message. Model checkpoints are not read.

## Strictness

Adapters never skip data silently. A malformed annotation row, a missing
duration, a non-finite timestamp or an unknown split raises `ValueError` with
the file and row. The only files ignored are macOS AppleDouble resource forks
(`._*.txt`, `.DS_Store`), which are archive metadata rather than annotations.

## Event tables

`load_event_table(references, durations)` reads two TSV or CSV files, the layout
of the DCASE Task 4 (DESED) metadata:

| filename | onset | offset | event_label |
| --- | --- | --- | --- |
| a.wav | 1.0 | 2.0 | Speech |
| b.wav | | | |

| filename | duration |
| --- | --- |
| a.wav | 10.0 |
| b.wav | 9.6 |

- Column names follow the prediction tables: `filename`, `recording`,
  `recording_id` or `clip`; `event_label`, `label`, `class` or `class_id`; and so
  on. The duration column is `duration`, in seconds.
- The durations list every evaluated recording. A reference to another recording
  raises. A reference row with only a recording marks it as empty.
- Recording and class ids follow the sorted names.
- An event that ends after its recording raises. `max_overrun` accepts up to that
  many seconds and extends the recording to the end of the event.

## URBAN-SED v2.0.0

Input: the extracted release directory (containing `annotations/`) or the
official `URBAN-SED_v2.0.0.tar.gz`.

- Annotation files are `annotations/<split>/<clip>.txt` with tab-separated
  `onset<TAB>offset<TAB>label` rows; the loader accepts `train`, `test`,
  `validate` or `all`.
- Recording ids follow the sorted `split/clip` key, so within one split they
  follow clip names, and with `split="all"` they follow split first.
  `recording_names` holds the clip stem. Without `limit`, ids are stable across
  runs and independent of filesystem order. A clip stem that appears in two
  splits is rejected.
- The class vocabulary is the sorted set of labels in the loaded cohort; ids can
  therefore shift when `limit` is used.
- Clips without events are kept. They appear in `dataset.durations` and can
  be predicted on; that matters for false-alarm and exposure analysis.
- Duration: `clip_duration` (default 10 s) is a documented convention, not read
  from the audio. Some URBAN-SED rows end at `10.000000000000002` for a 10 s
  clip. If an annotation ends later than the nominal duration, the clip duration
  is extended to that offset instead of truncating the annotation. An offset more
  than 1 s past the duration raises.
- Reading the `.tar.gz` streams the archive and stops at the end of the
  `annotations/` tree, so the 6.6 GB of audio is not decompressed. This relies
  on the official layout, which stores annotations before audio; extract the
  archive if you have a re-ordered copy.

## AudioSet strong

Input: a directory of `*.parquet` batches (for example CLAPv2's
`audioset_strong` export) or a single file. Requires `pyarrow`
(`pip install "sedmetrics[data]"`).

Used columns:

- `audio_len`: decoded audio duration in seconds.
- `raw_text`: list of header lines; the loader reads the line starting with
  `Strong events:`, whose entries look like
  `(0.000s - 1.435s) Male speech, man speaking (/m/05zppz)`.

Mapping decisions:

- Classes are keyed by ontology id (`/m/...`), not display name. Two ids can
  share a display name; `Dataset.class_id` then refuses the ambiguous name and
  asks for the id.
- Recording ids follow file order and row order; names are
  `"<file stem>#<row>"`. There is no clip identifier in the parquet batches, so
  ids are positional, not content-derived.
- A null `audio_len` or `raw_text` raises with the file and row.
- Duration comes from `audio_len`, except that a clip whose annotations end
  later gets the latest annotated offset as its duration. Annotations are on the
  original segment timeline, and roughly 10 % of the sampled rows end up to
  0.43 s past the decoded audio; truncating them would discard labelled audio.
  A row more than 1 s past its duration is treated as corrupt and raises.

- Rows without a `Strong events:` line are empty clips and are kept.

## Limits and subsampling

The URBAN-SED and AudioSet loaders accept `limit=<n>` to load the first `n`
recordings. This is for smoke tests: because class ids are assigned from the loaded cohort, a limited
dataset has a different vocabulary than the full one. Never compare results
computed on different `limit` values.

Both URBAN-SED sources select the first clips in name order, so a directory and
the archive give the same subset.

## Verification status

The adapters are covered by unit tests (parsing, ids, durations, empty clips,
metadata files, archives), by a test that reads files written by
`sed_scores_eval` 0.0.4 and compares PSDS, and by parity tests that run the
loaded data through both SEDMetrics and `sed_eval` 0.2.1. Current parity runs use 120 URBAN-SED test
clips (638 reference events, 10 classes) and 60 AudioSet strong clips
(625 reference events, 86 classes), with synthetic predictions derived from the
references. URBAN-SED labels are used as distributed; no split or label
cleaning is applied. The event-table loader was also run by hand on the DESED
public evaluation metadata (692 clips, 2,765 events), with durations read from
the audio files; event F1 of synthetic predictions equals `sed_eval`.
