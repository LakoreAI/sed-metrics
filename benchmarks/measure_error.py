#!/usr/bin/env python3
# /// script
# requires-python = "==3.10.*"
# dependencies = [
#   "sedmetrics==0.2.1",
#   "sed_eval==0.2.1",
#   "sed_scores_eval==0.0.4",
#   "psds_eval==0.5.3",
#   "scikit-learn==1.5.2",
#   "numpy==1.23.5",
#   "pandas==1.5.3",
#   "scipy==1.11.4",
#   "matplotlib==3.7.5",
#   "setuptools<81",
# ]
# ///
"""Measure how far SEDMetrics values are from other SED evaluation libraries.

References: sed_eval, sed_scores_eval, psds_eval and scikit-learn. Every input
is drawn at random or, with ``--scores``, read from the score tracks written by
``perturbation_study.py``. For each metric the report gives the number of
compared values, the mean and largest absolute difference, how many differ by
more than ``--tolerance`` and how many are defined on one side only.

    uv run benchmarks/measure_error.py --output errors.json
    uv run benchmarks/measure_error.py --output errors.json \
        --scores benchmarks/runs/scores/synthetic-urban-sed-test

psds_eval scores a fixed list of operating points. On the random cases the
scores have two decimals, so it is run twice: once with one operating point per
distinct score, which makes its curve exact, and once with the 50 thresholds
that DCASE recipes use.
"""

from __future__ import annotations

import argparse
import math
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm  # noqa: E402

warnings.filterwarnings("ignore")

DURATION = 20.0
FRAMES = 200
FRAME = DURATION / FRAMES
CLASSES = 3
NAMES = [f"c{c}" for c in range(CLASSES)]
THRESHOLD = 0.505  # between two score steps, so ">" and ">=" agree
DCASE_THRESHOLDS = np.linspace(0.01, 0.99, 50)


class Errors:
    """Differences per (reference library, metric)."""

    def __init__(self, tolerance: float) -> None:
        self.tolerance = tolerance
        self.rows: dict[tuple[str, str], dict] = {}

    def add(self, library: str, metric: str, ours, theirs, case: str) -> None:
        row = self.rows.setdefault((library, metric), {
            "library": library, "metric": metric, "values": 0, "sum_abs": 0.0,
            "max_abs": 0.0, "over_tolerance": 0, "sum_signed": 0.0,
            "one_side_undefined": 0, "worst": None, "undefined_example": None})
        ours = math.nan if ours is None else float(ours)
        theirs = math.nan if theirs is None else float(theirs)
        if math.isnan(ours) and math.isnan(theirs):
            difference = signed = 0.0
        elif math.isnan(ours) or math.isnan(theirs):
            row["one_side_undefined"] += 1
            row["undefined_example"] = {"case": case, "sedmetrics": str(ours),
                                        "reference": str(theirs)}
            return
        else:
            signed = ours - theirs
            difference = abs(signed)
        row["values"] += 1
        row["sum_abs"] += difference
        row["sum_signed"] += signed
        if difference > self.tolerance:
            row["over_tolerance"] += 1
        if difference > row["max_abs"]:
            row["max_abs"] = difference
            row["worst"] = {"case": case, "sedmetrics": ours, "reference": theirs}

    def table(self) -> list[dict]:
        out = []
        for key in sorted(self.rows):
            row = dict(self.rows[key])
            n = row["values"]
            row["mean_abs"] = row.pop("sum_abs") / n if n else None
            row["mean_signed"] = row.pop("sum_signed") / n if n else None
            out.append(row)
        return out


# ---------------------------------------------------------------- inputs


def random_case(seed: int, grid: float):
    """References, event predictions and score tracks for one seeded case.

    ``grid`` is the time step of event boundaries. A coarse grid puts many
    boundaries exactly on a collar or an intersection threshold.
    """
    rng = np.random.default_rng(seed)
    n_clips = int(rng.integers(2, 6))
    digits = 3 if grid < 0.01 else 1

    def event(r, c):
        onset = round(round(rng.uniform(0.0, DURATION - 4.0) / grid) * grid, digits)
        length = round(max(grid, round(rng.uniform(0.2, 3.5) / grid) * grid), digits)
        return (r, c, onset, round(onset + length, digits))

    references = [event(r, c) for r in range(n_clips) for c in range(CLASSES)
                  for _ in range(int(rng.integers(1, 5)))]

    predictions = []
    for r, c, onset, offset in references:
        if rng.random() < 0.15:
            continue
        start = round(max(0.0, onset + round(rng.uniform(-0.5, 0.5) / grid) * grid), digits)
        end = round(min(DURATION, offset + round(rng.uniform(-0.6, 0.6) / grid) * grid), digits)
        if end <= start:
            continue
        k = int(rng.integers(CLASSES)) if rng.random() < 0.15 else c
        predictions.append((r, k, start, end))
    for _ in range(int(rng.integers(0, 3 * n_clips))):
        predictions.append(event(int(rng.integers(n_clips)), int(rng.integers(CLASSES))))

    def tracks():
        scores = rng.uniform(0.0, 0.6, size=(CLASSES, n_clips, FRAMES))
        centres = (np.arange(FRAMES) + 0.5) * FRAME
        for r, c, onset, offset in references:
            if rng.random() < 0.15:
                continue
            shift = rng.uniform(-0.4, 0.4)
            active = (centres >= onset + shift) & (centres < offset + shift + rng.uniform(-0.4, 0.4))
            level = rng.uniform(0.35, 0.95)
            scores[c, r, active] = level + rng.uniform(-0.15, 0.05, active.sum())
        return np.round(np.clip(scores, 0.0, 1.0), 2)

    return {"n_clips": n_clips, "references": references, "predictions": predictions,
            "scores": tracks(), "scores_b": tracks()}


def boundaries() -> list[float]:
    return [i / (FRAMES / DURATION) for i in range(FRAMES + 1)]


def our_tracks(scores: np.ndarray) -> dict:
    edges = boundaries()
    return {r: (edges, {c: scores[c, r].tolist() for c in range(scores.shape[0])})
            for r in range(scores.shape[1])}


def their_frames(scores: np.ndarray, edges_of, ids, names) -> dict:
    import pandas as pd

    out = {}
    for r, clip in enumerate(ids):
        edges = edges_of(r)
        data = {"onset": edges[:-1], "offset": edges[1:]}
        for c, label in enumerate(names):
            data[label] = scores[c, r, : len(edges) - 1].astype(np.float64)
        out[clip] = pd.DataFrame(data)
    return out


def decode(scores: np.ndarray, threshold: float, edges_of) -> list[tuple]:
    """Runs of frames with score > threshold, as events."""
    events = []
    for c in range(scores.shape[0]):
        for r in range(scores.shape[1]):
            edges = edges_of(r)
            active = np.concatenate([[0], scores[c, r, : len(edges) - 1] > threshold, [0]])
            change = np.diff(active.astype(np.int8))
            for a, b in zip(np.nonzero(change == 1)[0], np.nonzero(change == -1)[0]):
                events.append((r, c, edges[a], edges[b]))
    return events


def ground_truth(references, ids, names) -> dict:
    truth = {clip: [] for clip in ids}
    for r, c, onset, offset in references:
        truth[ids[r]].append((onset, offset, names[c]))
    return truth


# ---------------------------------------------------------------- comparisons


def sed_eval_lists(events, ids, names):
    out = defaultdict(list)
    for r, c, onset, offset in events:
        out[r].append({"filename": ids[r], "event_label": names[c],
                       "onset": onset, "offset": offset})
    return out


def against_sed_eval(errors, case, references, predictions, durations, ids, names):
    import sed_eval
    import sedmetrics as sm

    recordings = dict(enumerate(durations))
    a, b = sed_eval_lists(references, ids, names), sed_eval_lists(predictions, ids, names)

    event = sed_eval.sound_event.EventBasedMetrics(
        event_label_list=names, t_collar=0.2, percentage_of_length=0.2,
        evaluate_onset=True, evaluate_offset=True, event_matching_type="optimal")
    segment = sed_eval.sound_event.SegmentBasedMetrics(
        event_label_list=names, time_resolution=1.0)
    for r, duration in enumerate(durations):
        event.evaluate(reference_event_list=a[r], estimated_event_list=b[r])
        segment.evaluate(a[r], b[r], evaluated_length_seconds=duration)

    def put(metric, ours, theirs):
        errors.add("sed_eval", metric, ours, theirs, case)

    for prefix, theirs, module in (("event", event, sm.event), ("segment", segment, sm.segment)):
        ours = module.f1(references, predictions, recordings=recordings)
        macro = module.f1(references, predictions, recordings=recordings, average="macro")
        scores, rates = theirs.overall_f_measure(), theirs.overall_error_rate()
        put(f"{prefix}: precision (micro)", ours.precision, scores["precision"])
        put(f"{prefix}: recall (micro)", ours.recall, scores["recall"])
        put(f"{prefix}: F1 (micro)", ours.f1, scores["f_measure"])
        average = theirs.results_class_wise_average_metrics()["f_measure"]
        put(f"{prefix}: precision (macro)", macro.precision, average["precision"])
        put(f"{prefix}: recall (macro)", macro.recall, average["recall"])
        put(f"{prefix}: F1 (macro)", macro.f1, average["f_measure"])
        for name in ("error_rate", "substitution_rate", "deletion_rate", "insertion_rate"):
            put(f"{prefix}: {name}", getattr(ours, name), rates[name])
        by_class = {item.class_id: item for item in ours.classes}
        for c, label in enumerate(names):
            item = by_class.get(c)
            row = theirs.class_wise[label]
            if prefix == "event":
                pairs = (("Ntp", "n_correct"), ("Nfp", "n_insertions"), ("Nfn", "n_deletions"))
            else:
                pairs = (("Ntp", "n_true_positive"), ("Nfp", "n_false_positive"),
                         ("Nfn", "n_false_negative"))
            for key, field in pairs:
                put(f"{prefix}: per-class counts", getattr(item, field) if item else 0, row[key])
            wise = theirs.class_wise_f_measure(event_label=label)
            put(f"{prefix}: per-class F1", item.f1 if item else None, wise["f_measure"])
        if prefix == "event":
            put("event: true positives", ours.n_correct, theirs.overall["Ntp"])
            put("event: substitutions", ours.n_substitutions, theirs.overall["Nsubs"])
        else:
            for field, key in (("n_true_positive", "Ntp"), ("n_false_positive", "Nfp"),
                               ("n_false_negative", "Nfn")):
                put("segment: overall counts", getattr(ours, field), theirs.overall[key])


def against_sed_scores_eval(errors, case, references, scores, durations, edges_of, ids, names,
                            threshold, other_scores=None, tracks=None):
    import sed_scores_eval as sse
    import sedmetrics as sm

    recordings = dict(enumerate(durations))
    merged = cm.merge_references(references)
    truth = ground_truth(merged, ids, names)
    lengths = dict(zip(ids, durations))
    frames = their_frames(scores, edges_of, ids, names)
    tracks = tracks or our_tracks(scores)
    predicted = decode(scores, threshold, edges_of)
    by_clip = defaultdict(list)
    for event in merged:
        by_clip[event[0]].append(event)

    def put(metric, ours, theirs):
        errors.add("sed_scores_eval", metric, ours, theirs, case)

    def put_f(prefix, ours, theirs):
        f, precision, recall = theirs[0], theirs[1], theirs[2]
        put(f"{prefix}: precision (micro)", ours.precision, precision["micro_average"])
        put(f"{prefix}: recall (micro)", ours.recall, recall["micro_average"])
        put(f"{prefix}: F1 (micro)", ours.f1, f["micro_average"])
        by_class = {item.class_id: item for item in ours.classes}
        for c, label in enumerate(names):
            put(f"{prefix}: per-class F1", by_class[c].f1 if c in by_class else None, f[label])

    collar = sse.collar_based.fscore(frames, truth, threshold, onset_collar=0.2,
                                     offset_collar=0.2, offset_collar_rate=0.2)
    put_f("collar event", sm.event.f1(merged, predicted, recordings=recordings), collar)
    # sed_scores_eval rounds each collar excess to 6 decimals; SEDMetrics compares
    # exactly. A 1 ns slack shows whether that rounding is the whole difference.
    slack = sm.event.f1(merged, predicted, recordings=recordings, onset_collar=0.2 + 1e-9,
                        offset_collar=0.2 + 1e-9, offset_ratio=0.2 + 1e-10)
    errors.add("sed_scores_eval", "collar event: F1 (micro), collars + 1 ns",
               slack.f1, collar[0]["micro_average"], case)
    put_f("segment",
          sm.segment.f1(merged, predicted, recordings=recordings),
          sse.segment_based.fscore(frames, truth, lengths, threshold, segment_length=1.0))

    ranking = sm.segment.ap_auroc(merged, tracks, recordings=recordings)
    for metric, function, key in (
            ("segment AP", sse.segment_based.average_precision, "average_precision"),
            ("segment AUROC", sse.segment_based.auroc, "auroc")):
        theirs = function(frames, truth, lengths, segment_length=1.0)[0]
        for c, label in enumerate(names):
            put(metric, ranking["classes"][c][key], theirs[label])
    # A third implementation of the two ranking measures on the same segments.
    from sklearn.metrics import average_precision_score, roc_auc_score
    for c in range(len(names)):
        labels, values = [], []
        for r, duration in enumerate(durations):
            edges = np.asarray(edges_of(r))
            for start in range(math.ceil(duration)):
                labels.append(any(k == c and i == r and on < start + 1 and off > start
                                  for i, k, on, off in by_clip[r]))
                inside = (edges[:-1] < start + 1) & (edges[1:] > start)
                values.append(scores[c, r, : len(inside)][inside].max())
        errors.add("scikit-learn", "segment AP", ranking["classes"][c]["average_precision"],
                   average_precision_score(labels, values), case)
        errors.add("scikit-learn", "segment AUROC", ranking["classes"][c]["auroc"],
                   roc_auc_score(labels, values), case)

    for profile, options in cm.PSDS_PROFILES.items():
        theirs = sse.intersection_based.psds(
            frames, truth, lengths, alpha_st=1.0, unit_of_time="hour", max_efpr=100.0,
            num_jobs=1, **options)
        ours = sm.psds.psds(merged, tracks, recordings=recordings, **options)
        put(profile.upper(), ours.psds, theirs[0])
        for item in ours.classes:
            put(f"{profile.upper()} per class", item.psds, theirs[1][names[item.class_id]])
        if other_scores is not None:
            second = their_frames(other_scores, edges_of, ids, names)
            theirs = sse.intersection_based.postprocessing_independent_psds(
                scores=None, ground_truth=truth, audio_durations=lengths,
                postprocessing_functions=None, scores_processed=[frames, second],
                alpha_st=1.0, unit_of_time="hour", max_efpr=100.0, num_jobs=2, **options)
            ours = sm.psds.pipsds(merged, {"a": tracks, "b": our_tracks(other_scores)},
                                  recordings=recordings, **options)
            put(f"pi{profile.upper()}", ours.psds, theirs[0])

    for dtc in (0.1, 0.7):
        ours = sm.psds.fscore(merged, tracks, recordings=recordings, threshold=threshold,
                              dtc_threshold=dtc, gtc_threshold=dtc)
        f = sse.intersection_based.fscore(frames, truth, threshold,
                                          dtc_threshold=dtc, gtc_threshold=dtc)[0]
        put("intersection F1 (micro)", ours["f1"], f["micro_average"])
        put("intersection F1 (macro)", ours["macro_f1"], f["macro_average"])


def psds_eval_values(references, scores, thresholds, durations, edges_of, ids, names, profile):
    """PSDS and its per-class areas from psds_eval at the given thresholds."""
    import pandas as pd
    from psds_eval import PSDSEval

    options = cm.PSDS_PROFILES[profile]
    columns = ["filename", "onset", "offset", "event_label"]
    truth = pd.DataFrame(
        [(ids[r], onset, offset, names[c]) for r, c, onset, offset in
         cm.merge_references(references)], columns=columns)
    meta = pd.DataFrame({"filename": ids, "duration": durations})
    evaluation = PSDSEval(
        dtc_threshold=options["dtc_threshold"], gtc_threshold=options["gtc_threshold"],
        # psds_eval requires a value here; it has no effect while alpha_ct is 0.
        cttc_threshold=options["cttc_threshold"] or 0.3,
        ground_truth=truth, metadata=meta, class_names=names)
    for threshold in thresholds:
        events = decode(scores, threshold, edges_of)
        evaluation.add_operating_point(pd.DataFrame(
            [(ids[r], onset, offset, names[c]) for r, c, onset, offset in events],
            columns=columns))
    result = evaluation.psds(alpha_ct=options["alpha_ct"], alpha_st=1.0, max_efpr=100.0)
    return evaluation, float(result.value)


def against_psds_eval(errors, case, references, scores, durations, edges_of, ids, names,
                      exact: bool, tracks=None):
    import pandas as pd
    import sedmetrics as sm

    recordings = dict(enumerate(durations))
    merged = cm.merge_references(references)
    tracks = tracks or our_tracks(scores)
    modes = [("psds_eval (50 thresholds)", DCASE_THRESHOLDS)]
    if exact:
        steps = np.unique(scores)
        modes.insert(0, ("psds_eval (every threshold)", steps - 0.005))
        # The one extra point marks every frame active.
        modes.append(("psds_eval (50 thresholds and one below all scores)",
                      np.concatenate([[-0.005], DCASE_THRESHOLDS])))
    for profile, options in cm.PSDS_PROFILES.items():
        ours = sm.psds.psds(merged, tracks, recordings=recordings, **options).psds
        for library, thresholds in modes:
            evaluation, value = psds_eval_values(
                references, scores, thresholds, durations, edges_of, ids, names, profile)
            errors.add(library, profile.upper(), ours, value, case)
        # One operating point: intersection F1.
        columns = ["filename", "onset", "offset", "event_label"]
        events = pd.DataFrame(
            [(ids[r], onset, offset, names[c]) for r, c, onset, offset in
             decode(scores, THRESHOLD, edges_of)], columns=columns)
        macro, _ = evaluation.compute_macro_f_score(events)
        mine = sm.psds.fscore(merged, tracks, recordings=recordings, threshold=THRESHOLD,
                              dtc_threshold=options["dtc_threshold"],
                              gtc_threshold=options["gtc_threshold"])
        # psds_eval counts cross-triggers differently in this score only when
        # CTTC applies, so each profile is listed on its own.
        errors.add("psds_eval (one threshold)",
                   f"intersection F1 macro, {profile.upper()} criteria",
                   mine["macro_f1"], macro, case)


def against_sklearn(errors, case, references, scores, durations):
    import sedmetrics as sm
    from sklearn.metrics import (average_precision_score, brier_score_loss,
                                 precision_recall_fscore_support, roc_auc_score)

    recordings = dict(enumerate(durations))
    tracks = our_tracks(scores)
    edges = np.asarray(boundaries())
    labels = np.zeros(scores.shape, dtype=bool)
    for r, c, onset, offset in references:
        labels[c, r] |= (np.minimum(edges[1:], offset) - np.maximum(edges[:-1], onset)) > 0
    for weighting in ("frame", "duration"):
        ours = sm.frame.events(references, tracks, recordings=recordings,
                               threshold=THRESHOLD, weighting=weighting)
        groups = [(ours["classes"][c], labels[c].ravel(), scores[c].ravel())
                  for c in range(CLASSES)]
        groups.append((ours["micro"], labels.ravel(), scores.ravel()))
        for result, y, s in groups:
            weight = None if weighting == "frame" else np.tile(np.diff(edges), len(y) // FRAMES)
            precision, recall, f1, _ = precision_recall_fscore_support(
                y, s >= THRESHOLD, average="binary", sample_weight=weight, zero_division=0)
            for metric, theirs in (
                    ("precision", precision), ("recall", recall), ("f1", f1),
                    ("average_precision", average_precision_score(y, s, sample_weight=weight)),
                    ("auroc", roc_auc_score(y, s, sample_weight=weight))):
                errors.add("scikit-learn", f"frame {metric}", result[metric], theirs, case)
    for c in range(CLASSES):
        y, s = labels[c].ravel().astype(float), scores[c].ravel()
        errors.add("scikit-learn", "Brier score",
                   sm.frame.brier(y.tolist(), s.tolist())["brier"],
                   brier_score_loss(y, s), case)


# ---------------------------------------------------------------- runs


def run_random(errors, cases: int, psds_cases: int, grid: float, label: str) -> None:
    edges = boundaries()
    for seed in range(cases):
        data = random_case(seed, grid)
        case = f"{label} seed {seed}"
        n = data["n_clips"]
        durations = [DURATION] * n
        ids = [f"clip{r}" for r in range(n)]
        refs, scores = data["references"], data["scores"]
        against_sed_eval(errors, case, refs, data["predictions"], durations, ids, NAMES)
        against_sed_scores_eval(errors, case, refs, scores, durations, lambda r: edges,
                                ids, NAMES, THRESHOLD, other_scores=data["scores_b"])
        against_sklearn(errors, case, refs, scores, durations)
        if seed < psds_cases:
            against_psds_eval(errors, case, refs, scores, durations, lambda r: edges,
                              ids, NAMES, exact=True)
        if (seed + 1) % 25 == 0:
            cm.log(f"{label}: {seed + 1}/{cases} cases")


def run_saved(errors, directory: Path, psds_eval_clips: int, save) -> None:
    meta = cm.read_json(directory / "meta.json")
    names, durations, ids = meta["classes"], meta["durations"], meta["ids"]
    references = [tuple(r) for r in meta["references"]]
    threshold = meta.get("threshold", 0.25)

    def edges_of(r):
        return cm.frame_boundaries(durations[r])

    for path in sorted(directory.glob("*.npy")):
        if path.stem.endswith(".part"):
            continue
        scores = np.load(path).astype(np.float32)
        tracks = cm.score_tracks(scores, durations)
        case = path.stem
        predicted = decode(scores, threshold, edges_of)
        against_sed_eval(errors, case, references, predicted, durations, ids, names)
        against_sed_scores_eval(errors, case, references, scores, durations, edges_of, ids,
                                names, threshold, tracks=tracks)
        # psds_eval joins every detection with every reference of its clip, which
        # needs many gigabytes at low thresholds on the full set, so both sides
        # score the first clips only.
        n = min(psds_eval_clips, len(durations))
        if n:
            against_psds_eval(errors, case, [e for e in references if e[0] < n],
                              scores[:, :n], durations[:n], edges_of, ids[:n], names,
                              exact=False, tracks=cm.score_tracks(scores[:, :n], durations[:n]))
        save()
        cm.log(f"saved tracks: {case} done")


def report(title: str, rows: list[dict]) -> None:
    print(f"\n## {title}\n")
    print("| Reference | Metric | Values | Mean abs | Max abs | Over tol. | One side undefined |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        mean = "-" if row["mean_abs"] is None else f"{row['mean_abs']:.2e}"
        print(f"| {row['library']} | {row['metric']} | {row['values']} | {mean} | "
              f"{row['max_abs']:.2e} | {row['over_tolerance']} | {row['one_side_undefined']} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--cases", type=int, default=200, help="random cases per time grid")
    parser.add_argument("--psds-eval-cases", type=int, default=30,
                        help="how many of them are also scored with psds_eval")
    parser.add_argument("--scores", type=Path, help="directory of saved score tracks")
    parser.add_argument("--psds-eval-clips", type=int, default=300,
                        help="clips of each saved track that psds_eval scores")
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    groups = {}

    def save(title: str, errors: Errors) -> None:
        # Written after every group and saved track, so a stopped run keeps them.
        groups[title] = errors.table()
        cm.write_json(args.output, {
            "tolerance": args.tolerance, "cases": args.cases,
            "psds_eval_cases": args.psds_eval_cases,
            "psds_eval_clips": args.psds_eval_clips, "groups": groups})

    if args.cases:
        for label, grid in (("millisecond times", 0.001), ("0.1 s grid", 0.1)):
            errors = Errors(args.tolerance)
            run_random(errors, args.cases, args.psds_eval_cases, grid, label)
            save(f"Random cases, {label}", errors)
    if args.scores:
        errors = Errors(args.tolerance)
        run_saved(errors, args.scores, args.psds_eval_clips,
                  lambda: save("Saved score tracks", errors))
    for title, rows in groups.items():
        report(title, rows)


if __name__ == "__main__":
    main()
