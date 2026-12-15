"""PSDS against a direct, threshold-by-threshold computation.

The core evaluates all thresholds with one incremental sweep. This oracle does
the opposite: for every distinct score it binarises the frames, forms the
detections, and tests DTC, GTC and CTTC straight from their definitions, then
builds the curves with plain loops. It shares no code or intermediate result
with the sweep, and it needs no third-party package, so it also runs where the
parity oracles cannot be installed.
"""

from __future__ import annotations

import math
import random

import pytest

import sedmetrics as sm

DECIMALS = 6


def rounded(value: float) -> float:
    return round(value * 10**DECIMALS) / 10**DECIMALS


def meets(covered: float, fraction: float, length: float) -> bool:
    return rounded(covered) >= rounded(fraction * length)


def merge(intervals):
    merged = []
    for onset, offset in sorted(intervals):
        if merged and onset <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], offset)
        else:
            merged.append([onset, offset])
    return [tuple(interval) for interval in merged]


def overlap(a, b):
    return max(min(a[1], b[1]) - max(a[0], b[0]), 0.0)


def covered_by(span, intervals):
    return sum(overlap(span, interval) for interval in intervals)


def runs(active, boundaries):
    found, start = [], None
    for frame, on in enumerate(active + [False]):
        if on and start is None:
            start = frame
        elif not on and start is not None:
            found.append((boundaries[start], boundaries[frame]))
            start = None
    return found


def staircase(tpr, efpr, max_x):
    points = sorted(zip(efpr, tpr))
    points = [p for p in points if p[0] <= max_x]
    if not points:
        return 0.0
    area = 0.0
    for index, (x, y) in enumerate(points):
        stop = points[index + 1][0] if index + 1 < len(points) else max_x
        area += y * (stop - x)
    return area / max_x


def step(efpr, tpr, x):
    value = 0.0
    for knot, height in zip(efpr, tpr):
        if knot <= x:
            value = height
    return value


def oracle(references, scores, recordings, *, dtc, gtc, cttc, alpha_ct, alpha_st, max_efpr):
    classes = sorted({c for _, c, _, _ in references})
    merged = {
        (r, c): merge([(on, off) for rr, cc, on, off in references if (rr, cc) == (r, c)])
        for r in recordings
        for c in classes
    }
    n_reference = {c: sum(len(merged[(r, c)]) for r in recordings) for c in classes}
    reference_duration = {
        c: sum(off - on for r in recordings for on, off in merged[(r, c)]) for c in classes
    }
    total = sum(recordings.values())
    per_class = {}
    for c in classes:
        thresholds = sorted({s for _, cols in scores.values() for s in cols[c]})
        points = []
        for threshold in thresholds:
            tps, fps = 0, 0
            cross = {other: 0 for other in classes if other != c}
            for r, (boundaries, cols) in scores.items():
                active = [s >= threshold for s in cols[c]]
                relevant_spans = []
                for span in runs(active, boundaries):
                    length = span[1] - span[0]
                    if meets(covered_by(span, merged[(r, c)]), dtc, length):
                        relevant_spans.append(span)
                        continue
                    fps += 1
                    if cttc is not None:
                        for other in cross:
                            if meets(covered_by(span, merged[(r, other)]), cttc, length):
                                cross[other] += 1
                for ref in merged[(r, c)]:
                    covered = sum(overlap(ref, span) for span in relevant_spans)
                    tps += meets(covered, gtc, ref[1] - ref[0])
            efpr = fps / total
            if alpha_ct > 0 and cross:
                rates = [cross[o] / max(reference_duration[o], 1e-12) for o in cross]
                efpr += alpha_ct * sum(rates) / len(rates)
            points.append((efpr * 3600.0, tps / n_reference[c]))
        points.append((0.0, 0.0))  # no detections
        points.sort()
        frontier, best = [], -math.inf
        for point in points:
            if point[1] > best:
                best = point[1]
                frontier.append(point)
        deduped = []
        for point in frontier:
            if deduped and deduped[-1][0] == point[0]:
                deduped[-1] = point
            else:
                deduped.append(point)
        deduped = [p for p in deduped if p[0] <= max_efpr]
        efpr = [p[0] for p in deduped]
        tpr = [p[1] for p in deduped]
        per_class[c] = (efpr, tpr, staircase(tpr, efpr, max_efpr))

    grid = sorted({x for efpr, _, _ in per_class.values() for x in efpr})
    effective = []
    for x in grid:
        values = [step(per_class[c][0], per_class[c][1], x) for c in classes]
        mean = sum(values) / len(values)
        std = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
        effective.append(max(mean - alpha_st * std, 0.0))
    if effective:
        effective.append(effective[-1])
        grid.append(max_efpr)
    return staircase(effective, grid, max_efpr), per_class


PROFILES = {
    "psds1": dict(dtc=0.7, gtc=0.7, cttc=None, alpha_ct=0.0, alpha_st=1.0, max_efpr=300.0),
    "psds2": dict(dtc=0.1, gtc=0.1, cttc=0.3, alpha_ct=0.5, alpha_st=1.0, max_efpr=300.0),
    "mixed": dict(dtc=0.5, gtc=0.3, cttc=0.5, alpha_ct=0.25, alpha_st=0.5, max_efpr=200.0),
}


def random_case(rng: random.Random):
    n_classes = rng.randint(1, 4)
    n_recordings = rng.randint(1, 4)
    frame = 0.25
    recordings, references, boundaries_of = {}, [], {}
    for r in range(n_recordings):
        frames = rng.randint(6, 24)
        recordings[r] = frames * frame
        boundaries_of[r] = [i * frame for i in range(frames + 1)]
        for c in range(n_classes):
            for _ in range(rng.randint(0, 3)):
                # Multiples of 0.05 are not exact in binary: this exercises rounding.
                onset = rng.randrange(0, int(recordings[r] * 20) - 2) / 20
                offset = min(onset + rng.randint(2, 40) / 20, recordings[r])
                if offset > onset:
                    references.append((r, c, onset, offset))
    for c in range(n_classes):  # every class needs a reference
        if not any(ref[1] == c for ref in references):
            references.append((0, c, 0.5, min(2.0, recordings[0])))

    # Scores follow the references with holes and leakage into other classes, so
    # that detections are partly right, partly wrong, and cross-trigger. Few
    # levels give many exact ties between frames.
    levels = rng.choice([3, 5, 17])
    follow = rng.choice([0.0, 0.6, 0.9])
    leak = rng.choice([0.0, 0.3])
    scores = {}
    for r, boundaries in boundaries_of.items():
        columns = {}
        for c in range(n_classes):
            column = []
            for frame_index in range(len(boundaries) - 1):
                centre = (boundaries[frame_index] + boundaries[frame_index + 1]) / 2
                value = rng.randrange(levels)
                for rr, cc, on, off in references:
                    if rr == r and on <= centre < off:
                        chance = follow if cc == c else leak
                        if rng.random() < chance:
                            value = levels + rng.randrange(levels)
                column.append(value / (2 * levels))
            columns[c] = column
        scores[r] = (boundaries, columns)
    return references, scores, recordings


@pytest.mark.parametrize("profile", sorted(PROFILES))
def test_psds_matches_the_threshold_by_threshold_oracle(profile: str) -> None:
    options = PROFILES[profile]
    rng = random.Random(f"psds-oracle-{profile}")
    for case in range(250):
        references, scores, recordings = random_case(rng)
        expected, per_class = oracle(references, scores, recordings, **options)
        result = sm.psds.psds(
            references,
            scores,
            recordings=recordings,
            dtc_threshold=options["dtc"],
            gtc_threshold=options["gtc"],
            cttc_threshold=options["cttc"],
            alpha_ct=options["alpha_ct"],
            alpha_st=options["alpha_st"],
            max_efpr=options["max_efpr"],
        )
        where = f"{profile} case {case}"
        assert result.psds == pytest.approx(expected, abs=1e-12), where
        for klass in result.classes:
            efpr, tpr, score = per_class[klass.class_id]
            assert klass.efpr == pytest.approx(efpr, abs=1e-9), where
            assert klass.tpr == pytest.approx(tpr, abs=1e-12), where
            assert klass.psds == pytest.approx(score, abs=1e-12), where
