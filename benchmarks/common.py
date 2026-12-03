"""Shared helpers for the benchmark scripts: data preparation and score tracks.

Score tracks here are 10 s clips in 250 frames of 40 ms, as built by
``perturbation_study.py``.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

CLIP_SECONDS = 10.0
N_FRAMES = 250
FRAME_SECONDS = CLIP_SECONDS / N_FRAMES

URBAN_SED_CLASSES = (
    "air_conditioner", "car_horn", "children_playing", "dog_bark", "drilling",
    "engine_idling", "gun_shot", "jackhammer", "siren", "street_music",
)

PSDS_PROFILES = {
    "psds1": dict(dtc_threshold=0.7, gtc_threshold=0.7, cttc_threshold=None, alpha_ct=0.0),
    "psds2": dict(dtc_threshold=0.1, gtc_threshold=0.1, cttc_threshold=0.3, alpha_ct=0.5),
}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=False) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def frame_boundaries(duration: float) -> list[float]:
    """Frame edges of 40 ms frames, ending exactly at ``duration``."""
    n = min(N_FRAMES, max(1, math.ceil(duration / FRAME_SECONDS - 1e-9)))
    return [i / (N_FRAMES / CLIP_SECONDS) for i in range(n)] + [duration]


def prepare_urban_sed(root: Path, split: str, limit: int | None = None) -> dict:
    """URBAN-SED annotations of one split, with classes in alphabetical order."""
    from sedmetrics.adapters import load_urban_sed

    dataset = load_urban_sed(root, split=split, limit=limit)
    names = sorted(dataset.class_names.values())
    if tuple(names) != URBAN_SED_CLASSES:
        raise SystemExit(f"unexpected URBAN-SED classes: {names}")
    class_index = {class_id: names.index(name) for class_id, name in dataset.class_names.items()}
    ids = [dataset.recording_names[i] for i in range(len(dataset.recording_names))]
    # Some offsets are stored as 10.000000000000002 s. Left alone they open an
    # eleventh 1 s segment, so times are rounded to microseconds.
    return {
        "ids": ids,
        "durations": [round(dataset.durations[i], 6) for i in range(len(ids))],
        "references": [
            [r, class_index[c], round(onset, 6), round(offset, 6)]
            for r, c, onset, offset in dataset.references
        ],
        "classes": names,
    }


def merge_intervals(events: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping or touching intervals."""
    merged: list[tuple[float, float]] = []
    for onset, offset in sorted(events):
        if merged and merged[-1][1] >= onset:
            merged[-1] = (merged[-1][0], max(merged[-1][1], offset))
        else:
            merged.append((onset, offset))
    return merged


def merge_references(references) -> list[tuple]:
    """Join overlapping or touching events of one class in one clip.

    ``sed_scores_eval`` requires this of PSDS ground truth.
    """
    groups: dict[tuple, list] = {}
    for recording, class_id, onset, offset in references:
        groups.setdefault((recording, class_id), []).append((onset, offset))
    return [
        (recording, class_id, onset, offset)
        for (recording, class_id), events in sorted(groups.items())
        for onset, offset in merge_intervals(events)
    ]


def decode(scores: np.ndarray, threshold: float, class_id: int, durations) -> list[tuple]:
    """Runs of frames with score > threshold, as events. ``scores`` is [clips, frames]."""
    active = np.zeros((scores.shape[0], scores.shape[1] + 2), dtype=np.int8)
    active[:, 1:-1] = scores > threshold
    change = np.diff(active, axis=1)
    clips, starts = np.nonzero(change == 1)
    _, ends = np.nonzero(change == -1)
    events = []
    for clip, start, end in zip(clips.tolist(), starts.tolist(), ends.tolist()):
        onset = start * FRAME_SECONDS
        offset = min(end * FRAME_SECONDS, durations[clip])
        if offset > onset:
            events.append((clip, class_id, onset, offset))
    return events


def score_tracks(scores: np.ndarray, durations) -> dict:
    """[classes, clips, frames] -> the mapping accepted by ``sedmetrics``."""
    tracks = {}
    for clip, duration in enumerate(durations):
        boundaries = frame_boundaries(duration)
        frames = len(boundaries) - 1
        tracks[clip] = (
            boundaries,
            {c: scores[c, clip, :frames].tolist() for c in range(scores.shape[0])},
        )
    return tracks
