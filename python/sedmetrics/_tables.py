"""Readers for event, duration and score tables."""

from __future__ import annotations

import csv
from array import array
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

_RECORDING = {"recording": ("recording", "recording_id", "filename", "clip")}
_EVENT = {
    **_RECORDING,
    "class": ("class", "class_id", "event_label", "label"),
    "onset": ("onset", "event_onset", "start"),
    "offset": ("offset", "event_offset", "end"),
}
_DURATION = {**_RECORDING, "duration": ("duration",)}

_AUDIO_SUFFIXES = (".wav", ".flac", ".mp3", ".ogg", ".m4a")


def _normalise_header(
    fieldnames: Sequence[str] | None, aliases: Mapping[str, Sequence[str]], source: str
) -> dict[str, str]:
    if not fieldnames:
        raise ValueError(f"{source}: missing header row")
    header = {name.strip(): name for name in fieldnames if name.strip()}
    resolved: dict[str, str] = {}
    for field, names in aliases.items():
        matches = [name for name in names if name in header]
        if len(matches) != 1:
            raise ValueError(
                f"{source}: expected exactly one column for {field!r} "
                f"(one of {names}), found {matches}"
            )
        resolved[field] = header[matches[0]]
    return resolved


def _rows(path: Path, aliases: Mapping[str, Sequence[str]]) -> Iterator[tuple[str, dict[str, str]]]:
    """``(location, {field: text})`` of every row that is not empty.

    The delimiter is a tab when the header contains one, otherwise a comma.
    """
    with path.open(newline="", encoding="utf-8") as handle:
        delimiter = "\t" if "\t" in handle.readline() else ","
        handle.seek(0)
        reader = csv.DictReader(handle, delimiter=delimiter)
        columns = _normalise_header(reader.fieldnames, aliases, str(path))
        for row in reader:
            values = {field: (row.get(name) or "").strip() for field, name in columns.items()}
            if any(values.values()):
                yield f"{path}:{reader.line_num}", values


def _event(location: str, row: Mapping[str, str]) -> tuple[str, str, float, float]:
    if not row["recording"] or not row["class"]:
        raise ValueError(f"{location}: recording and class must be non-empty")
    try:
        return row["recording"], row["class"], float(row["onset"]), float(row["offset"])
    except ValueError as error:
        raise ValueError(f"{location}: non-numeric onset or offset") from error


def read_event_table(path: str | Path) -> list[tuple[str, str, float, float]]:
    """Read predictions from a TSV/CSV file.

    The header names the four columns; accepted aliases are
    ``recording``/``recording_id``/``filename``/``clip``,
    ``class``/``class_id``/``event_label``/``label``,
    ``onset``/``event_onset``/``start`` and ``offset``/``event_offset``/``end``.
    Rows are returned as ``(recording, class, onset, offset)`` with names as
    strings; :meth:`sedmetrics.Dataset.encode` maps them to ids.

    The delimiter is a tab when the header contains one, otherwise a comma.
    Empty lines are ignored; a malformed row raises with its line number.
    """
    return [_event(location, row) for location, row in _rows(Path(path), _EVENT)]


def read_reference_table(path: str | Path) -> list[tuple[str, str, float, float]]:
    """Like :func:`read_event_table`, for references.

    A row that names only a recording states that it has no events, and is
    skipped.
    """
    return [
        _event(location, row)
        for location, row in _rows(Path(path), _EVENT)
        if row["class"] or row["onset"] or row["offset"]
    ]


def read_duration_table(path: str | Path) -> dict[str, float]:
    """Read ``{recording: seconds}`` from a TSV/CSV file with those columns."""
    durations: dict[str, float] = {}
    for location, row in _rows(Path(path), _DURATION):
        recording = row["recording"]
        if not recording:
            raise ValueError(f"{location}: recording must be non-empty")
        if recording in durations:
            raise ValueError(f"{location}: duplicate recording {recording!r}")
        try:
            durations[recording] = float(row["duration"])
        except ValueError as error:
            raise ValueError(f"{location}: non-numeric duration") from error
    return durations


def _read_score_file(path: Path) -> tuple[array, dict[str, array]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = [name.strip() for name in next(reader, [])]
        if header[:2] != ["onset", "offset"] or len(header) < 3:
            raise ValueError(f"{path}: expected the columns onset, offset and one per class")
        if len(set(header)) != len(header):
            raise ValueError(f"{path}: duplicate column")
        boundaries = array("d")
        columns = [array("d") for _ in header[2:]]
        for row in reader:
            if not row:
                continue
            location = f"{path}:{reader.line_num}"
            if len(row) != len(header):
                raise ValueError(f"{location}: expected {len(header)} values, got {len(row)}")
            try:
                onset, offset, *values = map(float, row)
            except ValueError as error:
                raise ValueError(f"{location}: non-numeric value") from error
            if not boundaries:
                boundaries.append(onset)
            elif onset != boundaries[-1]:
                raise ValueError(f"{location}: frame does not start where the previous one ends")
            boundaries.append(offset)
            for column, value in zip(columns, values, strict=True):
                column.append(value)
    if not boundaries:
        raise ValueError(f"{path}: no frames")
    return boundaries, dict(zip(header[2:], columns, strict=True))


def read_score_directory(
    path: str | Path, recordings: Iterable[str] | None = None
) -> dict[str, tuple[Any, dict[str, Any]]]:
    """Read score tracks from a directory with one TSV file per recording.

    Each ``<recording>.tsv`` has the columns ``onset``, ``offset`` and one per
    class, one row per frame, as written by ``sed_scores_eval``. Consecutive
    frames must touch. With ``recordings``, a file may leave out the audio
    extension of the recording name (``a.tsv`` for ``a.wav``).
    """
    path = Path(path)
    if not path.is_dir():
        raise NotADirectoryError(path)
    exact = set(recordings or ())
    names: dict[str, str] = {}
    for recording in sorted(exact):
        stem, dot, suffix = recording.rpartition(".")
        if dot and dot + suffix.lower() in _AUDIO_SUFFIXES:
            if stem in names:
                raise ValueError(f"score file {stem!r} fits {names[stem]!r} and {recording!r}")
            names[stem] = recording
    scores: dict[str, tuple[Any, dict[str, Any]]] = {}
    for file in sorted(path.glob("*.tsv")):
        if file.name.startswith("._"):
            continue
        key = file.name[: -len(".tsv")]
        recording = key if key in exact else names.get(key, key)
        if recording in scores:
            raise ValueError(f"{file}: second score file for {recording!r}")
        scores[recording] = _read_score_file(file)
    if not scores:
        raise ValueError(f"no .tsv files in {path}")
    return scores
