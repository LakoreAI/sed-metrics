"""Command line entry point: evaluate predictions and write a JSON report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import adapters, postprocessing, psds, report
from .dataset import Dataset

__all__ = ["main"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sedmetrics",
        description="Evaluate Sound Event Detection predictions against a dataset.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    evaluate = subparsers.add_parser(
        "evaluate", help="evaluate a predictions table and write a JSON report"
    )
    evaluate.add_argument(
        "--dataset",
        required=True,
        choices=("urban-sed", "audioset-strong", "table"),
        help="reference dataset format; table reads --references and --durations",
    )
    evaluate.add_argument(
        "--root",
        type=Path,
        help="URBAN-SED or AudioSet directory, archive or parquet directory",
    )
    evaluate.add_argument(
        "--references",
        type=Path,
        help="TSV/CSV with recording, class, onset, offset columns (--dataset table)",
    )
    evaluate.add_argument(
        "--durations",
        type=Path,
        help="TSV/CSV with recording, duration columns (--dataset table)",
    )
    evaluate.add_argument(
        "--max-overrun",
        type=float,
        default=0.0,
        help="accept events ending this many seconds past their recording and "
        "extend it (--dataset table)",
    )
    evaluate.add_argument(
        "--split",
        default="test",
        help="URBAN-SED split: train, test, validate or all (default: test)",
    )
    evaluate.add_argument(
        "--limit",
        type=int,
        default=None,
        help="load only the first N recordings (smoke tests)",
    )
    evaluate.add_argument(
        "--predictions",
        type=Path,
        help="TSV/CSV with recording, class, onset, offset columns",
    )
    evaluate.add_argument(
        "--scores",
        type=Path,
        help="directory with one <recording>.tsv of onset, offset and class scores, for PSDS",
    )
    evaluate.add_argument(
        "--fit-scores",
        type=float,
        metavar="SECONDS",
        help="cut score tracks at the recording duration, or extend their last frame "
        "by at most this long",
    )
    evaluate.add_argument(
        "--psds-profile",
        default="psds1",
        choices=("psds1", "psds2"),
        help="PSDS options (default: psds1)",
    )
    evaluate.add_argument("--segment-length", type=float, default=1.0)
    evaluate.add_argument(
        "--time-tolerance",
        type=float,
        default=0.0,
        help="seconds that absorb floating-point rounding in event and segment metrics",
    )
    evaluate.add_argument("--average", default="micro", choices=("micro", "macro"))
    evaluate.add_argument(
        "--metrics",
        nargs="+",
        default=None,
        choices=list(report.METRICS),
        help="default: event_f1 and segment_f1 with --predictions, psds with --scores",
    )
    evaluate.add_argument(
        "--out",
        type=Path,
        default=None,
        help="write the report here instead of stdout",
    )
    return parser


def _load_dataset(arguments: argparse.Namespace) -> Dataset:
    if arguments.dataset == "table":
        if arguments.references is None or arguments.durations is None:
            raise ValueError("--dataset table requires --references and --durations")
        if arguments.root is not None or arguments.limit is not None:
            raise ValueError("--dataset table does not use --root or --limit")
        return adapters.load_event_table(
            arguments.references, arguments.durations, max_overrun=arguments.max_overrun
        )
    if arguments.references is not None or arguments.durations is not None:
        raise ValueError("--references and --durations require --dataset table")
    if arguments.root is None:
        raise ValueError(f"--dataset {arguments.dataset} requires --root")
    if arguments.dataset == "urban-sed":
        return adapters.load_urban_sed(
            arguments.root, split=arguments.split, limit=arguments.limit
        )
    return adapters.load_audioset_strong(arguments.root, limit=arguments.limit)


def _load_scores(arguments: argparse.Namespace, dataset: Dataset):
    if arguments.scores is None:
        return None
    names = dataset.recording_names.values()
    scores = report.read_score_directory(arguments.scores, names)
    if arguments.fit_scores is None:
        return scores
    durations = {name: dataset.durations[key] for key, name in dataset.recording_names.items()}
    return postprocessing.fit_durations(scores, durations, max_gap=arguments.fit_scores)


def _evaluate(arguments: argparse.Namespace) -> dict:
    metrics = arguments.metrics
    if metrics is None:
        metrics = [
            *(report.EVENT_METRICS if arguments.predictions is not None else ()),
            *(("psds",) if arguments.scores is not None else ()),
        ]
        if not metrics:
            raise ValueError("pass --predictions, --scores or both")
    dataset = _load_dataset(arguments)
    shared = {"average": arguments.average, "time_tolerance": arguments.time_tolerance}
    return report.evaluate_file(
        dataset,
        arguments.predictions,
        scores=_load_scores(arguments, dataset),
        metrics=metrics,
        event_f1_kwargs=shared,
        segment_f1_kwargs={**shared, "segment_length": arguments.segment_length},
        psds_kwargs=psds.PSDS1 if arguments.psds_profile == "psds1" else psds.PSDS2,
    )


def main(argv: list[str] | None = None) -> int:
    """Run the CLI. Returns a process exit code."""
    parser = build_parser()
    arguments = parser.parse_args(argv)
    try:
        result = _evaluate(arguments)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if arguments.out is None:
        json.dump(result, sys.stdout, indent=2, sort_keys=True, allow_nan=False)
        sys.stdout.write("\n")
    else:
        report.write_report(result, arguments.out)
    return 0
