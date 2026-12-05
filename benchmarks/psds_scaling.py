#!/usr/bin/env python3
# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "sedmetrics==0.2.1",
#   "sed_scores_eval==0.0.4",
#   "numpy==1.26.4",
#   "pandas==2.3.3",
#   "scipy",
#   "setuptools<81",
# ]
# ///
"""PSDS time and peak memory as the number of classes grows.

SYNTHETIC SCORES: 100 clips of 10 s in 250 frames of 40 ms, two reference
events per clip at 1-3 s and 6-8 s whose classes cycle through all classes.

- ``random``: every score uniform in [0, 1]; both tools return PSDS 0.
- ``structured``: background uniform in [0, 0.6], plus 0.4 on frames whose
  centre lies inside a reference of that class, so PSDS is above 0.

Every measurement runs in a fresh process, so peak resident memory is its own;
it includes the interpreter, imports and inputs. ``seconds`` times the metric
call only.

    uv run benchmarks/psds_scaling.py --output benchmarks/runs/results/scaling.json
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

CLIPS, FRAMES, FRAME_SECONDS = 100, 250, 0.04
PROFILES = {
    "psds1": dict(dtc_threshold=0.7, gtc_threshold=0.7, cttc_threshold=None, alpha_ct=0.0),
    "psds2": dict(dtc_threshold=0.1, gtc_threshold=0.1, cttc_threshold=0.3, alpha_ct=0.5),
}


def peak_mib() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == "darwin" else 2**10)


def inputs(classes: int, model: str):
    import numpy as np

    rng = np.random.default_rng(0)
    references = []
    for clip in range(CLIPS):
        for index, onset in enumerate((1.0, 6.0)):
            references.append((clip, (2 * clip + index) % classes, onset, onset + 2.0))
    edges = [i / 25 for i in range(FRAMES + 1)]  # 40 ms frames, exact at 10 s
    if model == "random":
        scores = rng.random((classes, CLIPS, FRAMES)).astype(np.float32)
    else:
        scores = rng.uniform(0.0, 0.6, (classes, CLIPS, FRAMES)).astype(np.float32)
        centres = (np.arange(FRAMES) + 0.5) * FRAME_SECONDS
        for clip, class_id, onset, offset in references:
            inside = (centres >= onset) & (centres < offset)
            scores[class_id, clip, inside] += np.float32(0.4)
    return references, edges, scores


def run(tool: str, classes: int, profile: str, model: str) -> dict:
    import numpy as np

    references, edges, scores = inputs(classes, model)
    options = PROFILES[profile]
    durations = {r: 10.0 for r in range(CLIPS)}
    if tool == "sedmetrics":
        import sedmetrics as sm

        tracks = {r: (edges, {c: scores[c, r].tolist() for c in range(classes)})
                  for r in range(CLIPS)}
        before = peak_mib()
        start = time.perf_counter()
        value = sm.psds.psds(references, tracks, recordings=durations, **options).psds
    else:
        import pandas as pd
        from sed_scores_eval.intersection_based import psds

        frames, truth = {}, {}
        for r in range(CLIPS):
            data = {"onset": edges[:-1], "offset": edges[1:]}
            data.update({f"c{c:03d}": scores[c, r].astype(np.float64) for c in range(classes)})
            frames[f"clip{r}"] = pd.DataFrame(data)
            truth[f"clip{r}"] = [(on, off, f"c{c:03d}") for rec, c, on, off in references
                                 if rec == r]
        before = peak_mib()
        start = time.perf_counter()
        value = psds(frames, truth, {f"clip{r}": 10.0 for r in range(CLIPS)}, alpha_st=1.0,
                     unit_of_time="hour", max_efpr=100.0, num_jobs=1, **options)[0]
    seconds = time.perf_counter() - start
    return {"tool": tool, "classes": classes, "profile": profile, "model": model,
            "value": float(value), "seconds": seconds, "peak_mib": peak_mib(),
            "peak_mib_before_metric": before}


def summarise(rows: list[dict]) -> dict:
    ok = [row for row in rows if "error" not in row]
    if not ok:
        return {"error": rows[-1].get("error")}
    seconds = [row["seconds"] for row in ok]
    memory = [row["peak_mib"] for row in ok]
    return {"value": ok[0]["value"], "runs": len(ok),
            "seconds_median": statistics.median(seconds), "seconds_min": min(seconds),
            "seconds_max": max(seconds), "peak_mib_median": statistics.median(memory),
            "peak_mib_min": min(memory), "peak_mib_max": max(memory)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--classes", type=int, nargs="+", default=[10, 25, 50, 100])
    parser.add_argument("--models", nargs="+", default=["random", "structured"],
                        choices=["random", "structured"])
    parser.add_argument("--tools", nargs="+", default=["sedmetrics", "sed_scores_eval"],
                        choices=["sedmetrics", "sed_scores_eval"])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args()

    results = []
    for model in args.models:
        for classes in args.classes:
            for profile in PROFILES:
                for tool in args.tools:
                    rows = []
                    for _ in range(args.repeats):
                        try:
                            done = subprocess.run(
                                [sys.executable, "-I", __file__, "--one", tool, str(classes),
                                 profile, model],
                                capture_output=True, text=True, timeout=args.timeout)
                            if done.returncode:
                                rows.append({"error": done.stderr.strip().splitlines()[-1:]})
                            else:
                                rows.append(json.loads(done.stdout.strip().splitlines()[-1]))
                        except subprocess.TimeoutExpired:
                            rows.append({"error": f"over {args.timeout:.0f} s"})
                    entry = {"tool": tool, "classes": classes, "profile": profile,
                             "model": model, **summarise(rows), "repeats": rows}
                    results.append(entry)
                    print({k: v for k, v in entry.items() if k != "repeats"}, flush=True)
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    args.output.write_text(json.dumps(
                        {"clips": CLIPS, "frames": FRAMES, "load_average": os.getloadavg(),
                         "results": results}, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        print(json.dumps(run(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5])))
    else:
        main()
