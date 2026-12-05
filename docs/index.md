---
title: "Sound event detection metrics"
description: "SEDMetrics scores sound event detection with event F1, segment, frame, PSDS, piPSDS, Brier and streaming metrics in Python and Rust."
template: landing.html
faq:
  - q: "Does SEDMetrics train or run a model?"
    a: "No. It scores outputs you already have: events, score tracks, probabilities or alert logs."
  - q: "Which reference implementations is it tested against?"
    a: "Selected fixtures match sed_eval 0.2.1, sed_scores_eval 0.0.4 and scikit-learn. A measurement script also compares PSDS with psds_eval 0.5.3 on random inputs."
  - q: "Are the streaming metrics stable?"
    a: "No. They are experimental, accept CREATE alerts only and have not been validated on real detector traces."
  - q: "What happens to undefined values?"
    a: "An undefined ratio is returned as None, never as NaN or a silent zero."
  - q: "Which platforms are tested?"
    a: "Wheels for Linux x86_64 and aarch64, Windows x86_64 and macOS arm64 are each tested on Python 3.10 and 3.13."
---

# SEDMetrics: sound event detection evaluation

SEDMetrics evaluates temporal, polyphonic sound event detection outputs with a
Rust core and Python bindings: event, segment, frame, PSDS, piPSDS, Brier and
experimental streaming metrics. See [getting started](getting-started.md) and
[how metrics penalise mistakes](penalties.md).
