//! PSDS (Polyphonic Sound Detection Score) with intersection-based criteria.
//!
//! Specification: `docs/metrics/psds.md`.
//!
//! The criteria follow the intersection-based definition used by
//! `sed_scores_eval` (Bilen et al. 2020): a detection is relevant when the sum
//! of its intersections with same-class references covers a fraction of its own
//! length; a reference is a true positive when relevant detections cover a
//! fraction of its length. There is no one-to-one assignment anywhere.
//!
//! References of one class that overlap or touch within a recording are merged
//! first, so that no stretch of time is counted twice.

use std::collections::{BTreeMap, BTreeSet};

use crate::types::{Event, Recording};
use crate::validation::{ValidationError, validate_events, validate_recordings};

/// Time unit for the effective false-positive rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeUnit {
    /// Per second.
    Second,
    /// Per minute.
    Minute,
    /// Per hour (the DCASE convention).
    Hour,
}

impl TimeUnit {
    /// Seconds per unit: the multiplier applied to a rate per second.
    fn seconds_per_unit(self) -> f64 {
        match self {
            Self::Second => 1.0,
            Self::Minute => 60.0,
            Self::Hour => 3600.0,
        }
    }
}

/// PSDS configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PsdsConfig {
    /// DTC threshold on the detection length (PSDS1/PSDS2: 0.7 / 0.1).
    pub dtc_threshold: f64,
    /// GTC threshold on the reference length (PSDS1/PSDS2: 0.7 / 0.1).
    pub gtc_threshold: f64,
    /// CTTC threshold on the detection length; required iff `alpha_ct > 0`.
    pub cttc_threshold: Option<f64>,
    /// Weight of the mean cross-trigger rate (PSDS1: 0, PSDS2: 0.5).
    pub alpha_ct: f64,
    /// Weight of the cross-class standard deviation (DCASE: 1.0).
    pub alpha_st: f64,
    /// Upper limit of the effective false-positive rate (DCASE: 100 / hour).
    pub max_efpr: f64,
    /// Decimal places used when rounding criterion sums (`sed_scores_eval`: 6).
    pub time_decimals: u32,
    /// Unit of the effective false-positive rate.
    pub unit: TimeUnit,
}

impl Default for PsdsConfig {
    /// The DCASE PSDS1 profile: DTC/GTC 0.7, no cross-triggers, alpha_st 1,
    /// 100 false positives per hour.
    fn default() -> Self {
        Self {
            dtc_threshold: 0.7,
            gtc_threshold: 0.7,
            cttc_threshold: None,
            alpha_ct: 0.0,
            alpha_st: 1.0,
            max_efpr: 100.0,
            time_decimals: 6,
            unit: TimeUnit::Hour,
        }
    }
}

impl PsdsConfig {
    /// The DCASE PSDS2 profile: DTC/GTC 0.1, CTTC 0.3, alpha_ct 0.5, alpha_st 1.
    pub fn psds2() -> Self {
        Self {
            dtc_threshold: 0.1,
            gtc_threshold: 0.1,
            cttc_threshold: Some(0.3),
            alpha_ct: 0.5,
            alpha_st: 1.0,
            max_efpr: 100.0,
            time_decimals: 6,
            unit: TimeUnit::Hour,
        }
    }

    /// Validate thresholds and weights.
    pub fn validate(&self) -> Result<(), ValidationError> {
        for (field, value) in [
            ("dtc_threshold", self.dtc_threshold),
            ("gtc_threshold", self.gtc_threshold),
            ("alpha_ct", self.alpha_ct),
            ("alpha_st", self.alpha_st),
            ("max_efpr", self.max_efpr),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(ValidationError::InvalidParameter { field, value });
            }
        }
        if let Some(value) = self.cttc_threshold {
            if !value.is_finite() || value < 0.0 {
                return Err(ValidationError::InvalidParameter {
                    field: "cttc_threshold",
                    value,
                });
            }
        }
        if self.max_efpr <= 0.0 {
            return Err(ValidationError::InvalidParameter {
                field: "max_efpr",
                value: self.max_efpr,
            });
        }
        match (self.alpha_ct > 0.0, self.cttc_threshold) {
            (true, None) => {
                return Err(ValidationError::InvalidParameter {
                    field: "cttc_threshold",
                    value: 0.0,
                });
            }
            (false, Some(_)) => {
                // `sed_scores_eval` rejects this combination; so do we.
                return Err(ValidationError::InconsistentPsdsConfig);
            }
            _ => {}
        }
        Ok(())
    }
}

/// Frame-level scores for one recording.
///
/// `class_ids` names the score columns; `boundaries` has one more entry than
/// there are frames, and frame `i` covers `[boundaries[i], boundaries[i + 1])`.
/// `scores` is row-major `[frames, class_ids.len()]`.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoreTrack {
    /// Recording the scores belong to.
    pub recording_id: u32,
    /// Class id for each score column, in column order.
    pub class_ids: Vec<u32>,
    /// Frame boundaries in seconds, strictly increasing.
    pub boundaries: Vec<f64>,
    /// Row-major scores; must be finite.
    pub scores: Vec<f32>,
}

impl ScoreTrack {
    /// Number of frames.
    pub fn n_frames(&self) -> usize {
        self.boundaries.len().saturating_sub(1)
    }
}

/// Per-class PSDS and its operating curve.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassPsds {
    /// Class identifier.
    pub class_id: u32,
    /// Reference events for the class, after overlapping and touching events
    /// of one recording have been merged.
    pub n_reference: u64,
    /// Total reference duration in seconds (the cross-trigger denominator).
    pub reference_duration: f64,
    /// Area under this class's PSD-ROC divided by `max_efpr`.
    pub psds: f64,
    /// Operating points of the truncated envelope (ascending eFPR).
    pub efpr: Vec<f64>,
    /// True-positive rates at `efpr`.
    pub tpr: Vec<f64>,
}

/// PSDS result.
#[derive(Debug, Clone, PartialEq)]
pub struct PsdsResult {
    /// Macro PSDS after the `alpha_st` penalty.
    pub psds: f64,
    /// Effective false-positive rates of the macro curve.
    pub efpr: Vec<f64>,
    /// Effective true-positive rates of the macro curve.
    pub tpr: Vec<f64>,
    /// Per-class results, sorted by class id.
    pub classes: Vec<ClassPsds>,
    /// Total audio duration of the evaluated recordings, in seconds.
    pub dataset_duration: f64,
    /// Configuration used.
    pub config: PsdsConfig,
}

/// Change of the counts between two adjacent thresholds.
///
/// Cross-trigger changes are sparse, `(other class index, change)`, because most
/// threshold steps change no cross-trigger count. Storing them densely costs one
/// integer per other class for every change point, which dominates memory for
/// large class sets.
#[derive(Debug, Clone, Default, PartialEq)]
struct Delta {
    tps: i64,
    fps: i64,
    cts: Vec<(u32, i64)>,
}

impl Delta {
    fn is_zero(&self) -> bool {
        self.tps == 0 && self.fps == 0 && self.cts.is_empty()
    }
}

/// Sort intervals and join those that overlap or touch.
///
/// The criteria sum intersections over references, so the references of one
/// class must be disjoint. This is also the input `sed_scores_eval` requires.
fn merge_connected(intervals: &mut Vec<(f64, f64)>) {
    intervals.sort_by(|left, right| left.0.total_cmp(&right.0).then(left.1.total_cmp(&right.1)));
    intervals.dedup_by(|next, kept| {
        let connected = next.0 <= kept.1;
        if connected {
            kept.1 = kept.1.max(next.1);
        }
        connected
    });
}

fn round_to(value: f64, decimals: u32) -> f64 {
    // numpy.round is round-half-to-even on `value * 10^decimals`.
    let factor = 10_f64.powi(decimals as i32);
    (value * factor).round_ties_even() / factor
}

fn intersection(left: (f64, f64), right: (f64, f64)) -> f64 {
    let start = left.0.max(right.0);
    let end = left.1.min(right.1);
    (end - start).max(0.0)
}

/// Merged references of one recording, as the sweep needs them.
struct RecordingReferences {
    /// Disjoint, sorted references per class index.
    by_class: Vec<Vec<(f64, f64)>>,
    /// Every merged reference with its class index, sorted by onset.
    all: Vec<(f64, f64, usize)>,
    /// Longest merged reference, seconds.
    longest: f64,
}

impl RecordingReferences {
    fn new(by_class: Vec<Vec<(f64, f64)>>) -> Self {
        let mut all: Vec<(f64, f64, usize)> = by_class
            .iter()
            .enumerate()
            .flat_map(|(class, intervals)| {
                intervals.iter().map(move |(on, off)| (*on, *off, class))
            })
            .collect();
        all.sort_by(|left, right| left.0.total_cmp(&right.0));
        let longest = all.iter().map(|(on, off, _)| off - on).fold(0.0, f64::max);
        Self {
            by_class,
            all,
            longest,
        }
    }
}

/// Indices of the sorted, disjoint `intervals` that overlap `span` for a
/// positive time.
fn overlapping(intervals: &[(f64, f64)], span: (f64, f64)) -> std::ops::Range<usize> {
    let low = intervals.partition_point(|interval| interval.1 <= span.0);
    let high = intervals.partition_point(|interval| interval.0 < span.1);
    low..high.max(low)
}

/// Whether `covered` reaches `fraction` of `length` after rounding.
fn meets(covered: f64, fraction: f64, length: f64, decimals: u32) -> bool {
    round_to(covered, decimals) >= round_to(fraction * length, decimals)
}

/// One detection: a maximal run of active frames `[start, end)`, keyed by start.
struct Run {
    end: usize,
    relevant: bool,
    /// Other-class indices this run counts as a cross-trigger on.
    cross: Vec<u32>,
}

/// Criterion counts of one class in one recording, updated as frames switch on
/// in order of decreasing score.
///
/// Detections at threshold `s` are the maximal runs of frames with score at
/// least `s`. Lowering the threshold to the next distinct score switches on the
/// frames with that score; each one starts a run, extends one, or joins two.
/// Only the new run needs its DTC and CTTC outcome, and only the references it
/// overlaps can change their GTC outcome. Every sum is formed over the same
/// terms in the same order as a recomputation from scratch, so the counts are
/// identical to evaluating each threshold separately.
struct Sweep<'a> {
    boundaries: &'a [f64],
    references: &'a RecordingReferences,
    class: usize,
    config: &'a PsdsConfig,
    runs: BTreeMap<usize, Run>,
    true_positive: Vec<bool>,
    tps: i64,
    fps: i64,
    cts: Vec<i64>,
    changes: Vec<(u32, i64)>,
    dirty: Vec<usize>,
    is_dirty: Vec<bool>,
}

impl<'a> Sweep<'a> {
    fn new(
        boundaries: &'a [f64],
        references: &'a RecordingReferences,
        class: usize,
        n_cross: usize,
        config: &'a PsdsConfig,
    ) -> Self {
        let n_own = references.by_class[class].len();
        let mut sweep = Self {
            boundaries,
            references,
            class,
            config,
            runs: BTreeMap::new(),
            true_positive: vec![false; n_own],
            tps: 0,
            fps: 0,
            cts: vec![0; n_cross],
            changes: Vec::new(),
            dirty: Vec::new(),
            is_dirty: vec![false; n_own],
        };
        // With no detections a reference can only pass GTC when its threshold
        // rounds to zero.
        for index in 0..n_own {
            sweep.update_reference(index);
        }
        sweep
    }

    fn own(&self) -> &'a [(f64, f64)] {
        &self.references.by_class[self.class]
    }

    fn span(&self, start: usize, end: usize) -> (f64, f64) {
        (self.boundaries[start], self.boundaries[end])
    }

    /// Switch on frame `frame`, which must be off.
    fn activate(&mut self, frame: usize) {
        let mut start = frame;
        if let Some((&left, run)) = self.runs.range(..frame).next_back() {
            if run.end == frame {
                start = left;
            }
        }
        if start != frame {
            let run = self.runs.remove(&start).expect("run found above");
            self.count(&run, -1);
        }
        let mut end = frame + 1;
        if let Some(run) = self.runs.remove(&(frame + 1)) {
            end = run.end;
            self.count(&run, -1);
        }
        let run = self.evaluate_run(start, end);
        self.count(&run, 1);
        self.runs.insert(start, run);

        // References this run overlaps are the only ones whose GTC can change.
        let span = self.span(start, end);
        for index in overlapping(self.own(), span) {
            if !self.is_dirty[index] {
                self.is_dirty[index] = true;
                self.dirty.push(index);
            }
        }
    }

    fn count(&mut self, run: &Run, sign: i64) {
        if run.relevant {
            return;
        }
        self.fps += sign;
        for other in &run.cross {
            self.cts[*other as usize] += sign;
            self.changes.push((*other, sign));
        }
    }

    fn evaluate_run(&self, start: usize, end: usize) -> Run {
        let decimals = self.config.time_decimals;
        let span = self.span(start, end);
        let length = span.1 - span.0;
        let own = self.own();
        let covered: f64 = own[overlapping(own, span)]
            .iter()
            .map(|reference| intersection(span, *reference))
            .sum();
        let relevant = meets(covered, self.config.dtc_threshold, length, decimals);
        let mut cross = Vec::new();
        if let (false, Some(fraction)) = (relevant, self.config.cttc_threshold) {
            let other_index =
                |class: usize| (if class < self.class { class } else { class - 1 }) as u32;
            if meets(0.0, fraction, length, decimals) {
                // The criterion holds without any overlap: every other class counts.
                cross.extend(
                    (0..self.references.by_class.len())
                        .filter(|c| *c != self.class)
                        .map(other_index),
                );
            } else {
                // Only classes with a reference overlapping the run can reach it.
                let all = &self.references.all;
                let mut classes: Vec<usize> = Vec::new();
                let mut index = all.partition_point(|reference| reference.0 < span.1);
                while index > 0 {
                    index -= 1;
                    let (onset, offset, class) = all[index];
                    if onset + 2.0 * self.references.longest < span.0 {
                        break;
                    }
                    if class != self.class && offset > span.0 {
                        classes.push(class);
                    }
                }
                classes.sort_unstable();
                classes.dedup();
                for class in classes {
                    let intervals = &self.references.by_class[class];
                    let covered: f64 = intervals[overlapping(intervals, span)]
                        .iter()
                        .map(|reference| intersection(span, *reference))
                        .sum();
                    if meets(covered, fraction, length, decimals) {
                        cross.push(other_index(class));
                    }
                }
            }
        }
        Run {
            end,
            relevant,
            cross,
        }
    }

    /// Recompute the GTC outcome of one reference from the current runs.
    fn update_reference(&mut self, index: usize) {
        let reference = self.own()[index];
        let boundaries = self.boundaries;
        // Frame containing the onset; a run overlapping the reference starts at
        // or after the run that contains this frame.
        let first = boundaries
            .partition_point(|edge| *edge <= reference.0)
            .saturating_sub(1);
        let mut from = first;
        if let Some((&start, run)) = self.runs.range(..=first).next_back() {
            if run.end > first {
                from = start;
            }
        }
        let stop = boundaries.partition_point(|edge| *edge < reference.1);
        let covered: f64 = self
            .runs
            .range(from..stop.max(from))
            .filter(|(_, run)| run.relevant)
            .map(|(start, run)| intersection((boundaries[*start], boundaries[run.end]), reference))
            .sum();
        let passes = meets(
            covered,
            self.config.gtc_threshold,
            reference.1 - reference.0,
            self.config.time_decimals,
        );
        if passes != self.true_positive[index] {
            self.true_positive[index] = passes;
            self.tps += if passes { 1 } else { -1 };
        }
    }

    /// Finish one threshold: refresh the GTC outcomes it may have changed.
    fn settle(&mut self) {
        let dirty = std::mem::take(&mut self.dirty);
        for index in dirty {
            self.is_dirty[index] = false;
            self.update_reference(index);
        }
    }
}

/// Count changes of one class in one recording at each distinct score.
///
/// `delta_i = stats(s_i) - stats(s_{i+1})` for ascending distinct scores, where
/// the stats above the highest score are zero; zero deltas are dropped. The
/// result is in ascending order of score.
fn track_deltas(
    scores: &[f64],
    boundaries: &[f64],
    references: &RecordingReferences,
    class: usize,
    n_cross: usize,
    config: &PsdsConfig,
) -> Vec<(f64, Delta)> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|left, right| scores[*right].total_cmp(&scores[*left]));

    let mut sweep = Sweep::new(boundaries, references, class, n_cross, config);
    let mut previous = (0_i64, 0_i64);
    let mut deltas = Vec::new();
    let mut position = 0;
    while position < order.len() {
        let value = scores[order[position]];
        let mut threshold = value;
        while position < order.len() && scores[order[position]] == value {
            // Equal scores form one threshold; report the lowest in total order
            // (matters only for signed zeros).
            threshold = scores[order[position]];
            sweep.activate(order[position]);
            position += 1;
        }
        sweep.settle();
        let mut cts = std::mem::take(&mut sweep.changes);
        cts.sort_unstable_by_key(|(other, _)| *other);
        cts.dedup_by(|next, kept| {
            let same = next.0 == kept.0;
            if same {
                kept.1 += next.1;
            }
            same
        });
        cts.retain(|(_, change)| *change != 0);
        let delta = Delta {
            tps: sweep.tps - previous.0,
            fps: sweep.fps - previous.1,
            cts,
        };
        previous = (sweep.tps, sweep.fps);
        if !delta.is_zero() {
            deltas.push((threshold, delta));
        }
    }
    deltas.reverse(); // ascending scores
    deltas
}

/// Area under a staircase curve, left endpoints, truncated at `max_x`.
fn staircase_auc(tpr: &[f64], efpr: &[f64], max_x: f64) -> f64 {
    if tpr.is_empty() {
        return 0.0;
    }
    let mut points: Vec<(f64, f64)> = efpr.iter().copied().zip(tpr.iter().copied()).collect();
    points.sort_by(|left, right| left.0.total_cmp(&right.0));
    points.retain(|(x, _)| *x <= max_x);
    if points.is_empty() {
        return 0.0;
    }
    let mut area = 0.0;
    for index in 0..points.len() {
        let width = points.get(index + 1).map(|(x, _)| *x).unwrap_or(max_x) - points[index].0;
        area += points[index].1 * width;
    }
    area / max_x
}

fn step_value(efpr: &[f64], tpr: &[f64], x: f64) -> f64 {
    if efpr.is_empty() {
        return 0.0;
    }
    // Right-continuous step: the value at the last knot with `knot <= x`.
    match efpr.partition_point(|knot| *knot <= x) {
        0 => 0.0,
        index => tpr[index - 1],
    }
}

/// Combine classwise PSDS envelopes from the same evaluation over different
/// post-processings. Inputs must come from the same references and recordings.
pub fn merge_postprocessings(results: &[PsdsResult]) -> Result<PsdsResult, &'static str> {
    let first = results
        .first()
        .ok_or("at least one post-processing is required")?;
    if results.iter().any(|r| {
        r.config != first.config
            || r.dataset_duration != first.dataset_duration
            || r.classes.len() != first.classes.len()
            || r.classes.iter().zip(&first.classes).any(|(a, b)| {
                a.class_id != b.class_id
                    || a.n_reference != b.n_reference
                    || a.reference_duration != b.reference_duration
            })
    }) {
        return Err("post-processing results have incompatible configurations or class supports");
    }
    let mut classes = Vec::with_capacity(first.classes.len());
    for (index, source) in first.classes.iter().enumerate() {
        let mut grid: Vec<f64> = results
            .iter()
            .flat_map(|r| r.classes[index].efpr.iter().copied())
            .collect();
        grid.sort_by(f64::total_cmp);
        grid.dedup();
        let tpr: Vec<f64> = grid
            .iter()
            .map(|&x| {
                results
                    .iter()
                    .map(|r| step_value(&r.classes[index].efpr, &r.classes[index].tpr, x))
                    .fold(0.0, f64::max)
            })
            .collect();
        classes.push(ClassPsds {
            class_id: source.class_id,
            n_reference: source.n_reference,
            reference_duration: source.reference_duration,
            psds: staircase_auc(&tpr, &grid, first.config.max_efpr),
            efpr: grid,
            tpr,
        });
    }
    let mut grid: Vec<f64> = classes
        .iter()
        .flat_map(|c| c.efpr.iter().copied())
        .collect();
    grid.sort_by(f64::total_cmp);
    grid.dedup();
    let mut tpr = Vec::with_capacity(grid.len() + 1);
    for &x in &grid {
        let values: Vec<f64> = classes
            .iter()
            .map(|c| step_value(&c.efpr, &c.tpr, x))
            .collect();
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64;
        tpr.push((mean - first.config.alpha_st * variance.sqrt()).max(0.0));
    }
    if let Some(last) = tpr.last().copied() {
        grid.push(first.config.max_efpr);
        tpr.push(last);
    }
    Ok(PsdsResult {
        psds: staircase_auc(&tpr, &grid, first.config.max_efpr),
        efpr: grid,
        tpr,
        classes,
        dataset_duration: first.dataset_duration,
        config: first.config,
    })
}

/// Turn per-threshold deltas into the `(efpr, tpr)` operating points of one class.
///
/// Deltas with equal scores are combined, then summed from the highest score
/// down. Each operating point is evaluated as soon as its counts are known, so
/// only one running count vector is held. The last point is the one with no
/// detections.
fn operating_points<F>(mut deltas: Vec<(f64, Delta)>, n_cross: usize, point: F) -> Vec<(f64, f64)>
where
    F: Fn(i64, i64, &[i64]) -> (f64, f64),
{
    deltas.sort_by(|left, right| left.0.total_cmp(&right.0));
    let (mut tps, mut fps) = (0_i64, 0_i64);
    let mut cts = vec![0_i64; n_cross];
    let mut points: Vec<(f64, f64)> = Vec::with_capacity(deltas.len() + 1);
    let mut index = deltas.len();
    while index > 0 {
        let score = deltas[index - 1].0;
        while index > 0 && deltas[index - 1].0 == score {
            let delta = &deltas[index - 1].1;
            tps += delta.tps;
            fps += delta.fps;
            for (other, change) in &delta.cts {
                cts[*other as usize] += change;
            }
            index -= 1;
        }
        points.push(point(tps, fps, &cts));
    }
    points.push(point(0, 0, &vec![0_i64; n_cross]));
    points
}

/// Number of worker threads: `SEDMETRICS_NUM_THREADS` when it is a positive
/// integer, otherwise the available parallelism.
fn worker_threads() -> usize {
    std::env::var("SEDMETRICS_NUM_THREADS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|threads| *threads > 0)
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|threads| threads.get())
                .unwrap_or(1)
        })
}

/// `work(0)`, ..., `work(count - 1)`, run on scoped threads that take the next
/// unstarted index in turn, returned in index order. Each result depends only
/// on its index, so the output equals that of a sequential loop.
fn parallel_map<T: Send>(count: usize, work: &(dyn Fn(usize) -> T + Sync)) -> Vec<T> {
    let threads = worker_threads().min(count);
    if threads <= 1 {
        return (0..count).map(work).collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut finished: Vec<(usize, T)> = Vec::with_capacity(count);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if index >= count {
                            break done;
                        }
                        done.push((index, work(index)));
                    }
                })
            })
            .collect();
        for handle in handles {
            match handle.join() {
                Ok(done) => finished.extend(done),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
    });
    finished.sort_unstable_by_key(|(index, _)| *index);
    finished.into_iter().map(|(_, result)| result).collect()
}

/// Compute PSDS and its per-class curves.
pub fn psds(
    references: &[Event],
    tracks: &[ScoreTrack],
    recordings: &[Recording],
    config: &PsdsConfig,
) -> Result<PsdsResult, ValidationError> {
    config.validate()?;
    validate_recordings(recordings)?;
    validate_events(references, Some(recordings))?;

    let durations: BTreeMap<u32, f64> = recordings
        .iter()
        .map(|recording| (recording.recording_id, recording.duration))
        .collect();

    let mut seen_recordings = BTreeSet::new();
    for track in tracks {
        if !seen_recordings.insert(track.recording_id) {
            return Err(ValidationError::DuplicateScoreTrack {
                recording_id: track.recording_id,
            });
        }
        if !durations.contains_key(&track.recording_id) {
            return Err(ValidationError::UnknownRecording {
                recording_id: track.recording_id,
                class_id: 0,
            });
        }
        if track.class_ids.is_empty() {
            return Err(ValidationError::InvalidScoreTrack {
                recording_id: track.recording_id,
                reason: "no class columns",
            });
        }
        let mut unique_classes = BTreeSet::new();
        for class_id in &track.class_ids {
            if !unique_classes.insert(*class_id) {
                return Err(ValidationError::InvalidScoreTrack {
                    recording_id: track.recording_id,
                    reason: "duplicate class column",
                });
            }
        }
        if track.boundaries.len() < 2 {
            return Err(ValidationError::InvalidScoreTrack {
                recording_id: track.recording_id,
                reason: "fewer than two frame boundaries",
            });
        }
        for pair in track.boundaries.windows(2) {
            if !(pair[0].is_finite() && pair[1].is_finite()) || pair[1] <= pair[0] {
                return Err(ValidationError::InvalidScoreTrack {
                    recording_id: track.recording_id,
                    reason: "frame boundaries must increase",
                });
            }
        }
        let duration = durations[&track.recording_id];
        if track.boundaries[0] != 0.0 || *track.boundaries.last().unwrap() != duration {
            return Err(ValidationError::InvalidScoreTrack {
                recording_id: track.recording_id,
                reason: "score boundaries must cover the entire recording from zero to duration",
            });
        }
        let expected = track.n_frames() * track.class_ids.len();
        if track.scores.len() != expected {
            return Err(ValidationError::InvalidScoreTrack {
                recording_id: track.recording_id,
                reason: "score matrix has the wrong number of values",
            });
        }
        if track.scores.iter().any(|score| !score.is_finite()) {
            return Err(ValidationError::InvalidScoreTrack {
                recording_id: track.recording_id,
                reason: "non-finite score",
            });
        }
    }

    // Classes must match exactly on both sides: metrics over an unscored class
    // and scores without references are both meaningless for PSDS.
    let score_classes: BTreeSet<u32> = tracks
        .iter()
        .flat_map(|track| track.class_ids.iter().copied())
        .collect();
    let reference_classes: BTreeSet<u32> = references.iter().map(|event| event.class_id).collect();
    if score_classes != reference_classes {
        return Err(ValidationError::ClassVocabularyMismatch);
    }
    for recording_id in durations.keys() {
        if !seen_recordings.contains(recording_id) {
            return Err(ValidationError::InvalidScoreTrack {
                recording_id: *recording_id,
                reason: "missing score track",
            });
        }
    }
    for track in tracks {
        if track.class_ids.iter().copied().collect::<BTreeSet<_>>() != score_classes {
            return Err(ValidationError::InvalidScoreTrack {
                recording_id: track.recording_id,
                reason: "score track must contain every evaluated class",
            });
        }
    }
    let classes: Vec<u32> = score_classes.iter().copied().collect();
    let class_index: BTreeMap<u32, usize> = classes
        .iter()
        .enumerate()
        .map(|(index, class_id)| (*class_id, index))
        .collect();

    // Reference events per (recording, class) and class totals.
    let mut references_by_recording: BTreeMap<u32, Vec<Vec<(f64, f64)>>> =
        std::collections::BTreeMap::new();
    let mut reference_count = vec![0_u64; classes.len()];
    let mut reference_duration = vec![0.0_f64; classes.len()];
    for event in references {
        let index = class_index[&event.class_id];
        references_by_recording
            .entry(event.recording_id)
            .or_insert_with(|| vec![Vec::new(); classes.len()])[index]
            .push((event.onset, event.offset));
    }
    // Counts and durations describe the merged references.
    for per_class in references_by_recording.values_mut() {
        for (index, intervals) in per_class.iter_mut().enumerate() {
            merge_connected(intervals);
            reference_count[index] += intervals.len() as u64;
            reference_duration[index] += intervals.iter().map(|(on, off)| off - on).sum::<f64>();
        }
    }

    let dataset_duration: f64 = recordings.iter().map(|recording| recording.duration).sum();
    if dataset_duration <= 0.0 {
        return Err(ValidationError::InvalidParameter {
            field: "dataset_duration",
            value: dataset_duration,
        });
    }

    let n_cross = if config.cttc_threshold.is_some() {
        classes.len().saturating_sub(1)
    } else {
        0
    };
    let indexed: BTreeMap<u32, RecordingReferences> = references_by_recording
        .into_iter()
        .map(|(recording_id, by_class)| (recording_id, RecordingReferences::new(by_class)))
        .collect();
    let no_references = RecordingReferences::new(vec![Vec::new(); classes.len()]);

    for (class_index_value, class_id) in classes.iter().enumerate() {
        if reference_count[class_index_value] == 0 {
            return Err(ValidationError::ClassWithoutReferences {
                class_id: *class_id,
            });
        }
    }

    // Count changes at each distinct score, per class, over all recordings. Each
    // (track, column) pair is independent; the results are joined in the order
    // of a sequential loop over tracks and then columns.
    let jobs: Vec<(usize, usize)> = tracks
        .iter()
        .enumerate()
        .flat_map(|(track, data)| (0..data.class_ids.len()).map(move |column| (track, column)))
        .collect();
    let job_deltas = parallel_map(jobs.len(), &|job| {
        let (track_index, column) = jobs[job];
        let track = &tracks[track_index];
        let frames = track.n_frames();
        let n_classes = track.class_ids.len();
        let recording_references = indexed.get(&track.recording_id).unwrap_or(&no_references);
        let index = class_index[&track.class_ids[column]];
        let scores: Vec<f64> = (0..frames)
            .map(|frame| track.scores[frame * n_classes + column] as f64)
            .collect();
        track_deltas(
            &scores,
            &track.boundaries,
            recording_references,
            index,
            n_cross,
            config,
        )
    });
    let mut deltas: Vec<Vec<(f64, Delta)>> = vec![Vec::new(); classes.len()];
    for ((track_index, column), result) in jobs.iter().zip(job_deltas) {
        deltas[class_index[&tracks[*track_index].class_ids[*column]]].extend(result);
    }

    let unit = config.unit.seconds_per_unit();
    let pending: Vec<std::sync::Mutex<Vec<(f64, Delta)>>> =
        deltas.into_iter().map(std::sync::Mutex::new).collect();
    let class_results: Vec<ClassPsds> = parallel_map(classes.len(), &|class_index_value| {
        let class_id = &classes[class_index_value];
        let class_deltas = std::mem::take(&mut *pending[class_index_value].lock().unwrap());
        let n_reference = reference_count[class_index_value];

        let mut points = operating_points(class_deltas, n_cross, |tps, fps, cts| {
            let tpr = tps as f64 / n_reference as f64;
            let mut efpr = fps as f64 / dataset_duration;
            if config.alpha_ct > 0.0 {
                let mut cross_rates = Vec::with_capacity(cts.len());
                for (other_index, count) in cts.iter().enumerate() {
                    let other = if other_index < class_index_value {
                        other_index
                    } else {
                        other_index + 1
                    };
                    cross_rates.push(*count as f64 / reference_duration[other].max(1e-12));
                }
                if !cross_rates.is_empty() {
                    let mean = cross_rates.iter().sum::<f64>() / cross_rates.len() as f64;
                    efpr += config.alpha_ct * mean;
                }
            }
            (efpr * unit, tpr)
        });
        // (efpr, tpr): the raw PSDS coordinates are eFPR-first.

        // Pareto frontier: ascending eFPR, keep strictly increasing TPR.
        points.sort_by(|left, right| left.0.total_cmp(&right.0).then(left.1.total_cmp(&right.1)));
        let mut frontier: Vec<(f64, f64)> = Vec::with_capacity(points.len());
        let mut best = f64::NEG_INFINITY;
        for point in points {
            if point.1 > best {
                best = point.1;
                frontier.push(point);
            }
        }
        // Equal eFPR: keep the highest TPR (the last of the run).
        let mut deduped: Vec<(f64, f64)> = Vec::with_capacity(frontier.len());
        for point in frontier {
            match deduped.last_mut() {
                Some(last) if last.0 == point.0 => *last = point,
                _ => deduped.push(point),
            }
        }
        deduped.retain(|(efpr, _)| *efpr <= config.max_efpr);

        let efpr: Vec<f64> = deduped.iter().map(|(efpr, _)| *efpr).collect();
        let tpr: Vec<f64> = deduped.iter().map(|(_, tpr)| *tpr).collect();
        let score = staircase_auc(&tpr, &efpr, config.max_efpr);
        ClassPsds {
            class_id: *class_id,
            n_reference,
            reference_duration: reference_duration[class_index_value],
            psds: score,
            efpr,
            tpr,
        }
    });

    // Macro aggregation on the union of the per-class eFPR grids.
    let mut grid: Vec<f64> = class_results
        .iter()
        .flat_map(|class| class.efpr.iter().copied())
        .collect();
    grid.sort_by(f64::total_cmp);
    grid.dedup();

    let mut interpolated: Vec<Vec<f64>> = Vec::with_capacity(class_results.len());
    for class in &class_results {
        interpolated.push(
            grid.iter()
                .map(|x| step_value(&class.efpr, &class.tpr, *x))
                .collect(),
        );
    }

    let n_classes = class_results.len() as f64;
    let mut effective_tpr: Vec<f64> = Vec::with_capacity(grid.len());
    for column in 0..grid.len() {
        let values: Vec<f64> = interpolated.iter().map(|series| series[column]).collect();
        let mean = values.iter().sum::<f64>() / n_classes;
        let variance = values
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / n_classes;
        let penalised = mean - config.alpha_st * variance.sqrt();
        effective_tpr.push(penalised.max(0.0));
    }
    if let Some(last) = effective_tpr.last().copied() {
        effective_tpr.push(last);
        grid.push(config.max_efpr);
    }

    let score = staircase_auc(&effective_tpr, &grid, config.max_efpr);

    Ok(PsdsResult {
        psds: score,
        efpr: grid,
        tpr: effective_tpr,
        classes: class_results,
        dataset_duration,
        config: *config,
    })
}

/// Configuration for intersection-based F1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntersectionF1Config {
    /// DTC threshold on the detection length.
    pub dtc_threshold: f64,
    /// GTC threshold on the reference length.
    pub gtc_threshold: f64,
    /// Decimal places used when rounding criterion sums.
    pub time_decimals: u32,
}

impl Default for IntersectionF1Config {
    /// PSDS1 criteria: 0.7 on both sides.
    fn default() -> Self {
        Self {
            dtc_threshold: 0.7,
            gtc_threshold: 0.7,
            time_decimals: 6,
        }
    }
}

impl IntersectionF1Config {
    /// Validate the two fractions.
    pub fn validate(&self) -> Result<(), ValidationError> {
        for (field, value) in [
            ("dtc_threshold", self.dtc_threshold),
            ("gtc_threshold", self.gtc_threshold),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(ValidationError::InvalidParameter { field, value });
            }
        }
        Ok(())
    }
}

/// Per-class intersection-based F1 statistics.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassIntersectionF1 {
    /// Class identifier.
    pub class_id: u32,
    /// Number of merged references.
    pub n_reference: u64,
    /// References that satisfy GTC.
    pub n_true_positive: u64,
    /// Detections that fail DTC.
    pub n_false_positive: u64,
    /// References that do not satisfy GTC.
    pub n_false_negative: u64,
    /// `TP / (TP + FP)`, `None` without detections.
    pub precision: Option<f64>,
    /// `TP / n_reference`, `None` without references.
    pub recall: Option<f64>,
    /// Harmonic mean of precision and recall.
    pub f1: Option<f64>,
}

/// Intersection-based F1 at one decision threshold.
#[derive(Debug, Clone, PartialEq)]
pub struct IntersectionF1Result {
    /// References pooled over classes.
    pub n_reference: u64,
    /// True positives pooled over classes.
    pub n_true_positive: u64,
    /// False positives pooled over classes.
    pub n_false_positive: u64,
    /// False negatives pooled over classes.
    pub n_false_negative: u64,
    /// Micro precision.
    pub precision: Option<f64>,
    /// Micro recall.
    pub recall: Option<f64>,
    /// Micro F1.
    pub f1: Option<f64>,
    /// Mean of the defined per-class F1 values.
    pub macro_f1: Option<f64>,
    /// Decision threshold.
    pub threshold: f64,
    /// Per-class statistics, sorted by class id.
    pub classes: Vec<ClassIntersectionF1>,
    /// Criteria used.
    pub config: IntersectionF1Config,
}

struct PreparedF1 {
    classes: Vec<u32>,
    class_index: BTreeMap<u32, usize>,
    indexed: BTreeMap<u32, RecordingReferences>,
    reference_count: Vec<u64>,
}

fn prepare_f1(
    references: &[Event],
    tracks: &[ScoreTrack],
    recordings: &[Recording],
) -> Result<PreparedF1, ValidationError> {
    validate_recordings(recordings)?;
    validate_events(references, Some(recordings))?;

    let durations: BTreeMap<u32, f64> = recordings
        .iter()
        .map(|recording| (recording.recording_id, recording.duration))
        .collect();

    let mut seen_recordings = BTreeSet::new();
    for track in tracks {
        if !seen_recordings.insert(track.recording_id) {
            return Err(ValidationError::DuplicateScoreTrack {
                recording_id: track.recording_id,
            });
        }
        if !durations.contains_key(&track.recording_id) {
            return Err(ValidationError::UnknownRecording {
                recording_id: track.recording_id,
                class_id: 0,
            });
        }
        if track.class_ids.is_empty() {
            return Err(ValidationError::InvalidScoreTrack {
                recording_id: track.recording_id,
                reason: "no class columns",
            });
        }
        let mut unique_classes = BTreeSet::new();
        for class_id in &track.class_ids {
            if !unique_classes.insert(*class_id) {
                return Err(ValidationError::InvalidScoreTrack {
                    recording_id: track.recording_id,
                    reason: "duplicate class column",
                });
            }
        }
        if track.boundaries.len() < 2 {
            return Err(ValidationError::InvalidScoreTrack {
                recording_id: track.recording_id,
                reason: "fewer than two frame boundaries",
            });
        }
        for pair in track.boundaries.windows(2) {
            if !(pair[0].is_finite() && pair[1].is_finite()) || pair[1] <= pair[0] {
                return Err(ValidationError::InvalidScoreTrack {
                    recording_id: track.recording_id,
                    reason: "frame boundaries must increase",
                });
            }
        }
        let duration = durations[&track.recording_id];
        if track.boundaries[0] != 0.0 || *track.boundaries.last().unwrap() != duration {
            return Err(ValidationError::InvalidScoreTrack {
                recording_id: track.recording_id,
                reason: "score boundaries must cover the entire recording from zero to duration",
            });
        }
        let expected = track.n_frames() * track.class_ids.len();
        if track.scores.len() != expected {
            return Err(ValidationError::InvalidScoreTrack {
                recording_id: track.recording_id,
                reason: "score matrix has the wrong number of values",
            });
        }
        if track.scores.iter().any(|score| !score.is_finite()) {
            return Err(ValidationError::InvalidScoreTrack {
                recording_id: track.recording_id,
                reason: "non-finite score",
            });
        }
    }

    let score_classes: BTreeSet<u32> = tracks
        .iter()
        .flat_map(|track| track.class_ids.iter().copied())
        .collect();
    let reference_classes: BTreeSet<u32> = references.iter().map(|event| event.class_id).collect();
    if score_classes != reference_classes {
        return Err(ValidationError::ClassVocabularyMismatch);
    }
    for recording_id in durations.keys() {
        if !seen_recordings.contains(recording_id) {
            return Err(ValidationError::InvalidScoreTrack {
                recording_id: *recording_id,
                reason: "missing score track",
            });
        }
    }
    for track in tracks {
        if track.class_ids.iter().copied().collect::<BTreeSet<_>>() != score_classes {
            return Err(ValidationError::InvalidScoreTrack {
                recording_id: track.recording_id,
                reason: "score track must contain every evaluated class",
            });
        }
    }

    let classes: Vec<u32> = score_classes.iter().copied().collect();
    let class_index: BTreeMap<u32, usize> = classes
        .iter()
        .enumerate()
        .map(|(index, class_id)| (*class_id, index))
        .collect();

    let mut references_by_recording: BTreeMap<u32, Vec<Vec<(f64, f64)>>> = BTreeMap::new();
    let mut reference_count = vec![0_u64; classes.len()];
    for event in references {
        let index = class_index[&event.class_id];
        references_by_recording
            .entry(event.recording_id)
            .or_insert_with(|| vec![Vec::new(); classes.len()])[index]
            .push((event.onset, event.offset));
    }
    for per_class in references_by_recording.values_mut() {
        for (index, intervals) in per_class.iter_mut().enumerate() {
            merge_connected(intervals);
            reference_count[index] += intervals.len() as u64;
        }
    }

    let indexed = references_by_recording
        .into_iter()
        .map(|(recording_id, by_class)| (recording_id, RecordingReferences::new(by_class)))
        .collect();

    Ok(PreparedF1 {
        classes,
        class_index,
        indexed,
        reference_count,
    })
}

fn f1_counts(
    track: &ScoreTrack,
    column: usize,
    references: &[Vec<(f64, f64)>],
    class_index: usize,
    threshold: f64,
    config: &IntersectionF1Config,
) -> (u64, u64) {
    let frames = track.n_frames();
    let n_classes = track.class_ids.len();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut start: Option<usize> = None;
    for frame in 0..frames {
        let active = track.scores[frame * n_classes + column] as f64 >= threshold;
        match (active, start) {
            (true, None) => start = Some(frame),
            (false, Some(run_start)) => {
                runs.push((run_start, frame));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(run_start) = start {
        runs.push((run_start, frames));
    }
    let spans: Vec<(f64, f64)> = runs
        .iter()
        .map(|(start, end)| (track.boundaries[*start], track.boundaries[*end]))
        .collect();
    let relevant: Vec<bool> = spans
        .iter()
        .map(|span| {
            let covered: f64 = references[class_index]
                .iter()
                .map(|reference| intersection(*span, *reference))
                .sum();
            meets(
                covered,
                config.dtc_threshold,
                span.1 - span.0,
                config.time_decimals,
            )
        })
        .collect();
    let mut true_positive = 0_u64;
    for reference in &references[class_index] {
        let covered: f64 = spans
            .iter()
            .zip(&relevant)
            .filter(|(_, relevant)| **relevant)
            .map(|(span, _)| intersection(*span, *reference))
            .sum();
        if meets(
            covered,
            config.gtc_threshold,
            reference.1 - reference.0,
            config.time_decimals,
        ) {
            true_positive += 1;
        }
    }
    let false_positive = relevant.iter().filter(|relevant| !**relevant).count() as u64;
    (true_positive, false_positive)
}

fn f1_at(
    prepared: &PreparedF1,
    tracks: &[ScoreTrack],
    threshold: f64,
    config: &IntersectionF1Config,
) -> IntersectionF1Result {
    let mut true_positive = vec![0_u64; prepared.classes.len()];
    let mut false_positive = vec![0_u64; prepared.classes.len()];
    let no_references = vec![Vec::new(); prepared.classes.len()];
    for track in tracks {
        let references = prepared
            .indexed
            .get(&track.recording_id)
            .map(|references| &references.by_class)
            .unwrap_or(&no_references);
        for (column, class_id) in track.class_ids.iter().enumerate() {
            let index = prepared.class_index[class_id];
            let (tp, fp) = f1_counts(track, column, references, index, threshold, config);
            true_positive[index] += tp;
            false_positive[index] += fp;
        }
    }

    let classes: Vec<ClassIntersectionF1> = prepared
        .classes
        .iter()
        .enumerate()
        .map(|(index, class_id)| {
            let tp = true_positive[index];
            let fp = false_positive[index];
            let n_reference = prepared.reference_count[index];
            let fn_ = n_reference.saturating_sub(tp);
            let precision = if tp + fp > 0 {
                Some(tp as f64 / (tp + fp) as f64)
            } else {
                Some(0.0)
            };
            let recall = if n_reference > 0 {
                Some(tp as f64 / n_reference as f64)
            } else {
                Some(0.0)
            };
            let f1 = match (precision, recall) {
                (Some(precision), Some(recall)) if precision + recall > 0.0 => {
                    Some(2.0 * precision * recall / (precision + recall))
                }
                _ => Some(0.0),
            };
            ClassIntersectionF1 {
                class_id: *class_id,
                n_reference,
                n_true_positive: tp,
                n_false_positive: fp,
                n_false_negative: fn_,
                precision,
                recall,
                f1,
            }
        })
        .collect();

    let n_reference: u64 = classes.iter().map(|class| class.n_reference).sum();
    let n_true_positive: u64 = classes.iter().map(|class| class.n_true_positive).sum();
    let n_false_positive: u64 = classes.iter().map(|class| class.n_false_positive).sum();
    let n_false_negative: u64 = classes.iter().map(|class| class.n_false_negative).sum();
    let precision = if n_true_positive + n_false_positive > 0 {
        Some(n_true_positive as f64 / (n_true_positive + n_false_positive) as f64)
    } else {
        Some(0.0)
    };
    let recall = if n_reference > 0 {
        Some(n_true_positive as f64 / n_reference as f64)
    } else {
        Some(0.0)
    };
    let f1 = match (precision, recall) {
        (Some(precision), Some(recall)) if precision + recall > 0.0 => {
            Some(2.0 * precision * recall / (precision + recall))
        }
        _ => Some(0.0),
    };
    let macro_f1 = if classes.is_empty() {
        None
    } else {
        Some(
            classes
                .iter()
                .map(|class| class.f1.unwrap_or(0.0))
                .sum::<f64>()
                / classes.len() as f64,
        )
    };

    IntersectionF1Result {
        n_reference,
        n_true_positive,
        n_false_positive,
        n_false_negative,
        precision,
        recall,
        f1,
        macro_f1,
        threshold,
        classes,
        config: *config,
    }
}

/// Intersection-based F1 at one decision threshold.
pub fn intersection_f1(
    references: &[Event],
    tracks: &[ScoreTrack],
    recordings: &[Recording],
    threshold: f64,
    config: &IntersectionF1Config,
) -> Result<IntersectionF1Result, ValidationError> {
    config.validate()?;
    if !threshold.is_finite() {
        return Err(ValidationError::InvalidParameter {
            field: "threshold",
            value: threshold,
        });
    }
    let prepared = prepare_f1(references, tracks, recordings)?;
    Ok(f1_at(&prepared, tracks, threshold, config))
}

/// Best intersection-based F1 over the distinct scores.
///
/// The threshold is chosen to maximise the mean of the defined per-class F1
/// values, matching the macro-averaged best F-score of `sed_scores_eval`.
pub fn best_intersection_f1(
    references: &[Event],
    tracks: &[ScoreTrack],
    recordings: &[Recording],
    config: &IntersectionF1Config,
) -> Result<IntersectionF1Result, ValidationError> {
    config.validate()?;
    let prepared = prepare_f1(references, tracks, recordings)?;
    let mut thresholds: Vec<f64> = tracks
        .iter()
        .flat_map(|track| track.scores.iter().map(|score| *score as f64))
        .collect();
    thresholds.sort_by(|left, right| left.total_cmp(right));
    thresholds.dedup();
    if thresholds.is_empty() {
        return Ok(f1_at(&prepared, tracks, f64::INFINITY, config));
    }
    let mut best = f1_at(&prepared, tracks, thresholds[0], config);
    for threshold in thresholds.into_iter().skip(1) {
        let current = f1_at(&prepared, tracks, threshold, config);
        let better = match (current.macro_f1, best.macro_f1) {
            (Some(current), Some(best)) => current > best,
            (Some(_), None) => true,
            _ => false,
        };
        if better {
            best = current;
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    //! The sweep against the direct method: evaluate every distinct score
    //! separately, from scratch. Both must give identical counts.

    use super::*;

    /// Criterion counts of one class at one threshold.
    ///
    /// `cts` holds one cross-trigger count per other class when the profile has a
    /// cross-trigger criterion, and is empty otherwise.
    #[derive(Debug, Clone, Default, PartialEq)]
    struct Stats {
        tps: i64,
        fps: i64,
        cts: Vec<i64>,
    }

    impl Delta {
        fn between(current: &Stats, next: &Stats) -> Delta {
            let cts = current
                .cts
                .iter()
                .zip(&next.cts)
                .enumerate()
                .filter(|(_, (left, right))| left != right)
                .map(|(index, (left, right))| (index as u32, left - right))
                .collect();
            Delta {
                tps: current.tps - next.tps,
                fps: current.fps - next.fps,
                cts,
            }
        }
    }

    /// DTC-relevant detections and the per-reference GTC outcome at one threshold.
    fn criterion_stats(
        detections: &[(f64, f64)],
        references: &[(f64, f64)],
        other_references: &[Vec<(f64, f64)>],
        config: &PsdsConfig,
    ) -> Stats {
        let decimals = config.time_decimals;
        let mut relevant = vec![false; detections.len()];
        for (index, detection) in detections.iter().enumerate() {
            let length = detection.1 - detection.0;
            let covered: f64 = references
                .iter()
                .map(|reference| intersection(*detection, *reference))
                .sum();
            relevant[index] =
                round_to(covered, decimals) >= round_to(config.dtc_threshold * length, decimals);
        }

        // GTC: only DTC-relevant detections contribute to a reference.
        let mut tps = 0_i64;
        for reference in references {
            let length = reference.1 - reference.0;
            let covered: f64 = detections
                .iter()
                .zip(&relevant)
                .filter(|(_, is_relevant)| **is_relevant)
                .map(|(detection, _)| intersection(*detection, *reference))
                .sum();
            if round_to(covered, decimals) >= round_to(config.gtc_threshold * length, decimals) {
                tps += 1;
            }
        }

        // `other_references` is empty when the profile has no cross-trigger criterion.
        let mut cts = vec![0_i64; other_references.len()];
        if let Some(cttc_threshold) = config.cttc_threshold {
            for (index, detection) in detections.iter().enumerate() {
                if relevant[index] {
                    continue;
                }
                let length = detection.1 - detection.0;
                for (other_index, references) in other_references.iter().enumerate() {
                    let covered: f64 = references
                        .iter()
                        .map(|reference| intersection(*detection, *reference))
                        .sum();
                    if round_to(covered, decimals) >= round_to(cttc_threshold * length, decimals) {
                        cts[other_index] += 1;
                    }
                }
            }
        }

        Stats {
            tps,
            fps: detections.len() as i64 - relevant.iter().filter(|flag| **flag).count() as i64,
            cts,
        }
    }

    /// Maximal runs of frames with `score >= threshold`.
    fn detections_at(scores: &[f64], boundaries: &[f64], threshold: f64) -> Vec<(f64, f64)> {
        let mut detections = Vec::new();
        let mut start: Option<usize> = None;
        for (index, score) in scores.iter().enumerate() {
            if *score >= threshold {
                if start.is_none() {
                    start = Some(index);
                }
            } else if let Some(start) = start.take() {
                detections.push((boundaries[start], boundaries[index]));
            }
        }
        if let Some(start) = start {
            detections.push((boundaries[start], boundaries[scores.len()]));
        }
        detections
    }

    fn unique_sorted(values: &mut [f64]) -> Vec<f64> {
        values.sort_by(f64::total_cmp);
        let mut unique: Vec<f64> = Vec::with_capacity(values.len());
        for value in values.iter() {
            if unique.last().is_none_or(|last| *last != *value) {
                unique.push(*value);
            }
        }
        unique
    }

    /// Deltas of one class in one recording, threshold by threshold.
    fn direct_deltas(
        scores: &[f64],
        boundaries: &[f64],
        by_class: &[Vec<(f64, f64)>],
        index: usize,
        config: &PsdsConfig,
    ) -> Vec<(f64, Delta)> {
        let mut thresholds = scores.to_vec();
        let thresholds = unique_sorted(&mut thresholds);
        let other_references: Vec<Vec<(f64, f64)>> = if config.cttc_threshold.is_some() {
            (0..by_class.len())
                .filter(|other| *other != index)
                .map(|other| by_class[other].clone())
                .collect()
        } else {
            Vec::new()
        };
        let per_threshold: Vec<Stats> = thresholds
            .iter()
            .map(|threshold| {
                let detections = detections_at(scores, boundaries, *threshold);
                criterion_stats(&detections, &by_class[index], &other_references, config)
            })
            .collect();
        let mut deltas = Vec::new();
        for (position, threshold) in thresholds.iter().enumerate() {
            let next = per_threshold
                .get(position + 1)
                .cloned()
                .unwrap_or_else(|| Stats {
                    tps: 0,
                    fps: 0,
                    cts: vec![0; per_threshold[0].cts.len()],
                });
            let delta = Delta::between(&per_threshold[position], &next);
            if !delta.is_zero() {
                deltas.push((*threshold, delta));
            }
        }
        deltas
    }

    /// Small deterministic generator (xorshift64*), so the test needs no crate.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }

        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1_u64 << 53) as f64
        }
    }

    #[test]
    fn sweep_matches_direct_evaluation() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut cases = 0;
        for case in 0..3000 {
            let frames = 1 + rng.below(40) as usize;
            let n_classes = 1 + rng.below(4) as usize;
            // Uneven frame edges; some cases use edges that are not exact in binary.
            let mut boundaries = vec![0.0];
            for _ in 0..frames {
                let step = if case % 3 == 0 {
                    0.04
                } else {
                    0.01 + rng.unit() * 0.3
                };
                boundaries.push(boundaries.last().unwrap() + step);
            }
            let duration = *boundaries.last().unwrap();
            let mut by_class = vec![Vec::new(); n_classes];
            for intervals in by_class.iter_mut() {
                for _ in 0..rng.below(5) {
                    let (onset, offset) = if rng.below(3) == 0 {
                        // Exactly on frame edges, including the recording end.
                        let first = rng.below(frames as u64) as usize;
                        let last = first + 1 + rng.below((frames - first) as u64) as usize;
                        (boundaries[first], boundaries[last])
                    } else {
                        let onset = rng.unit() * duration;
                        (
                            onset,
                            (onset + 0.001 + rng.unit() * duration * 0.5).min(duration),
                        )
                    };
                    if offset > onset {
                        intervals.push((onset, offset));
                    }
                }
                merge_connected(intervals);
            }
            let references = RecordingReferences::new(by_class.clone());
            // Few distinct levels give many ties; f32 rounding as in the library.
            let levels = 1 + rng.below(8);
            let scores: Vec<f64> = (0..frames)
                .map(|_| {
                    if case % 2 == 0 {
                        (rng.below(levels) as f64 / levels as f64) as f32 as f64
                    } else {
                        rng.unit() as f32 as f64
                    }
                })
                .collect();
            for config in [
                PsdsConfig::default(),
                PsdsConfig::psds2(),
                PsdsConfig {
                    dtc_threshold: rng.unit(),
                    gtc_threshold: rng.unit(),
                    cttc_threshold: Some(rng.unit()),
                    alpha_ct: 1.0,
                    ..PsdsConfig::default()
                },
                PsdsConfig {
                    dtc_threshold: 0.0,
                    gtc_threshold: 0.0,
                    cttc_threshold: Some(0.0),
                    alpha_ct: 1.0,
                    ..PsdsConfig::default()
                },
            ] {
                let n_cross = if config.cttc_threshold.is_some() {
                    n_classes - 1
                } else {
                    0
                };
                for index in 0..n_classes {
                    let expected = direct_deltas(&scores, &boundaries, &by_class, index, &config);
                    let found =
                        track_deltas(&scores, &boundaries, &references, index, n_cross, &config);
                    assert_eq!(found, expected, "case {case}, class {index}, {config:?}");
                    cases += 1;
                }
            }
        }
        assert!(cases > 10_000);
    }
}
