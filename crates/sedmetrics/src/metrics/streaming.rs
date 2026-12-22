//! Experimental immutable CREATE alert evaluation.
use crate::{
    Event, Recording,
    validation::{validate_events, validate_recordings},
};
use std::collections::{BTreeMap, BTreeSet};

/// A CREATE alert on a recording clock.
#[derive(Debug, Clone)]
pub struct CreateAlert {
    /// Recording identity.
    pub recording_id: u32,
    /// Unique alert identity within recording.
    pub alert_id: u64,
    /// Class identity.
    pub class_id: u32,
    /// Decision availability time in seconds.
    pub emitted_at: f64,
    /// Latest audio available at emission.
    pub audio_available_until: f64,
    /// Latest audio actually consumed, when known.
    pub latest_audio_used: Option<f64>,
}

/// Settings of the experimental protocol. All times are in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamingConfig {
    /// Evaluated class vocabulary; nonempty, without repetition.
    pub class_ids: Vec<u32>,
    /// Longest delay after the onset at which an alert can match.
    pub matching_window: f64,
    /// Delays at which recall is reported.
    pub deadlines: Vec<f64>,
    /// Upper limit of the area under deadline recall.
    pub horizon: f64,
    /// Added to the window and to the deadlines to absorb floating-point
    /// rounding; 0 compares exactly. An alert before the onset never matches.
    pub time_tolerance: f64,
}

/// Counts and rates of one class.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassStreaming {
    /// Class identity.
    pub class_id: u32,
    /// Total references.
    pub n_reference: usize,
    /// References whose entire matching window was observed.
    pub n_observed: usize,
    /// References with windows truncated by clip end.
    pub n_censored: usize,
    /// Matches to fully observed references.
    pub n_matched: usize,
    /// Matches to censored references.
    pub n_censored_matched: usize,
    /// Unmatched CREATE alerts.
    pub n_false_alerts: usize,
    /// Recall at each requested deadline.
    pub deadline_recall: Vec<Option<f64>>,
    /// Normalized area under deadline recall.
    pub audr: Option<f64>,
    /// Unmatched alerts per hour of all evaluated audio.
    pub false_alerts_per_hour: Option<f64>,
}

/// Result for fixed assignment, including censored counts and exposure.
#[derive(Debug, Clone)]
pub struct StreamingResult {
    /// Total references.
    pub n_reference: usize,
    /// References whose entire matching window was observed.
    pub n_observed: usize,
    /// References with windows truncated by clip end.
    pub n_censored: usize,
    /// Matches to fully observed references.
    pub n_matched: usize,
    /// Matches to censored references.
    pub n_censored_matched: usize,
    /// Unmatched CREATE alerts.
    pub n_false_alerts: usize,
    /// Total observed audio duration, seconds.
    pub exposure_seconds: f64,
    /// Recall at each requested deadline.
    pub deadline_recall: Vec<Option<f64>>,
    /// Normalized area under deadline recall.
    pub audr: Option<f64>,
    /// Unmatched alerts per hour.
    pub false_alerts_per_hour: Option<f64>,
    /// Matched delays for the fully observed cohort.
    pub delays: Vec<f64>,
    /// Matched `(reference index, alert index)` pairs including censored events.
    pub matches: Vec<(usize, usize)>,
    /// The same counts and rates per class, in vocabulary order.
    pub classes: Vec<ClassStreaming>,
}

#[derive(Clone, Copy, Default)]
struct Cell {
    count: usize,
    delay: f64,
    step: u8,
}

/// Maximum-cardinality, minimum-total-delay matching of one group.
///
/// `delay(i, j)` is the delay of alert `j` for reference `i`; references are in
/// onset order and alerts in emission order, so the eligible alerts of a
/// reference (`0 <= delay <= window`) form a contiguous range, and both ends of
/// that range move forward from one reference to the next. References whose
/// ranges overlap form one component; components share no alert, so each is
/// solved on its own table. The table of a component has only its own
/// references and alerts, instead of the whole group's.
///
/// `found(i, j)` is called for each matched pair, last pair first.
fn match_group(
    n_references: usize,
    n_alerts: usize,
    window: f64,
    delay: &dyn Fn(usize, usize) -> f64,
    found: &mut dyn FnMut(usize, usize),
) -> Result<(), String> {
    let range = |i: usize| {
        let start = partition_point(n_alerts, |j| delay(i, j) < 0.0);
        let end = partition_point(n_alerts, |j| delay(i, j) <= window);
        (start, end.max(start))
    };
    let mut first = 0;
    while first < n_references {
        let (low, mut high) = range(first);
        if low == high {
            first += 1;
            continue;
        }
        let mut end = first + 1;
        let mut next = first + 1;
        while next < n_references {
            let (start, stop) = range(next);
            if start == stop {
                next += 1;
            } else if start < high {
                high = high.max(stop);
                next += 1;
                end = next;
            } else {
                break;
            }
        }
        match_component(first, end, low, high, window, delay, found)?;
        first = end;
    }
    Ok(())
}

/// First index in `0..len` where `keep` is false, for a monotone `keep`.
fn partition_point(len: usize, keep: impl Fn(usize) -> bool) -> usize {
    let (mut low, mut high) = (0, len);
    while low < high {
        let middle = low + (high - low) / 2;
        if keep(middle) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    low
}

/// The dynamic programme over references `first..end` and alerts `low..high`.
fn match_component(
    first: usize,
    end: usize,
    low: usize,
    high: usize,
    window: f64,
    delay: &dyn Fn(usize, usize) -> f64,
    found: &mut dyn FnMut(usize, usize),
) -> Result<(), String> {
    let rows = end - first;
    let width = high - low + 1;
    let size = (rows + 1)
        .checked_mul(width)
        .ok_or("matching table too large")?;
    let mut table = vec![Cell::default(); size];
    for i in 0..=rows {
        for j in 0..=(high - low) {
            if i == 0 && j == 0 {
                continue;
            }
            let mut best = Cell {
                count: 0,
                delay: f64::INFINITY,
                step: 0,
            };
            let mut consider = |candidate: Cell, step| {
                if candidate.count > best.count
                    || (candidate.count == best.count && candidate.delay < best.delay)
                {
                    best = Cell { step, ..candidate };
                }
            };
            if i > 0 {
                consider(table[(i - 1) * width + j], 1);
            }
            if j > 0 {
                consider(table[i * width + j - 1], 2);
            }
            if i > 0 && j > 0 {
                let d = delay(first + i - 1, low + j - 1);
                if d >= 0.0 && d <= window {
                    let prev = table[(i - 1) * width + j - 1];
                    consider(
                        Cell {
                            count: prev.count + 1,
                            delay: prev.delay + d,
                            step: 0,
                        },
                        3,
                    );
                }
            }
            table[i * width + j] = best;
        }
    }
    let (mut i, mut j) = (rows, high - low);
    while i > 0 || j > 0 {
        match table[i * width + j].step {
            1 => i -= 1,
            2 => j -= 1,
            3 => {
                found(first + i - 1, low + j - 1);
                i -= 1;
                j -= 1;
            }
            _ => return Err("invalid matching table".into()),
        }
    }
    Ok(())
}

/// Maximum-cardinality, minimum-total-delay fixed matching, then cohort metrics.
pub fn evaluate_streaming(
    references: &[Event],
    alerts: &[CreateAlert],
    recordings: &[Recording],
    config: &StreamingConfig,
) -> Result<StreamingResult, String> {
    let StreamingConfig {
        class_ids,
        matching_window,
        deadlines,
        horizon,
        time_tolerance,
    } = config;
    let (window, horizon, tolerance) = (*matching_window, *horizon, *time_tolerance);
    validate_recordings(recordings).map_err(|e| e.to_string())?;
    validate_events(references, Some(recordings)).map_err(|e| e.to_string())?;
    let vocabulary: BTreeSet<u32> = class_ids.iter().copied().collect();
    if vocabulary.is_empty() || vocabulary.len() != class_ids.len() {
        return Err("class vocabulary must be nonempty and unique".into());
    }
    if references
        .iter()
        .any(|event| !vocabulary.contains(&event.class_id))
        || alerts
            .iter()
            .any(|alert| !vocabulary.contains(&alert.class_id))
    {
        return Err("reference or alert contains an unknown class".into());
    }
    if !window.is_finite()
        || window <= 0.0
        || !horizon.is_finite()
        || horizon <= 0.0
        || deadlines.iter().any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err(
            "window and horizon must be positive and deadlines nonnegative and finite".into(),
        );
    }
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err("time_tolerance must be finite and nonnegative".into());
    }
    let window = window + tolerance;
    let durations: BTreeMap<u32, f64> = recordings
        .iter()
        .map(|r| (r.recording_id, r.duration))
        .collect();
    let mut ids = BTreeSet::new();
    let mut last = BTreeMap::new();
    for a in alerts {
        let duration = *durations
            .get(&a.recording_id)
            .ok_or("alert references an unknown recording")?;
        if !a.emitted_at.is_finite()
            || a.emitted_at < 0.0
            || a.emitted_at > duration
            || !a.audio_available_until.is_finite()
            || a.audio_available_until < 0.0
            || a.audio_available_until > duration
            || a.audio_available_until > a.emitted_at
        {
            return Err("invalid alert emission or availability time".into());
        }
        if a.latest_audio_used
            .is_some_and(|x| !x.is_finite() || x < 0.0 || x > a.audio_available_until)
        {
            return Err("invalid latest_audio_used".into());
        }
        if !ids.insert((a.recording_id, a.alert_id)) {
            return Err("duplicate alert identity".into());
        }
        if last
            .insert(a.recording_id, a.emitted_at)
            .is_some_and(|t| t > a.emitted_at)
        {
            return Err("alerts must be ordered by emission within each recording".into());
        }
    }
    let nr = references.len();
    let mut groups: BTreeMap<(u32, u32), (Vec<usize>, Vec<usize>)> = BTreeMap::new();
    for (i, r) in references.iter().enumerate() {
        groups
            .entry((r.recording_id, r.class_id))
            .or_default()
            .0
            .push(i);
    }
    for (j, a) in alerts.iter().enumerate() {
        groups
            .entry((a.recording_id, a.class_id))
            .or_default()
            .1
            .push(j);
    }
    let mut matches = Vec::new();
    for (_, (mut refs, mut preds)) in groups {
        refs.sort_by(|&a, &b| {
            references[a]
                .onset
                .total_cmp(&references[b].onset)
                .then(a.cmp(&b))
        });
        preds.sort_by(|&a, &b| {
            alerts[a]
                .emitted_at
                .total_cmp(&alerts[b].emitted_at)
                .then(a.cmp(&b))
        });
        let delay = |i: usize, j: usize| alerts[preds[j]].emitted_at - references[refs[i]].onset;
        match_group(refs.len(), preds.len(), window, &delay, &mut |i, j| {
            matches.push((refs[i], preds[j]));
        })?;
    }
    matches.sort_unstable();
    // A reference has at most one match, so index the matches by reference once.
    let mut alert_of: Vec<Option<usize>> = vec![None; nr];
    for &(reference, alert) in &matches {
        alert_of[reference] = Some(alert);
    }
    let exposure: f64 = recordings.iter().map(|r| r.duration).sum();
    if !exposure.is_finite() {
        return Err("total exposure must be finite".into());
    }

    // One cohort per class, then the pooled one.
    let slot: BTreeMap<u32, usize> = class_ids.iter().enumerate().map(|(i, c)| (*c, i)).collect();
    let mut cohorts = vec![Cohort::default(); class_ids.len()];
    let mut total = Cohort::default();
    for alert in alerts {
        total.alerts += 1;
        cohorts[slot[&alert.class_id]].alerts += 1;
    }
    for (i, r) in references.iter().enumerate() {
        // A window that ends with the recording is fully observed.
        let truncated = r.onset + matching_window > durations[&r.recording_id] + tolerance;
        let delay = alert_of[i].map(|j| alerts[j].emitted_at - r.onset);
        total.add(truncated, delay);
        cohorts[slot[&r.class_id]].add(truncated, delay);
    }
    if total
        .false_alerts_per_hour(exposure)
        .is_some_and(|v| !v.is_finite())
    {
        return Err("false-alert rate is not finite".into());
    }
    let classes = class_ids
        .iter()
        .zip(&cohorts)
        .map(|(class_id, cohort)| ClassStreaming {
            class_id: *class_id,
            n_reference: cohort.references,
            n_observed: cohort.observed(),
            n_censored: cohort.censored,
            n_matched: cohort.delays.len(),
            n_censored_matched: cohort.censored_matched,
            n_false_alerts: cohort.false_alerts(),
            deadline_recall: cohort.deadline_recall(deadlines, tolerance),
            audr: cohort.audr(horizon),
            false_alerts_per_hour: cohort.false_alerts_per_hour(exposure),
        })
        .collect();
    Ok(StreamingResult {
        n_reference: total.references,
        n_observed: total.observed(),
        n_censored: total.censored,
        n_matched: total.delays.len(),
        n_censored_matched: total.censored_matched,
        n_false_alerts: total.false_alerts(),
        exposure_seconds: exposure,
        deadline_recall: total.deadline_recall(deadlines, tolerance),
        audr: total.audr(horizon),
        false_alerts_per_hour: total.false_alerts_per_hour(exposure),
        delays: total.delays,
        matches,
        classes,
    })
}

/// References and alerts of one class, or of all of them.
#[derive(Debug, Clone, Default)]
struct Cohort {
    references: usize,
    censored: usize,
    censored_matched: usize,
    alerts: usize,
    /// Delays of matched, fully observed references.
    delays: Vec<f64>,
}

impl Cohort {
    fn add(&mut self, truncated: bool, delay: Option<f64>) {
        self.references += 1;
        self.censored += usize::from(truncated);
        match (truncated, delay) {
            (true, Some(_)) => self.censored_matched += 1,
            (false, Some(delay)) => self.delays.push(delay),
            (_, None) => {}
        }
    }

    fn observed(&self) -> usize {
        self.references - self.censored
    }

    fn false_alerts(&self) -> usize {
        self.alerts - self.delays.len() - self.censored_matched
    }

    fn deadline_recall(&self, deadlines: &[f64], tolerance: f64) -> Vec<Option<f64>> {
        let observed = self.observed();
        deadlines
            .iter()
            .map(|deadline| {
                (observed > 0).then(|| {
                    let limit = deadline + tolerance;
                    self.delays.iter().filter(|d| **d <= limit).count() as f64 / observed as f64
                })
            })
            .collect()
    }

    fn audr(&self, horizon: f64) -> Option<f64> {
        let observed = self.observed();
        (observed > 0).then(|| {
            self.delays
                .iter()
                .map(|d| (1.0 - d / horizon).max(0.0))
                .sum::<f64>()
                / observed as f64
        })
    }

    fn false_alerts_per_hour(&self, exposure: f64) -> Option<f64> {
        (exposure > 0.0).then(|| self.false_alerts() as f64 / exposure * 3600.0)
    }
}

#[cfg(test)]
mod tests {
    //! The component-wise matching against the table over the whole group.

    use super::*;

    fn config(matching_window: f64, deadline: f64, horizon: f64) -> StreamingConfig {
        StreamingConfig {
            class_ids: vec![0],
            matching_window,
            deadlines: vec![deadline],
            horizon,
            time_tolerance: 0.0,
        }
    }

    /// The matching as it was computed before components: one table over every
    /// reference and alert of the group.
    fn full_table_matching(
        references: &[Event],
        alerts: &[CreateAlert],
        window: f64,
    ) -> Vec<(usize, usize)> {
        let mut refs: Vec<usize> = (0..references.len()).collect();
        let mut preds: Vec<usize> = (0..alerts.len()).collect();
        refs.sort_by(|&a, &b| {
            references[a]
                .onset
                .total_cmp(&references[b].onset)
                .then(a.cmp(&b))
        });
        preds.sort_by(|&a, &b| {
            alerts[a]
                .emitted_at
                .total_cmp(&alerts[b].emitted_at)
                .then(a.cmp(&b))
        });
        let width = preds.len() + 1;
        let mut table = vec![Cell::default(); (refs.len() + 1) * width];
        for i in 0..=refs.len() {
            for j in 0..=preds.len() {
                if i == 0 && j == 0 {
                    continue;
                }
                let mut best = Cell {
                    count: 0,
                    delay: f64::INFINITY,
                    step: 0,
                };
                let mut consider = |candidate: Cell, step| {
                    if candidate.count > best.count
                        || (candidate.count == best.count && candidate.delay < best.delay)
                    {
                        best = Cell { step, ..candidate };
                    }
                };
                if i > 0 {
                    consider(table[(i - 1) * width + j], 1);
                }
                if j > 0 {
                    consider(table[i * width + j - 1], 2);
                }
                if i > 0 && j > 0 {
                    let delay = alerts[preds[j - 1]].emitted_at - references[refs[i - 1]].onset;
                    if delay >= 0.0 && delay <= window {
                        let prev = table[(i - 1) * width + j - 1];
                        consider(
                            Cell {
                                count: prev.count + 1,
                                delay: prev.delay + delay,
                                step: 0,
                            },
                            3,
                        );
                    }
                }
                table[i * width + j] = best;
            }
        }
        let (mut i, mut j) = (refs.len(), preds.len());
        let mut matches = Vec::new();
        while i > 0 || j > 0 {
            match table[i * width + j].step {
                1 => i -= 1,
                2 => j -= 1,
                _ => {
                    matches.push((refs[i - 1], preds[j - 1]));
                    i -= 1;
                    j -= 1;
                }
            }
        }
        matches.sort_unstable();
        matches
    }

    #[test]
    fn components_match_the_full_table() {
        let mut state: u64 = 0x1d87_2b41_a5c3_9e07;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        let recordings = [Recording {
            recording_id: 0,
            duration: 1000.0,
        }];
        for case in 0..4000 {
            // A coarse grid gives exact ties between alternative matchings.
            let grid = if case % 2 == 0 { 0.25 } else { 0.0 };
            let snap = |value: f64| {
                if grid > 0.0 {
                    (value / grid).round() * grid
                } else {
                    value
                }
            };
            let spread = [2.0, 6.0, 20.0][case % 3];
            let references: Vec<Event> = (0..(next() * 14.0) as usize)
                .map(|_| {
                    let onset = snap(next() * spread);
                    Event {
                        recording_id: 0,
                        class_id: 0,
                        onset,
                        offset: onset + 0.5,
                    }
                })
                .collect();
            let mut times: Vec<f64> = (0..(next() * 14.0) as usize)
                .map(|_| snap(next() * (spread + 2.0)))
                .collect();
            times.sort_by(f64::total_cmp);
            let alerts: Vec<CreateAlert> = times
                .iter()
                .enumerate()
                .map(|(id, &time)| CreateAlert {
                    recording_id: 0,
                    alert_id: id as u64,
                    class_id: 0,
                    emitted_at: time,
                    audio_available_until: time,
                    latest_audio_used: None,
                })
                .collect();
            let window: f64 = [0.25, 0.5, 1.0, 3.0][case % 4];
            let result =
                evaluate_streaming(&references, &alerts, &recordings, &config(window, 1.0, 5.0))
                    .expect("valid input");
            assert_eq!(
                result.matches,
                full_table_matching(&references, &alerts, window),
                "case {case}"
            );
        }
    }

    #[test]
    fn long_groups_do_not_need_a_table_over_the_whole_group() {
        // 30 000 events and alerts in one recording and class: a table over the
        // whole group would hold about 900 million cells (21 GB).
        let n = 30_000;
        let recordings = [Recording {
            recording_id: 0,
            duration: n as f64 * 10.0 + 10.0,
        }];
        let references: Vec<Event> = (0..n)
            .map(|k| Event {
                recording_id: 0,
                class_id: 0,
                onset: k as f64 * 10.0,
                offset: k as f64 * 10.0 + 1.0,
            })
            .collect();
        let alerts: Vec<CreateAlert> = (0..n)
            .map(|k| CreateAlert {
                recording_id: 0,
                alert_id: k as u64,
                class_id: 0,
                emitted_at: k as f64 * 10.0 + 0.3,
                audio_available_until: k as f64 * 10.0 + 0.3,
                latest_audio_used: None,
            })
            .collect();
        let result = evaluate_streaming(&references, &alerts, &recordings, &config(1.0, 0.5, 1.0))
            .expect("valid input");
        assert_eq!(result.n_matched, n);
        assert_eq!(result.n_false_alerts, 0);
    }
}
