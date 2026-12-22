//! Collar-based event eligibility and one-to-one matching.
//!
//! Matching policy is not shared with intersection-based evaluation (PSDS): a
//! pairwise overlap matcher is not a substitute for either protocol, and the two
//! must not be forced through a single generic matcher.

use crate::types::Event;
use crate::validation::ValidationError;

/// Collar configuration for event-based evaluation.
///
/// A prediction is eligible for a reference when the classes and recordings
/// agree, the absolute onset difference is at most [`CollarConfig::onset_collar`],
/// and (when [`CollarConfig::evaluate_offset`] is set) the absolute offset
/// difference is at most `max(offset_collar, offset_ratio * reference_duration)`.
///
/// Comparisons are exact (`<=`) by default. A difference that equals a collar in
/// decimal can exceed it in binary floating point; a small
/// [`CollarConfig::time_tolerance`] accepts those pairs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CollarConfig {
    /// Onset tolerance in seconds. Must be finite and nonnegative.
    pub onset_collar: f64,
    /// Absolute offset tolerance in seconds. Must be finite and nonnegative.
    pub offset_collar: f64,
    /// Offset tolerance as a fraction of the reference event duration.
    /// Must be finite and nonnegative.
    pub offset_ratio: f64,
    /// Whether offset agreement is required. When false, only onsets are
    /// evaluated (a documented onset-only protocol).
    pub evaluate_offset: bool,
    /// Seconds added to both tolerances to absorb floating-point rounding.
    /// Must be finite and nonnegative; 0 compares exactly.
    pub time_tolerance: f64,
}

impl Default for CollarConfig {
    /// The collars used by the `dcase2016` profile: 200 ms onset,
    /// `max(200 ms, 20 % of reference duration)` offset, offset evaluated.
    fn default() -> Self {
        Self {
            onset_collar: 0.2,
            offset_collar: 0.2,
            offset_ratio: 0.2,
            evaluate_offset: true,
            time_tolerance: 0.0,
        }
    }
}

impl CollarConfig {
    /// Largest accepted onset difference.
    pub fn onset_tolerance(&self) -> f64 {
        self.onset_collar + self.time_tolerance
    }

    /// Offset tolerance for a reference event of the given duration.
    pub fn offset_tolerance(&self, reference_duration: f64) -> f64 {
        self.offset_collar
            .max(self.offset_ratio * reference_duration)
            + self.time_tolerance
    }

    /// Check that all collar parameters are finite and nonnegative.
    pub fn validate(&self) -> Result<(), ValidationError> {
        for (field, value) in [
            ("onset_collar", self.onset_collar),
            ("offset_collar", self.offset_collar),
            ("offset_ratio", self.offset_ratio),
            ("time_tolerance", self.time_tolerance),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(ValidationError::InvalidCollar { field, value });
            }
        }
        Ok(())
    }
}

/// Whether `prediction` is eligible for `reference` under `config`, ignoring
/// the class. Used to count substitutions after per-class matching.
pub fn is_eligible_ignoring_class(
    reference: &Event,
    prediction: &Event,
    config: &CollarConfig,
) -> bool {
    if reference.recording_id != prediction.recording_id {
        return false;
    }
    if (prediction.onset - reference.onset).abs() > config.onset_tolerance() {
        return false;
    }
    if config.evaluate_offset {
        let tolerance = config.offset_tolerance(reference.duration());
        if (prediction.offset - reference.offset).abs() > tolerance {
            return false;
        }
    }
    true
}

/// Whether `prediction` is eligible for `reference` under `config`.
pub fn is_eligible(reference: &Event, prediction: &Event, config: &CollarConfig) -> bool {
    if reference.class_id != prediction.class_id {
        return false;
    }
    is_eligible_ignoring_class(reference, prediction, config)
}

/// Maximum-cardinality one-to-one matching within one recording and class.
///
/// Uses augmenting paths (Kuhn's algorithm), which returns a maximum-cardinality
/// matching; a greedy assignment can lose valid true positives.
///
/// Determinism: the result is a function of the input order only. Iterating
/// references and predictions in their given order, with the lowest-index
/// prediction preferred whenever a choice exists, yields a stable matching for
/// identical inputs. Callers that need permutation invariance of the *pairs*
/// (not just the counts) must order their inputs canonically.
///
/// The secondary objective is not total localization error: among
/// maximum-cardinality matchings this function does not minimize the summed
/// onset/offset error, and it must not be described as doing so.
///
/// Returns `(reference_index, prediction_index)` pairs sorted by reference index.
///
/// When the predictions are sorted by onset, each reference only scans the
/// predictions whose onset lies within the onset collar, found by binary
/// search; they are visited in the same order as a full scan, so the result is
/// the same. Unsorted predictions are scanned in full. Augmenting paths are
/// searched with an explicit stack, so long chains cannot exhaust the call
/// stack. Worst-case time is `O(V * E)`.
pub fn maximum_matching(
    references: &[Event],
    predictions: &[Event],
    config: &CollarConfig,
) -> Vec<(usize, usize)> {
    let sorted = predictions
        .windows(2)
        .all(|pair| pair[0].onset <= pair[1].onset);
    // Candidate predictions of each reference, as a contiguous index range.
    let candidates: Vec<(usize, usize)> = references
        .iter()
        .map(|reference| {
            if sorted {
                // `onset - reference.onset` is non-decreasing over sorted
                // onsets, and eligibility needs it within [-collar, collar].
                let difference = |prediction: &Event| prediction.onset - reference.onset;
                let low =
                    predictions.partition_point(|p| difference(p) < -config.onset_tolerance());
                let high =
                    predictions.partition_point(|p| difference(p) <= config.onset_tolerance());
                (low, high.max(low))
            } else {
                (0, predictions.len())
            }
        })
        .collect();

    let mut owner: Vec<Option<usize>> = vec![None; predictions.len()];
    // `visited[j] == round` marks prediction `j` as visited in this round.
    let mut visited: Vec<usize> = vec![usize::MAX; predictions.len()];
    let mut stack: Vec<Frame> = Vec::new();
    for reference_index in 0..references.len() {
        augment(
            reference_index,
            references,
            predictions,
            config,
            &candidates,
            &mut owner,
            &mut visited,
            &mut stack,
        );
    }

    let mut pairs: Vec<(usize, usize)> = owner
        .iter()
        .enumerate()
        .filter_map(|(prediction_index, owner)| {
            owner.map(|reference_index| (reference_index, prediction_index))
        })
        .collect();
    pairs.sort_unstable();
    pairs
}

/// One level of the augmenting-path search.
struct Frame {
    reference: usize,
    next: usize,
    end: usize,
    /// Prediction whose current owner is being re-matched one level down.
    pending: Option<usize>,
}

/// Look for an augmenting path from `root`, depth first, in the order a
/// recursive search would take: candidates in index order, each prediction
/// visited at most once per root.
#[allow(clippy::too_many_arguments)]
fn augment(
    root: usize,
    references: &[Event],
    predictions: &[Event],
    config: &CollarConfig,
    candidates: &[(usize, usize)],
    owner: &mut [Option<usize>],
    visited: &mut [usize],
    stack: &mut Vec<Frame>,
) -> bool {
    stack.clear();
    let push = |stack: &mut Vec<Frame>, reference: usize| {
        let (next, end) = candidates[reference];
        stack.push(Frame {
            reference,
            next,
            end,
            pending: None,
        });
    };
    push(stack, root);
    // Outcome of the level that was just left, reported to the level above.
    let mut outcome: Option<bool> = None;
    while let Some(top) = stack.len().checked_sub(1) {
        if let Some(found) = outcome.take() {
            let prediction = stack[top]
                .pending
                .take()
                .expect("a level below was searched");
            if found {
                owner[prediction] = Some(stack[top].reference);
                stack.pop();
                outcome = Some(true);
                continue;
            }
        }
        let reference = stack[top].reference;
        let mut descend: Option<usize> = None;
        let mut matched = false;
        while stack[top].next < stack[top].end {
            let prediction = stack[top].next;
            stack[top].next += 1;
            if visited[prediction] == root {
                continue;
            }
            if !is_eligible(&references[reference], &predictions[prediction], config) {
                continue;
            }
            visited[prediction] = root;
            match owner[prediction] {
                None => {
                    owner[prediction] = Some(reference);
                    matched = true;
                }
                Some(other) => {
                    stack[top].pending = Some(prediction);
                    descend = Some(other);
                }
            }
            break;
        }
        if matched {
            stack.pop();
            outcome = Some(true);
        } else if let Some(other) = descend {
            push(stack, other);
        } else {
            stack.pop();
            outcome = Some(false);
        }
    }
    outcome.unwrap_or(false)
}

#[cfg(test)]
mod tests {
    //! The windowed, iterative search against the plain recursive one.

    use super::*;

    fn recursive_matching(
        references: &[Event],
        predictions: &[Event],
        config: &CollarConfig,
    ) -> Vec<(usize, usize)> {
        fn visit(
            reference_index: usize,
            references: &[Event],
            predictions: &[Event],
            config: &CollarConfig,
            owner: &mut [Option<usize>],
            visited: &mut [bool],
        ) -> bool {
            for prediction_index in 0..predictions.len() {
                if visited[prediction_index]
                    || !is_eligible(
                        &references[reference_index],
                        &predictions[prediction_index],
                        config,
                    )
                {
                    continue;
                }
                visited[prediction_index] = true;
                let free = match owner[prediction_index] {
                    None => true,
                    Some(other) => visit(other, references, predictions, config, owner, visited),
                };
                if free {
                    owner[prediction_index] = Some(reference_index);
                    return true;
                }
            }
            false
        }
        let mut owner = vec![None; predictions.len()];
        for reference_index in 0..references.len() {
            let mut visited = vec![false; predictions.len()];
            visit(
                reference_index,
                references,
                predictions,
                config,
                &mut owner,
                &mut visited,
            );
        }
        let mut pairs: Vec<(usize, usize)> = owner
            .iter()
            .enumerate()
            .filter_map(|(p, o)| o.map(|r| (r, p)))
            .collect();
        pairs.sort_unstable();
        pairs
    }

    #[test]
    fn windowed_search_matches_recursive_search() {
        let mut state: u64 = 0x2545_f491_4f6c_dd1d;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        for case in 0..4000 {
            let event = |onset: f64, length: f64| Event {
                recording_id: 0,
                class_id: 0,
                onset,
                offset: onset + length,
            };
            let n_references = (next() * 12.0) as usize;
            let n_predictions = (next() * 12.0) as usize;
            // Onsets on a coarse grid give exact ties at the collar edges.
            let grid = if case % 2 == 0 { 0.1 } else { 0.0 };
            let draw = |next: &mut dyn FnMut() -> f64| {
                let onset = next() * 3.0;
                let onset = if grid > 0.0 {
                    (onset / grid).round() * grid
                } else {
                    onset
                };
                event(onset, 0.05 + next() * 1.0)
            };
            let references: Vec<Event> = (0..n_references).map(|_| draw(&mut next)).collect();
            let mut predictions: Vec<Event> = (0..n_predictions).map(|_| draw(&mut next)).collect();
            if case % 3 != 0 {
                predictions.sort_by(|a, b| {
                    a.onset
                        .total_cmp(&b.onset)
                        .then(a.offset.total_cmp(&b.offset))
                });
            }
            let config = CollarConfig {
                onset_collar: [0.0, 0.1, 0.2, 0.5][case % 4],
                offset_collar: 0.2,
                offset_ratio: 0.2,
                evaluate_offset: case % 5 != 0,
                time_tolerance: if case % 7 == 0 { 1e-9 } else { 0.0 },
            };
            assert_eq!(
                maximum_matching(&references, &predictions, &config),
                recursive_matching(&references, &predictions, &config),
                "case {case}"
            );
        }
    }

    #[test]
    fn long_augmenting_chains_do_not_overflow() {
        // Reference k may take prediction k or k + 1 (onsets k + 0.25 against
        // k - 0.25 and k + 0.75, collar 0.6). References 1..n take their own
        // prediction first; reference 0, listed last, can only be matched by
        // shifting every other reference one step: one chain of depth n.
        let n = 200_000;
        let event = |onset: f64| Event {
            recording_id: 0,
            class_id: 0,
            onset,
            offset: onset + 100.0,
        };
        let mut references: Vec<Event> = (1..n).map(|k| event(k as f64 + 0.25)).collect();
        references.push(event(0.25));
        let predictions: Vec<Event> = (1..=n).map(|j| event(j as f64 - 0.25)).collect();
        let config = CollarConfig {
            onset_collar: 0.6,
            evaluate_offset: false,
            ..CollarConfig::default()
        };
        assert_eq!(
            maximum_matching(&references, &predictions, &config).len(),
            n
        );
    }
}
