//! What went wrong with each reference and each prediction.
//!
//! Specification: `docs/metrics/diagnostics.md`.

use std::collections::BTreeMap;

use crate::matching::{CollarConfig, maximum_matching};
use crate::types::{Event, Recording};
use crate::validation::{ValidationError, validate_events, validate_recordings};

/// Outcome of one reference event. Every reference has exactly one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceOutcome {
    /// Matched under the collars, as in event F1.
    Correct,
    /// Overlaps one prediction of its class, whose boundaries miss the collars.
    Boundary,
    /// Overlaps several predictions of its class.
    Fragmented,
    /// Shares its only prediction with other references of its class.
    Merged,
    /// Part of a many-to-many overlap within its class.
    Tangled,
    /// Overlapped only by a prediction already matched to another reference.
    Covered,
    /// Detected at the right time with the wrong class.
    Confused,
    /// None of the above.
    Missed,
}

/// Outcome of one predicted event. Every prediction has exactly one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PredictionOutcome {
    /// Matched under the collars, as in event F1.
    Correct,
    /// Overlaps one reference of its class, with boundaries outside the collars.
    Boundary,
    /// One of several predictions of the same reference.
    Fragment,
    /// Covers several references of its class.
    Merge,
    /// Part of a many-to-many overlap within its class.
    Tangled,
    /// Overlaps only a reference that already has its match.
    Duplicate,
    /// Right time, wrong class.
    Confused,
    /// None of the above.
    FalseAlarm,
}

/// Outcomes in input order, and the pairs behind them.
#[derive(Debug, Clone, PartialEq)]
pub struct EventErrors {
    /// One outcome per reference.
    pub references: Vec<ReferenceOutcome>,
    /// One outcome per prediction.
    pub predictions: Vec<PredictionOutcome>,
    /// `(reference, prediction)` index pairs matched under the collars.
    pub correct_pairs: Vec<(usize, usize)>,
    /// `(reference, prediction)` index pairs with a boundary error.
    pub boundary_pairs: Vec<(usize, usize)>,
    /// `(reference, prediction)` index pairs with different classes.
    pub confused_pairs: Vec<(usize, usize)>,
}

fn overlap(left: &Event, right: &Event) -> f64 {
    (left.offset.min(right.offset) - left.onset.max(right.onset)).max(0.0)
}

fn intersection_over_union(left: &Event, right: &Event) -> f64 {
    let shared = overlap(left, right);
    shared / (left.duration() + right.duration() - shared)
}

/// `(i, j)` positions of all pairs of `left` and `right` that share time.
fn overlapping_pairs(left: &[Event], right: &[Event]) -> Vec<(usize, usize)> {
    let mut order: Vec<usize> = (0..right.len()).collect();
    order.sort_by(|a, b| right[*a].onset.total_cmp(&right[*b].onset));
    let longest = right.iter().map(Event::duration).fold(0.0, f64::max);
    let mut pairs = Vec::new();
    for (i, event) in left.iter().enumerate() {
        // Twice the longest event leaves room for rounding in the subtraction.
        let first = order.partition_point(|j| right[*j].onset < event.onset - 2.0 * longest);
        for &j in &order[first..] {
            if right[j].onset >= event.offset {
                break;
            }
            if overlap(event, &right[j]) > 0.0 {
                pairs.push((i, j));
            }
        }
    }
    pairs
}

/// Give every reference and every prediction one outcome.
///
/// The steps run in this order, each on the events the earlier ones left:
/// collar matching as in event F1; groups of overlapping events of one class;
/// events that only overlap an already matched event of their class; pairs of
/// different classes with an intersection over union of at least
/// `confusion_iou`, highest first; the rest is missed or a false alarm.
pub fn event_errors(
    references: &[Event],
    predictions: &[Event],
    collar: &CollarConfig,
    confusion_iou: f64,
    recordings: Option<&[Recording]>,
) -> Result<EventErrors, ValidationError> {
    collar.validate()?;
    if !(confusion_iou > 0.0 && confusion_iou <= 1.0) {
        return Err(ValidationError::InvalidParameter {
            field: "confusion_iou",
            value: confusion_iou,
        });
    }
    if let Some(recordings) = recordings {
        validate_recordings(recordings)?;
    }
    validate_events(references, recordings)?;
    validate_events(predictions, recordings)?;

    let mut result = EventErrors {
        references: vec![ReferenceOutcome::Missed; references.len()],
        predictions: vec![PredictionOutcome::FalseAlarm; predictions.len()],
        correct_pairs: Vec::new(),
        boundary_pairs: Vec::new(),
        confused_pairs: Vec::new(),
    };

    type Members = (Vec<usize>, Vec<usize>);
    let mut groups: BTreeMap<(u32, u32), Members> = BTreeMap::new();
    for (index, event) in references.iter().enumerate() {
        let group = groups.entry((event.recording_id, event.class_id));
        group.or_default().0.push(index);
    }
    for (index, event) in predictions.iter().enumerate() {
        let group = groups.entry((event.recording_id, event.class_id));
        group.or_default().1.push(index);
    }
    for (own_references, own_predictions) in groups.values_mut() {
        classify_group(
            references,
            predictions,
            own_references,
            own_predictions,
            collar,
            &mut result,
        );
    }

    // Wrong class: what is still unexplained, per recording.
    let mut rest: BTreeMap<u32, Members> = BTreeMap::new();
    for (index, event) in references.iter().enumerate() {
        if result.references[index] == ReferenceOutcome::Missed {
            rest.entry(event.recording_id).or_default().0.push(index);
        }
    }
    for (index, event) in predictions.iter().enumerate() {
        if result.predictions[index] == PredictionOutcome::FalseAlarm {
            rest.entry(event.recording_id).or_default().1.push(index);
        }
    }
    for (left, right) in rest.values() {
        let mut candidates: Vec<(f64, usize, usize)> =
            overlapping_pairs(&select(references, left), &select(predictions, right))
                .into_iter()
                .map(|(i, j)| {
                    let (reference, prediction) = (left[i], right[j]);
                    let iou =
                        intersection_over_union(&references[reference], &predictions[prediction]);
                    (iou, reference, prediction)
                })
                .filter(|(iou, _, _)| *iou >= confusion_iou)
                .collect();
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
        for (_, reference, prediction) in candidates {
            if result.references[reference] == ReferenceOutcome::Missed
                && result.predictions[prediction] == PredictionOutcome::FalseAlarm
            {
                result.references[reference] = ReferenceOutcome::Confused;
                result.predictions[prediction] = PredictionOutcome::Confused;
                result.confused_pairs.push((reference, prediction));
            }
        }
    }
    result.correct_pairs.sort_unstable();
    result.boundary_pairs.sort_unstable();
    result.confused_pairs.sort_unstable();
    Ok(result)
}

fn select(events: &[Event], indices: &[usize]) -> Vec<Event> {
    indices.iter().map(|index| events[*index]).collect()
}

/// Outcomes that only involve one recording and class.
fn classify_group(
    references: &[Event],
    predictions: &[Event],
    own_references: &mut [usize],
    own_predictions: &mut [usize],
    collar: &CollarConfig,
    result: &mut EventErrors,
) {
    // The order of `event_f1`, so both report the same matches.
    let by_time = |a: &Event, b: &Event| {
        a.onset
            .total_cmp(&b.onset)
            .then(a.offset.total_cmp(&b.offset))
    };
    own_references.sort_by(|a, b| by_time(&references[*a], &references[*b]));
    own_predictions.sort_by(|a, b| by_time(&predictions[*a], &predictions[*b]));
    let left = select(references, own_references);
    let right = select(predictions, own_predictions);

    let mut left_matched = vec![false; left.len()];
    let mut right_matched = vec![false; right.len()];
    for (i, j) in maximum_matching(&left, &right, collar) {
        left_matched[i] = true;
        right_matched[j] = true;
        result.references[own_references[i]] = ReferenceOutcome::Correct;
        result.predictions[own_predictions[j]] = PredictionOutcome::Correct;
        result
            .correct_pairs
            .push((own_references[i], own_predictions[j]));
    }

    let pairs = overlapping_pairs(&left, &right);
    let mut neighbours: (Vec<Vec<usize>>, Vec<Vec<usize>>) =
        (vec![Vec::new(); left.len()], vec![Vec::new(); right.len()]);
    for &(i, j) in &pairs {
        match (left_matched[i], right_matched[j]) {
            (false, false) => {
                neighbours.0[i].push(j);
                neighbours.1[j].push(i);
            }
            // Overwritten below when the event also overlaps an unmatched one.
            (false, true) => result.references[own_references[i]] = ReferenceOutcome::Covered,
            (true, false) => result.predictions[own_predictions[j]] = PredictionOutcome::Duplicate,
            (true, true) => {}
        }
    }

    // Connected groups of unmatched events.
    let mut seen = vec![false; left.len()];
    for start in 0..left.len() {
        if seen[start] || neighbours.0[start].is_empty() {
            continue;
        }
        seen[start] = true;
        let mut members = (vec![start], Vec::new());
        let mut seen_right = std::collections::BTreeSet::new();
        let mut next = 0;
        while next < members.0.len() {
            for &j in &neighbours.0[members.0[next]] {
                if seen_right.insert(j) {
                    members.1.push(j);
                    for &i in &neighbours.1[j] {
                        if !seen[i] {
                            seen[i] = true;
                            members.0.push(i);
                        }
                    }
                }
            }
            next += 1;
        }
        let (reference, prediction) = match (members.0.len(), members.1.len()) {
            (1, 1) => {
                result
                    .boundary_pairs
                    .push((own_references[start], own_predictions[members.1[0]]));
                (ReferenceOutcome::Boundary, PredictionOutcome::Boundary)
            }
            (1, _) => (ReferenceOutcome::Fragmented, PredictionOutcome::Fragment),
            (_, 1) => (ReferenceOutcome::Merged, PredictionOutcome::Merge),
            _ => (ReferenceOutcome::Tangled, PredictionOutcome::Tangled),
        };
        for i in members.0 {
            result.references[own_references[i]] = reference;
        }
        for j in members.1 {
            result.predictions[own_predictions[j]] = prediction;
        }
    }
}
