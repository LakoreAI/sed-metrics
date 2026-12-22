//! Binary classification on an explicitly aligned frame grid.

use crate::{
    Event, Recording,
    validation::{validate_events, validate_recordings},
};

/// Map reference events to a single recording/class grid using positive overlap.
pub fn labels_from_events(
    references: &[Event],
    recording: Recording,
    class_id: u32,
    boundaries: &[f64],
) -> Result<Vec<bool>, String> {
    validate_recordings(&[recording]).map_err(|error| error.to_string())?;
    validate_events(references, None).map_err(|error| error.to_string())?;
    if boundaries.len() < 2
        || boundaries[0] != 0.0
        || boundaries[boundaries.len() - 1] != recording.duration
        || boundaries
            .windows(2)
            .any(|p| !p[0].is_finite() || !p[1].is_finite() || p[0] >= p[1])
    {
        return Err("boundaries must strictly increase from zero to recording duration".into());
    }
    if references.iter().any(|event| {
        event.recording_id == recording.recording_id && event.offset > recording.duration
    }) {
        return Err("reference event exceeds recording duration".into());
    }
    // Frame `i` is positive when `onset < boundaries[i + 1]` and
    // `boundaries[i] < offset`. Both bounds are monotone in `i`, so each event
    // covers a contiguous range of frames, found by binary search and marked in
    // a difference array: O(E log F + F) instead of a scan of every pair.
    let frames = boundaries.len() - 1;
    let mut cover = vec![0_i64; frames + 1];
    for event in references
        .iter()
        .filter(|event| event.recording_id == recording.recording_id && event.class_id == class_id)
    {
        let first = boundaries[1..].partition_point(|end| *end <= event.onset);
        let last = boundaries[..frames].partition_point(|start| *start < event.offset);
        if first < last {
            cover[first] += 1;
            cover[last] -= 1;
        }
    }
    let mut active = 0_i64;
    Ok(cover[..frames]
        .iter()
        .map(|change| {
            active += change;
            active > 0
        })
        .collect())
}

/// Sufficient statistics and ranking metrics for one class.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameResult {
    /// Weighted true positives.
    pub tp: f64,
    /// Weighted false positives.
    pub fp: f64,
    /// Weighted false negatives.
    pub fn_: f64,
    /// Weighted true negatives.
    pub tn: f64,
    /// Precision, undefined without positive predictions.
    pub precision: Option<f64>,
    /// Recall, undefined without positive references.
    pub recall: Option<f64>,
    /// F1, undefined when both reference and predictions are empty.
    pub f1: Option<f64>,
    /// Non-interpolated average precision, undefined without positive references.
    pub average_precision: Option<f64>,
    /// AUROC, undefined without positive and negative references.
    pub auroc: Option<f64>,
}

fn ratio(a: f64, b: f64) -> Option<f64> {
    if b > 0.0 { Some(a / b) } else { None }
}

/// Evaluate one class. Weights must be finite and positive; threshold equality is active.
pub fn frame_metrics(
    labels: &[bool],
    scores: &[f64],
    weights: &[f64],
    threshold: f64,
) -> Result<FrameResult, &'static str> {
    if labels.len() != scores.len() || labels.len() != weights.len() {
        return Err("labels, scores and weights must have equal lengths");
    }
    if !threshold.is_finite() || scores.iter().any(|s| !s.is_finite()) {
        return Err("threshold and scores must be finite");
    }
    if weights.iter().any(|w| !w.is_finite() || *w <= 0.0) {
        return Err("weights must be finite and positive");
    }
    let (mut tp, mut fp, mut fn_, mut tn) = (0.0, 0.0, 0.0, 0.0);
    let mut ranked: Vec<(f64, bool, f64)> = Vec::with_capacity(labels.len());
    for ((&label, &score), &weight) in labels.iter().zip(scores).zip(weights) {
        match (label, score >= threshold) {
            (true, true) => tp += weight,
            (false, true) => fp += weight,
            (true, false) => fn_ += weight,
            (false, false) => tn += weight,
        }
        ranked.push((score, label, weight));
    }
    let positives = tp + fn_;
    let negatives = fp + tn;
    if !positives.is_finite() || !negatives.is_finite() || !(positives + negatives).is_finite() {
        return Err("total weight must be finite");
    }
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (mut hit, mut false_hit, mut ap, mut auc, mut index) = (0.0, 0.0, 0.0, 0.0, 0);
    while index < ranked.len() {
        let value = ranked[index].0;
        let (mut pos, mut neg) = (0.0, 0.0);
        while index < ranked.len() && ranked[index].0 == value {
            if ranked[index].1 {
                pos += ranked[index].2;
            } else {
                neg += ranked[index].2;
            }
            index += 1;
        }
        hit += pos;
        false_hit += neg;
        if positives > 0.0 {
            ap += pos / positives * hit / (hit + false_hit);
        }
        if positives > 0.0 && negatives > 0.0 {
            auc += (neg / negatives) * ((hit - pos / 2.0) / positives);
        }
    }
    Ok(FrameResult {
        tp,
        fp,
        fn_,
        tn,
        precision: ratio(tp, tp + fp),
        recall: ratio(tp, positives),
        f1: ratio(2.0 * tp, 2.0 * tp + fp + fn_),
        average_precision: (positives > 0.0).then_some(ap),
        auroc: (positives > 0.0 && negatives > 0.0).then_some(auc),
    })
}

/// Area under the ROC curve up to a false-positive rate of `max_fpr`, divided
/// by `max_fpr`.
///
/// The curve is linear between operating points, as in [`FrameResult::auroc`],
/// also where `max_fpr` cuts it. The value is not standardised: a random ranking
/// scores `max_fpr / 2`. `None` without positive and negative labels.
pub fn partial_auroc(
    labels: &[bool],
    scores: &[f64],
    max_fpr: f64,
) -> Result<Option<f64>, &'static str> {
    if labels.len() != scores.len() {
        return Err("labels and scores must have equal lengths");
    }
    if scores.iter().any(|score| !score.is_finite()) {
        return Err("scores must be finite");
    }
    if !(max_fpr > 0.0 && max_fpr <= 1.0) {
        return Err("max_fpr must be in (0, 1]");
    }
    let positives = labels.iter().filter(|label| **label).count() as f64;
    let negatives = labels.len() as f64 - positives;
    if positives == 0.0 || negatives == 0.0 {
        return Ok(None);
    }
    let mut ranked: Vec<(f64, bool)> = scores.iter().copied().zip(labels.iter().copied()).collect();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (mut tpr, mut fpr, mut area) = (0.0, 0.0, 0.0);
    let (mut hits, mut false_hits) = (0.0, 0.0);
    for tied in ranked.chunk_by(|a, b| a.0 == b.0) {
        let positive = tied.iter().filter(|(_, label)| *label).count() as f64;
        hits += positive;
        false_hits += tied.len() as f64 - positive;
        let (next_tpr, next_fpr) = (hits / positives, false_hits / negatives);
        if next_fpr >= max_fpr {
            // `next_fpr` can equal `fpr` only at 0, which is below `max_fpr`.
            let at_limit = tpr + (next_tpr - tpr) * (max_fpr - fpr) / (next_fpr - fpr);
            area += (max_fpr - fpr) * (tpr + at_limit) / 2.0;
            break;
        }
        area += (next_fpr - fpr) * (tpr + next_tpr) / 2.0;
        (tpr, fpr) = (next_tpr, next_fpr);
    }
    Ok(Some(area / max_fpr))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_match_a_scan_of_every_frame_and_event() {
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        for case in 0..3000 {
            let frames = 1 + (next() * 30.0) as usize;
            let mut boundaries = vec![0.0];
            for _ in 0..frames {
                let step = if case % 2 == 0 {
                    0.04
                } else {
                    0.01 + next() * 0.2
                };
                boundaries.push(boundaries.last().unwrap() + step);
            }
            let duration = *boundaries.last().unwrap();
            let recording = Recording {
                recording_id: 0,
                duration,
            };
            let events: Vec<Event> = (0..(next() * 6.0) as usize)
                .filter_map(|_| {
                    let (onset, offset) = if next() < 0.4 {
                        let a = (next() * frames as f64) as usize;
                        let b = a + 1 + (next() * (frames - a) as f64) as usize;
                        (boundaries[a], boundaries[b.min(frames)])
                    } else {
                        let onset = next() * duration;
                        (onset, (onset + next() * duration * 0.4).min(duration))
                    };
                    (offset > onset).then_some(Event {
                        recording_id: (next() < 0.1) as u32,
                        class_id: (next() < 0.2) as u32,
                        onset,
                        offset,
                    })
                })
                .collect();
            let expected: Vec<bool> = boundaries
                .windows(2)
                .map(|frame| {
                    events.iter().any(|event| {
                        event.recording_id == 0
                            && event.class_id == 0
                            && event.onset < frame[1]
                            && frame[0] < event.offset
                    })
                })
                .collect();
            let found = labels_from_events(&events, recording, 0, &boundaries);
            // Events of recording 1 may lie past this duration; skip those cases.
            if let Ok(found) = found {
                assert_eq!(found, expected, "case {case}");
            }
        }
    }
}
