//! Paired bootstrap over recordings.
//!
//! Specification: `docs/metrics/bootstrap.md`.
//!
//! A draw picks as many groups as there are, with replacement, and counts how
//! often each recording occurs. Every system is evaluated on the same draws, so
//! differences between systems are paired.

use std::collections::BTreeMap;

use crate::metrics::event::{Averaging, EventF1Config, event_f1};
use crate::metrics::segment::{SegmentConfig, segment_metrics};
use crate::parallel::parallel_map;
use crate::types::{Event, Recording};
use crate::validation::{ValidationError, validate_events, validate_recordings};

/// Evaluate `statistic` on `draws` bootstrap draws.
///
/// `groups[i]` is the resampling unit of recording `i`, numbered from zero
/// without gaps; recordings of one group are always drawn together. The
/// statistic receives how often each recording occurs in the draw. Draws are a
/// function of `seed` and their index only, so the result does not depend on
/// the number of threads.
///
/// # Errors
///
/// When there are no groups, or the group numbers have gaps.
pub fn bootstrap<T: Send>(
    groups: &[usize],
    draws: usize,
    seed: u64,
    statistic: &(dyn Fn(&[u32]) -> T + Sync),
) -> Result<Vec<T>, &'static str> {
    let n_groups = groups.iter().max().map_or(0, |last| last + 1);
    let mut used = vec![false; n_groups];
    for &group in groups {
        used[group] = true;
    }
    if n_groups == 0 || used.contains(&false) {
        return Err("groups must be numbered from zero without gaps and not be empty");
    }
    Ok(parallel_map(draws, &|draw| {
        let mut random = SplitMix64::for_draw(seed, draw as u64);
        let mut chosen = vec![0_u32; n_groups];
        for _ in 0..n_groups {
            chosen[random.below(n_groups as u64) as usize] += 1;
        }
        let counts: Vec<u32> = groups.iter().map(|&group| chosen[group]).collect();
        statistic(&counts)
    }))
}

/// SplitMix64, with an independent start for every draw.
struct SplitMix64(u64);

impl SplitMix64 {
    fn for_draw(seed: u64, draw: u64) -> Self {
        let start = Self(seed).next();
        Self(Self(start ^ draw).next())
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform integer in `0..n`, without modulo bias.
    fn below(&mut self, n: u64) -> u64 {
        let reject_below = n.wrapping_neg() % n;
        loop {
            let product = u128::from(self.next()) * u128::from(n);
            if product as u64 >= reject_below {
                return (product >> 64) as u64;
            }
        }
    }
}

/// Which ratio of the event or segment counts to compute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CountRatio {
    /// Correct over predicted.
    Precision,
    /// Correct over reference.
    Recall,
    /// F1 from the counts.
    F1,
    /// Substitutions, deletions and insertions over reference. Always pooled
    /// over classes.
    ErrorRate,
}

/// Correct, predicted and reference counts of one class.
#[derive(Debug, Clone, Copy, Default)]
struct Counts {
    correct: u64,
    predicted: u64,
    reference: u64,
}

impl Counts {
    fn add(&mut self, other: &Counts, times: u64) {
        self.correct += times * other.correct;
        self.predicted += times * other.predicted;
        self.reference += times * other.reference;
    }

    fn ratio(&self, ratio: CountRatio, errors: u64) -> Option<f64> {
        let (numerator, denominator) = match ratio {
            CountRatio::Precision => (self.correct, self.predicted),
            CountRatio::Recall => (self.correct, self.reference),
            CountRatio::F1 => (2 * self.correct, self.predicted + self.reference),
            CountRatio::ErrorRate => (errors, self.reference),
        };
        (denominator > 0).then_some(numerator as f64 / denominator as f64)
    }
}

/// Event or segment counts kept per recording.
///
/// Matching and segment comparison never cross recordings, so the counts of any
/// selection of recordings are sums of these.
#[derive(Debug, Clone)]
pub struct CountStatistics {
    average: Averaging,
    n_classes: usize,
    /// `(class index, counts)` per recording.
    counts: Vec<Vec<(usize, Counts)>>,
    /// Substitutions, deletions and insertions per recording.
    errors: Vec<u64>,
}

impl CountStatistics {
    /// Counts of [`event_f1`] per recording.
    pub fn from_events(
        references: &[Event],
        predictions: &[Event],
        recordings: &[Recording],
        config: &EventF1Config,
    ) -> Result<Self, ValidationError> {
        config.validate()?;
        Self::per_recording(
            references,
            predictions,
            recordings,
            config.average,
            |references, predictions, _| {
                let result = event_f1(references, predictions, config, None)?;
                let errors = result.n_insertions + result.n_deletions - result.n_substitutions;
                let classes = result
                    .classes
                    .iter()
                    .map(|class| {
                        let counts = Counts {
                            correct: class.n_correct,
                            predicted: class.n_predicted,
                            reference: class.n_reference,
                        };
                        (class.class_id, counts)
                    })
                    .collect();
                Ok((classes, errors))
            },
        )
    }

    /// Counts of [`segment_metrics`] per recording.
    pub fn from_segments(
        references: &[Event],
        predictions: &[Event],
        recordings: &[Recording],
        config: &SegmentConfig,
    ) -> Result<Self, ValidationError> {
        config.validate()?;
        Self::per_recording(
            references,
            predictions,
            recordings,
            config.average,
            |references, predictions, recording| {
                let result = segment_metrics(references, predictions, config, Some(&[recording]))?;
                let errors = result.n_substitutions + result.n_deletions + result.n_insertions;
                let classes = result
                    .classes
                    .iter()
                    .map(|class| {
                        let counts = Counts {
                            correct: class.n_true_positive,
                            predicted: class.n_predicted,
                            reference: class.n_reference,
                        };
                        (class.class_id, counts)
                    })
                    .collect();
                Ok((classes, errors))
            },
        )
    }

    fn per_recording(
        references: &[Event],
        predictions: &[Event],
        recordings: &[Recording],
        average: Averaging,
        evaluate: impl Fn(
            &[Event],
            &[Event],
            Recording,
        ) -> Result<(Vec<(u32, Counts)>, u64), ValidationError>,
    ) -> Result<Self, ValidationError> {
        validate_recordings(recordings)?;
        validate_events(references, Some(recordings))?;
        validate_events(predictions, Some(recordings))?;
        let mut by_recording: BTreeMap<u32, (Vec<Event>, Vec<Event>)> = BTreeMap::new();
        for event in references {
            let events = by_recording.entry(event.recording_id).or_default();
            events.0.push(*event);
        }
        for event in predictions {
            let events = by_recording.entry(event.recording_id).or_default();
            events.1.push(*event);
        }
        let mut class_index: BTreeMap<u32, usize> = references
            .iter()
            .chain(predictions)
            .map(|event| (event.class_id, 0))
            .collect();
        for (index, value) in class_index.values_mut().enumerate() {
            *value = index;
        }

        let mut counts = Vec::with_capacity(recordings.len());
        let mut errors = Vec::with_capacity(recordings.len());
        for recording in recordings {
            let Some((references, predictions)) = by_recording.get(&recording.recording_id) else {
                counts.push(Vec::new());
                errors.push(0);
                continue;
            };
            let (classes, recording_errors) = evaluate(references, predictions, *recording)?;
            counts.push(
                classes
                    .into_iter()
                    .map(|(class_id, counts)| (class_index[&class_id], counts))
                    .collect(),
            );
            errors.push(recording_errors);
        }
        Ok(Self {
            average,
            n_classes: class_index.len(),
            counts,
            errors,
        })
    }

    /// The ratio over a selection that holds recording `i` `counts[i]` times;
    /// `None` when it is undefined there.
    ///
    /// # Panics
    ///
    /// When `counts` does not hold one entry per recording.
    pub fn evaluate(&self, counts: &[u32], ratio: CountRatio) -> Option<f64> {
        assert_eq!(counts.len(), self.counts.len(), "one count per recording");
        let mut classes = vec![Counts::default(); self.n_classes];
        let mut errors = 0;
        for ((times, recording), recording_errors) in
            counts.iter().zip(&self.counts).zip(&self.errors)
        {
            let times = u64::from(*times);
            errors += times * recording_errors;
            for (index, class_counts) in recording {
                classes[*index].add(class_counts, times);
            }
        }
        if self.average == Averaging::Micro || ratio == CountRatio::ErrorRate {
            let mut total = Counts::default();
            for class in &classes {
                total.add(class, 1);
            }
            return total.ratio(ratio, errors);
        }
        let defined: Vec<f64> = classes
            .iter()
            .filter_map(|class| class.ratio(ratio, 0))
            .collect();
        (!defined.is_empty()).then(|| defined.iter().sum::<f64>() / defined.len() as f64)
    }
}
