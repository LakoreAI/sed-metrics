use sedmetrics::{
    Averaging, CountRatio, CountStatistics, Event, EventF1Config, Recording, SegmentConfig,
    bootstrap, event_f1, segment_metrics,
};

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

fn events(rng: &mut Rng, n_recordings: u64) -> Vec<Event> {
    (0..rng.below(20))
        .map(|_| {
            let onset = rng.below(80) as f64 * 0.1;
            Event {
                recording_id: rng.below(n_recordings) as u32,
                class_id: rng.below(3) as u32,
                onset,
                offset: onset + (1 + rng.below(20)) as f64 * 0.1,
            }
        })
        .collect()
}

fn repeat(events: &[Event], counts: &[u32]) -> Vec<Event> {
    let mut next = 0;
    let mut repeated = Vec::new();
    for (recording, times) in counts.iter().enumerate() {
        for _ in 0..*times {
            repeated.extend(
                events
                    .iter()
                    .filter(|event| event.recording_id == recording as u32)
                    .map(|event| Event {
                        recording_id: next,
                        ..*event
                    }),
            );
            next += 1;
        }
    }
    repeated
}

#[test]
fn counts_match_a_dataset_with_repeated_recordings() {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    for case in 0..1500 {
        let n = 1 + rng.below(5);
        let (references, predictions) = (events(&mut rng, n), events(&mut rng, n));
        let recordings: Vec<Recording> = (0..n as u32)
            .map(|recording_id| Recording {
                recording_id,
                duration: 10.0,
            })
            .collect();
        let counts: Vec<u32> = (0..n).map(|_| rng.below(4) as u32).collect();
        let (r2, p2) = (repeat(&references, &counts), repeat(&predictions, &counts));
        for average in [Averaging::Micro, Averaging::Macro] {
            let config = EventF1Config {
                average,
                ..EventF1Config::default()
            };
            let found =
                CountStatistics::from_events(&references, &predictions, &recordings, &config)
                    .unwrap();
            let expected = event_f1(&r2, &p2, &config, None).unwrap();
            let close =
                |ratio, expected: Option<f64>| match (found.evaluate(&counts, ratio), expected) {
                    (Some(a), Some(b)) => assert!((a - b).abs() < 1e-12, "case {case} {ratio:?}"),
                    (a, b) => assert_eq!(a, b, "case {case} {ratio:?}"),
                };
            close(CountRatio::Precision, expected.precision);
            close(CountRatio::Recall, expected.recall);
            close(CountRatio::F1, expected.f1);
            close(CountRatio::ErrorRate, expected.error_rate);

            let config = SegmentConfig {
                average,
                ..SegmentConfig::default()
            };
            let found =
                CountStatistics::from_segments(&references, &predictions, &recordings, &config)
                    .unwrap();
            let expected = segment_metrics(&r2, &p2, &config, None).unwrap();
            let close =
                |ratio, expected: Option<f64>| match (found.evaluate(&counts, ratio), expected) {
                    (Some(a), Some(b)) => assert!((a - b).abs() < 1e-12, "case {case} {ratio:?}"),
                    (a, b) => assert_eq!(a, b, "case {case} {ratio:?}"),
                };
            close(CountRatio::Precision, expected.precision);
            close(CountRatio::Recall, expected.recall);
            close(CountRatio::F1, expected.f1);
            close(CountRatio::ErrorRate, expected.error_rate);
        }
    }
}

#[test]
fn draws_are_uniform_repeatable_and_keep_groups_together() {
    let groups = [0, 1, 1, 2, 0];
    let draw = |seed| bootstrap(&groups, 20_000, seed, &|counts| counts.to_vec()).unwrap();
    let draws = draw(3);
    assert_eq!(draws, draw(3));
    assert_ne!(draws, draw(4));
    let mut totals = [0_u64; 3];
    for counts in &draws {
        assert_eq!((counts[0], counts[1]), (counts[4], counts[2]));
        assert_eq!(counts[0] + counts[1] + counts[3], 3);
        for (total, index) in totals.iter_mut().zip([0, 1, 3]) {
            *total += u64::from(counts[index]);
        }
    }
    // Each group is expected 20 000 times; the standard deviation is about 115.
    assert!(
        totals.iter().all(|total| total.abs_diff(20_000) < 700),
        "{totals:?}"
    );
    assert!(bootstrap(&[0, 2], 1, 0, &|_| ()).is_err());
    assert!(bootstrap(&[], 1, 0, &|_| ()).is_err());
}
