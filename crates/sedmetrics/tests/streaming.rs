use sedmetrics::{CreateAlert, Event, Recording, StreamingConfig, evaluate_streaming};

#[test]
fn deadline_and_censoring_fixture() {
    let refs = [
        Event {
            recording_id: 0,
            class_id: 0,
            onset: 0.0,
            offset: 0.5,
        },
        Event {
            recording_id: 0,
            class_id: 0,
            onset: 2.0,
            offset: 2.5,
        },
        Event {
            recording_id: 0,
            class_id: 0,
            onset: 4.0,
            offset: 4.5,
        },
    ];
    let alerts = [
        CreateAlert {
            recording_id: 0,
            alert_id: 1,
            class_id: 0,
            emitted_at: 0.1,
            audio_available_until: 0.1,
            latest_audio_used: Some(0.1),
        },
        CreateAlert {
            recording_id: 0,
            alert_id: 2,
            class_id: 0,
            emitted_at: 2.4,
            audio_available_until: 2.4,
            latest_audio_used: Some(2.4),
        },
    ];
    let result = evaluate_streaming(
        &refs,
        &alerts,
        &[Recording {
            recording_id: 0,
            duration: 10.0,
        }],
        &StreamingConfig {
            class_ids: vec![0],
            matching_window: 1.0,
            deadlines: vec![0.25, 0.5],
            horizon: 1.0,
            time_tolerance: 0.0,
        },
    )
    .unwrap();
    assert_eq!(result.n_matched, 2);
    assert!((result.audr.unwrap() - 0.5).abs() < 1e-12);
    assert_eq!(
        result.deadline_recall,
        vec![Some(1.0 / 3.0), Some(2.0 / 3.0)]
    );
}

#[test]
fn classes_split_the_totals_and_tolerance_covers_the_window_edge() {
    let event = |class_id, onset: f64| Event {
        recording_id: 0,
        class_id,
        onset,
        offset: onset + 0.5,
    };
    let alert = |alert_id, class_id, emitted_at| CreateAlert {
        recording_id: 0,
        alert_id,
        class_id,
        emitted_at,
        audio_available_until: emitted_at,
        latest_audio_used: None,
    };
    // Class 7: 1.3 - 1.0 is 0.30000000000000004. Class 3: a match and a
    // false alert.
    let references = [event(7, 1.0), event(3, 2.0)];
    let alerts = [alert(0, 7, 1.3), alert(1, 3, 2.1), alert(2, 3, 5.0)];
    let recordings = [Recording {
        recording_id: 0,
        duration: 9.9,
    }];
    let run = |time_tolerance| {
        let config = StreamingConfig {
            class_ids: vec![7, 3],
            matching_window: 0.3,
            deadlines: vec![0.1, 0.3],
            horizon: 1.0,
            time_tolerance,
        };
        evaluate_streaming(&references, &alerts, &recordings, &config).unwrap()
    };
    let exact = run(0.0);
    assert_eq!((exact.n_matched, exact.n_false_alerts), (1, 2));
    let tolerant = run(1e-9);
    assert_eq!((tolerant.n_matched, tolerant.n_false_alerts), (2, 1));
    assert_eq!(tolerant.deadline_recall, vec![Some(0.5), Some(1.0)]);
    let classes: Vec<_> = tolerant
        .classes
        .iter()
        .map(|c| (c.class_id, c.n_reference, c.n_matched, c.n_false_alerts))
        .collect();
    assert_eq!(classes, vec![(7, 1, 1, 0), (3, 1, 1, 1)]);
    let rates: f64 = tolerant
        .classes
        .iter()
        .map(|c| c.false_alerts_per_hour.unwrap())
        .sum();
    assert!((rates - tolerant.false_alerts_per_hour.unwrap()).abs() < 1e-9);
}
