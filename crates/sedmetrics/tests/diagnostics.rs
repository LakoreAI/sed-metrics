use sedmetrics::{
    CollarConfig, Event, PredictionOutcome as P, ReferenceOutcome as R, event_errors,
};

fn event(class_id: u32, onset: f64, offset: f64) -> Event {
    Event {
        recording_id: 0,
        class_id,
        onset,
        offset,
    }
}

type Case<'a> = (&'a [Event], &'a [Event], Vec<R>, Vec<P>);

fn outcomes(references: &[Event], predictions: &[Event]) -> (Vec<R>, Vec<P>) {
    let result = event_errors(references, predictions, &CollarConfig::default(), 0.5, None)
        .expect("valid fixture");
    (result.references, result.predictions)
}

#[test]
fn one_example_of_every_outcome() {
    let long = event(0, 0.0, 10.0);
    let cases: [Case; 9] = [
        (
            &[long],
            &[event(0, 0.1, 10.1)],
            vec![R::Correct],
            vec![P::Correct],
        ),
        (
            &[long],
            &[event(0, 1.0, 10.0)],
            vec![R::Boundary],
            vec![P::Boundary],
        ),
        (
            &[long],
            &[event(0, 1.0, 3.0), event(0, 5.0, 7.0)],
            vec![R::Fragmented],
            vec![P::Fragment; 2],
        ),
        (
            &[event(0, 0.0, 4.0), event(0, 5.0, 9.0)],
            &[event(0, 0.0, 9.0)],
            vec![R::Merged; 2],
            vec![P::Merge],
        ),
        (
            &[event(0, 0.0, 4.0), event(0, 5.0, 9.0)],
            &[event(0, 0.5, 6.0), event(0, 7.0, 8.0)],
            vec![R::Tangled; 2],
            vec![P::Tangled; 2],
        ),
        (
            &[long],
            &[long, event(0, 4.0, 5.0)],
            vec![R::Correct],
            vec![P::Correct, P::Duplicate],
        ),
        (
            &[long, event(0, 4.0, 5.0)],
            &[long],
            vec![R::Correct, R::Covered],
            vec![P::Correct],
        ),
        (
            &[long],
            &[event(1, 0.0, 9.0)],
            vec![R::Confused],
            vec![P::Confused],
        ),
        // Touching is not overlapping, and a short wrong-class overlap is not a
        // confusion.
        (
            &[long],
            &[event(0, 10.0, 11.0), event(1, 0.0, 2.0)],
            vec![R::Missed],
            vec![P::FalseAlarm; 2],
        ),
    ];
    for (references, predictions, expected_references, expected_predictions) in cases {
        let found = outcomes(references, predictions);
        assert_eq!(found, (expected_references, expected_predictions));
    }
}

#[test]
fn the_best_overlap_is_confused_first() {
    let result = event_errors(
        &[event(0, 0.0, 10.0), event(1, 0.0, 6.0)],
        &[event(2, 0.0, 9.0), event(3, 0.0, 10.0)],
        &CollarConfig::default(),
        0.5,
        None,
    )
    .unwrap();
    assert_eq!(result.confused_pairs, vec![(0, 1), (1, 0)]);
    assert!(event_errors(&[], &[], &CollarConfig::default(), 0.0, None).is_err());
}
