use sedmetrics::{frame_metrics, partial_auroc};

#[test]
fn hand_calculation_and_ties() {
    let result = frame_metrics(&[true, false, true], &[0.9, 0.8, 0.1], &[1.0; 3], 0.5).unwrap();
    assert_eq!(
        (result.tp, result.fp, result.fn_, result.tn),
        (1.0, 1.0, 1.0, 0.0)
    );
    assert!((result.average_precision.unwrap() - 5.0 / 6.0).abs() < 1e-12);
    assert_eq!(result.auroc, Some(0.5));
    let tied = frame_metrics(&[true, false], &[0.5, 0.5], &[1.0, 2.0], 0.5).unwrap();
    assert_eq!(tied.average_precision, Some(1.0 / 3.0));
    assert_eq!(tied.auroc, Some(0.5));
}

#[test]
fn rejects_invalid_data_and_reports_undefined() {
    assert!(frame_metrics(&[true], &[], &[1.0], 0.0).is_err());
    assert!(frame_metrics(&[true], &[f64::NAN], &[1.0], 0.0).is_err());
    assert!(frame_metrics(&[true], &[1.0], &[0.0], 0.0).is_err());
    let empty = frame_metrics(&[], &[], &[], 0.0).unwrap();
    assert_eq!(empty.f1, None);
    assert_eq!(empty.average_precision, None);
    assert_eq!(empty.auroc, None);
}

#[test]
fn partial_auroc_cuts_the_curve_at_the_limit() {
    // ROC: (0, 0.5), (0.5, 0.5), (0.5, 1), (1, 1).
    let labels = [true, false, true, false];
    let scores = [0.9, 0.8, 0.7, 0.1];
    let at = |max_fpr| partial_auroc(&labels, &scores, max_fpr).unwrap().unwrap();
    assert!((at(0.25) - 0.5).abs() < 1e-12);
    assert!((at(0.5) - 0.5).abs() < 1e-12);
    assert!((at(0.75) - 2.0 / 3.0).abs() < 1e-12);
    let full = frame_metrics(&labels, &scores, &[1.0; 4], 0.5).unwrap();
    assert!((at(1.0) - full.auroc.unwrap()).abs() < 1e-12);
    // One tie group: the chance diagonal, area `max_fpr / 2`.
    let tied = partial_auroc(&labels, &[0.5; 4], 0.1).unwrap().unwrap();
    assert!((tied - 0.05).abs() < 1e-12);
    assert_eq!(partial_auroc(&[true], &[0.5], 0.1), Ok(None));
    for invalid in [0.0, 1.5, f64::NAN] {
        assert!(partial_auroc(&labels, &scores, invalid).is_err());
    }
}
