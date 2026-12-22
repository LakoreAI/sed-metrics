//! Computational core for SEDMetrics.
//!
//! This crate is independent of Python and of file formats. It provides the
//! domain types, validation and metric implementations; bindings live in
//! `sedmetrics-python`.
//!
//! All public times are seconds. Event intervals are half-open `[onset, offset)`.

pub mod matching;
pub mod metrics;
mod parallel;
pub mod postprocessing;
pub mod types;
pub mod validation;

pub use matching::{CollarConfig, is_eligible, maximum_matching};
pub use metrics::bootstrap::{CountRatio, CountStatistics, bootstrap};
pub use metrics::diagnostics::{EventErrors, PredictionOutcome, ReferenceOutcome, event_errors};
pub use metrics::event::{Averaging, ClassEventF1, EventF1Config, EventF1Result, event_f1};
pub use metrics::frame::{FrameResult, frame_metrics, labels_from_events, partial_auroc};
pub use metrics::probability::{BrierResult, brier};
pub use metrics::psds::{
    ClassIntersectionF1, ClassPsds, IntersectionF1Config, IntersectionF1Result, PsdsConfig,
    PsdsResult, PsdsStatistics, ScoreTrack, TimeUnit, best_intersection_f1, intersection_f1,
    merge_postprocessings, psds,
};
pub use metrics::segment::{ClassSegmentMetrics, SegmentConfig, SegmentResult, segment_metrics};
pub use metrics::streaming::{
    ClassStreaming, CreateAlert, StreamingConfig, StreamingResult, evaluate_streaming,
};
pub use postprocessing::{active_runs, median_filter};
pub use types::{Event, PredictedEvent, Recording};
pub use validation::ValidationError;
