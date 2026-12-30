from collections.abc import Iterable, Mapping
from typing import Any

# Recording id, class ids, boundaries and one column per class; the floats are
# native 64-bit values as bytes.
_Track = tuple[int, list[int], bytes, list[bytes]]
# Estimates per system, then one row per draw.
_Bootstrap = tuple[list[float | None], list[list[float | None]]]

class ClassEventF1:
    class_id: int
    n_reference: int
    n_predicted: int
    n_correct: int
    n_insertions: int
    n_deletions: int
    precision: float | None
    recall: float | None
    f1: float | None
    error_rate: float | None
    mean_onset_error: float | None
    mean_offset_error: float | None
    def to_dict(self) -> dict[str, Any]: ...
    def __repr__(self) -> str: ...

class EventF1Result:
    average: str
    n_reference: int
    n_predicted: int
    n_correct: int
    # Raw counts: n_predicted - n_correct and n_reference - n_correct. Pairs
    # counted in n_substitutions are still included; insertion_rate,
    # deletion_rate and error_rate use the counts without them.
    n_insertions: int
    n_deletions: int
    n_substitutions: int
    precision: float | None
    recall: float | None
    f1: float | None
    substitution_rate: float | None
    deletion_rate: float | None
    insertion_rate: float | None
    error_rate: float | None
    mean_onset_error: float | None
    mean_offset_error: float | None
    n_classes: int
    @property
    def classes(self) -> list[ClassEventF1]: ...
    @property
    def config(self) -> dict[str, Any]: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __repr__(self) -> str: ...

class ClassSegmentMetrics:
    class_id: int
    n_true_positive: int
    n_false_positive: int
    n_false_negative: int
    n_reference: int
    n_predicted: int
    precision: float | None
    recall: float | None
    f1: float | None
    def to_dict(self) -> dict[str, Any]: ...
    def __repr__(self) -> str: ...

class SegmentResult:
    average: str
    n_true_positive: int
    n_false_positive: int
    n_false_negative: int
    n_reference: int
    n_predicted: int
    precision: float | None
    recall: float | None
    f1: float | None
    n_substitutions: int
    n_deletions: int
    n_insertions: int
    error_rate: float | None
    substitution_rate: float | None
    deletion_rate: float | None
    insertion_rate: float | None
    n_segments: int
    n_classes: int
    @property
    def classes(self) -> list[ClassSegmentMetrics]: ...
    @property
    def config(self) -> dict[str, Any]: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __repr__(self) -> str: ...

class ClassPsds:
    class_id: int
    n_reference: int
    reference_duration: float
    psds: float
    efpr: list[float]
    tpr: list[float]
    def to_dict(self) -> dict[str, Any]: ...
    def __repr__(self) -> str: ...

class PsdsResult:
    psds: float
    dataset_duration: float
    efpr: list[float]
    tpr: list[float]
    @property
    def classes(self) -> list[ClassPsds]: ...
    @property
    def config(self) -> dict[str, Any]: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __repr__(self) -> str: ...

class ValidationError(ValueError): ...

def psds(
    tracks: list[_Track],
    references: Iterable[Any],
    recordings: Mapping[int, float],
    *,
    dtc_threshold: float = 0.7,
    gtc_threshold: float = 0.7,
    cttc_threshold: float | None = None,
    alpha_ct: float = 0.0,
    alpha_st: float = 1.0,
    max_efpr: float = 100.0,
    time_decimals: int = 6,
    unit: str = "hour",
) -> PsdsResult: ...

def intersection_f1(
    tracks: list[_Track],
    references: Iterable[Any],
    recordings: Mapping[int, float],
    threshold: float,
    *,
    dtc_threshold: float = 0.7,
    gtc_threshold: float = 0.7,
    time_decimals: int = 6,
) -> dict[str, Any]: ...

def best_intersection_f1(
    tracks: list[_Track],
    references: Iterable[Any],
    recordings: Mapping[int, float],
    *,
    dtc_threshold: float = 0.7,
    gtc_threshold: float = 0.7,
    time_decimals: int = 6,
) -> dict[str, Any]: ...

def segment_f1(
    references: Iterable[Any],
    predictions: Iterable[Any],
    *,
    segment_length: float = 1.0,
    time_tolerance: float = 0.0,
    average: str | None = None,
    recordings: Mapping[int, float] | None = None,
) -> SegmentResult: ...

def event_f1(
    references: Iterable[Any],
    predictions: Iterable[Any],
    *,
    onset_collar: float = 0.2,
    offset_collar: float = 0.2,
    offset_ratio: float = 0.2,
    evaluate_offset: bool = True,
    time_tolerance: float = 0.0,
    average: str | None = None,
    recordings: Mapping[int, float] | None = None,
) -> EventF1Result: ...
def frame_binary(labels: list[bool], scores: list[float], weights: list[float], threshold: float) -> dict: ...
def brier_score(targets: list[float], probabilities: list[float], weights: list[float]) -> dict: ...
def merge_psds(results: list[PsdsResult]) -> PsdsResult: ...
def streaming_create(references: Any, alerts: list[tuple[int, int, int, float, float, float | None]], recordings: dict[int, float], class_ids: list[int], matching_window: float, deadlines: list[float], horizon: float, time_tolerance: float) -> dict: ...
def frame_labels(references: Any, recording_id: int, duration: float, class_id: int, boundaries: list[float]) -> list[bool]: ...
def partial_auroc(labels: list[bool], scores: list[float], max_fpr: float) -> float | None: ...
def bootstrap_psds(
    systems: list[list[_Track]],
    references: Iterable[Any],
    recordings: Mapping[int, float],
    groups: list[int],
    draws: int,
    seed: int,
    dtc_threshold: float,
    gtc_threshold: float,
    cttc_threshold: float | None,
    alpha_ct: float,
    alpha_st: float,
    max_efpr: float,
    time_decimals: int,
    unit: str,
) -> _Bootstrap: ...
def bootstrap_event_f1(
    systems: list[Iterable[Any]],
    references: Iterable[Any],
    recordings: Mapping[int, float],
    groups: list[int],
    draws: int,
    seed: int,
    statistic: str,
    onset_collar: float,
    offset_collar: float,
    offset_ratio: float,
    evaluate_offset: bool,
    time_tolerance: float,
    average: str,
) -> _Bootstrap: ...
def bootstrap_segment_f1(
    systems: list[Iterable[Any]],
    references: Iterable[Any],
    recordings: Mapping[int, float],
    groups: list[int],
    draws: int,
    seed: int,
    statistic: str,
    segment_length: float,
    time_tolerance: float,
    average: str,
) -> _Bootstrap: ...
def event_errors(
    references: Iterable[Any],
    predictions: Iterable[Any],
    onset_collar: float,
    offset_collar: float,
    offset_ratio: float,
    evaluate_offset: bool,
    time_tolerance: float,
    confusion_iou: float,
    recordings: Mapping[int, float] | None,
) -> dict[str, Any]: ...
def validate_events(references: Iterable[Any], recordings: dict[int, float]) -> None: ...
def active_runs(scores: bytes, threshold: float) -> list[tuple[int, int]]: ...
def median_filter(scores: bytes, width: int) -> bytes: ...
