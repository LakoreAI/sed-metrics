"""Partial AUROC, file formats and thresholding against `sed_scores_eval` 0.0.4."""

from __future__ import annotations

from functools import partial

import pytest

segment_based = pytest.importorskip("sed_scores_eval.segment_based", exc_type=ImportError)
np = pytest.importorskip("numpy", exc_type=ImportError)

from sed_scores_eval import intersection_based
from sed_scores_eval.base_modules.detection import scores_to_event_list
from sed_scores_eval.base_modules.io import read_audio_durations, read_ground_truth_events, read_sed_scores, write_sed_scores
from sed_scores_eval.base_modules.scores import create_score_dataframe

import sedmetrics as sm


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    """Files written by the reference implementation, with distinct scores."""
    path = tmp_path_factory.mktemp("case")
    rng = np.random.default_rng(3)
    edges = np.arange(41) * 0.25
    lines, durations = ["filename\tonset\toffset\tevent_label"], ["filename\tduration"]
    for index in range(12):
        name = f"Y{index}_1.000"
        # Spaced events, because the reference rejects connected ones.
        for label in ("cat", "dog"):
            for start in (0.0, 5.0):
                if rng.random() < 0.6:
                    onset = start + rng.integers(0, 8) * 0.25
                    lines.append(f"{name}.wav\t{onset}\t{onset + 0.25 * rng.integers(1, 10)}\t{label}")
        if not any(line.startswith(name) for line in lines):
            lines.append(f"{name}.wav\t\t\t")
        durations.append(f"{name}.wav\t10.0")
        frame = create_score_dataframe(rng.random((40, 2)), edges, ["cat", "dog"])
        write_sed_scores({name: frame}, path / "scores")
    (path / "ref.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (path / "dur.tsv").write_text("\n".join(durations) + "\n", encoding="utf-8")
    return path


def load(case):
    dataset = sm.adapters.load_event_table(case / "ref.tsv", case / "dur.tsv")
    scores = sm.report.read_score_directory(case / "scores", dataset.recording_names.values())
    return dataset, scores


def test_files_give_the_same_psds(case):
    dataset, scores = load(case)
    theirs = read_sed_scores(case / "scores")
    truth, seconds = read_ground_truth_events(case / "ref.tsv"), read_audio_durations(case / "dur.tsv")
    for options in (sm.psds.PSDS1, sm.psds.PSDS2):
        expected, *_ = intersection_based.psds(
            theirs, truth, seconds, dtc_threshold=options["dtc_threshold"], gtc_threshold=options["gtc_threshold"],
            cttc_threshold=options["cttc_threshold"], alpha_ct=options["alpha_ct"], alpha_st=options["alpha_st"],
            unit_of_time="hour", max_efpr=options["max_efpr"],
        )
        assert dataset.psds(scores, **options).psds == pytest.approx(expected, abs=1e-12)
        # The random scores make many false alarms, so compare with a loose limit too.
        expected, *_ = intersection_based.psds(
            theirs, truth, seconds, dtc_threshold=options["dtc_threshold"], gtc_threshold=options["gtc_threshold"],
            cttc_threshold=options["cttc_threshold"], alpha_ct=options["alpha_ct"], alpha_st=0.0,
            unit_of_time="hour", max_efpr=3000.0,
        )
        found = dataset.psds(scores, **{**options, "alpha_st": 0.0, "max_efpr": 3000.0}).psds
        assert expected > 0.05
        assert found == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("max_fpr", [0.05, 0.1, 0.37, 1.0])
def test_partial_auroc(case, max_fpr, monkeypatch):
    """The reference sorts the ROC points by FPR with an unstable sort.

    Points with equal FPR can then lose their TPR order, which lowers the area.
    The stable sort restores it; scikit-learn confirms the value.
    """
    from sklearn.metrics import roc_auc_score

    dataset, scores = load(case)
    monkeypatch.setattr(np, "argsort", partial(np.argsort, kind="stable"))
    found = sm.segment.ap_auroc(
        dataset.references, dataset.encode_scores(scores), recordings=dataset.durations, max_fpr=max_fpr
    )
    expected, _ = segment_based.auroc(
        read_sed_scores(case / "scores"), read_ground_truth_events(case / "ref.tsv"),
        read_audio_durations(case / "dur.tsv"), segment_length=1.0, max_fpr=max_fpr,
    )
    for class_id, name in dataset.class_names.items():
        assert found["classes"][class_id]["partial_auroc"] == pytest.approx(expected[name], abs=1e-12)
    assert found["macro"]["partial_auroc"] == pytest.approx(expected["mean"], abs=1e-12)

    for class_id in dataset.class_names:
        labels, values = [], []
        for recording, (_, columns) in dataset.encode_scores(scores).items():
            for second in range(10):
                labels.append(any(
                    r == recording and c == class_id and on < second + 1 and off > second
                    for r, c, on, off in dataset.references
                ))
                values.append(max(columns[class_id][4 * second : 4 * second + 4]))
        area = roc_auc_score(labels, values, max_fpr=max_fpr)
        if max_fpr < 1.0:  # undo the McClish standardisation
            chance = max_fpr**2 / 2
            area = ((2 * area - 1) * (max_fpr - chance) + chance) / max_fpr
        assert found["classes"][class_id]["partial_auroc"] == pytest.approx(area, abs=1e-12)


def test_thresholding(case):
    _, scores = load(case)
    theirs = read_sed_scores(case / "scores")
    ours = sm.postprocessing.to_events(scores, 0.6)
    for name, frame in theirs.items():
        expected = scores_to_event_list(frame, 0.6, event_classes=["cat", "dog"])
        found = [(on, off, label) for recording, label, on, off in ours if recording == f"{name}.wav"]
        assert sorted(found) == sorted((on, off, label) for on, off, label in expected)


def test_median_filter(case):
    """An odd width in frames is the reference's filter length in seconds.

    The reference pads with minus infinity instead of the edge frame, so only
    frames whose window lies inside the track are compared.
    """
    from sed_scores_eval.base_modules.postprocessing import medfilt

    _, scores = load(case)
    ours = sm.postprocessing.median_filter(scores, 5)
    for name, filtered in medfilt(read_sed_scores(case / "scores"), 5 * 0.25).items():
        edges, columns = ours[f"{name}.wav"]
        centres = (np.asarray(edges[:-1]) + np.asarray(edges[1:])) / 2
        rows = np.searchsorted(filtered["onset"].to_numpy(), centres, side="right") - 1
        for label in ("cat", "dog"):
            expected = filtered[label].to_numpy()[rows]
            assert np.asarray(columns[label])[2:-2] == pytest.approx(expected[2:-2])
