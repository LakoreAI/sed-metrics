"""Evaluation of any dataset from tables, through the command line."""
import json

import pytest

import sedmetrics as sm
from sedmetrics.cli import main


@pytest.fixture
def files(tmp_path):
    (tmp_path / "ref.tsv").write_text(
        "filename\tonset\toffset\tevent_label\n"
        "a.wav\t1.0\t2.0\tdog\n"
        "b.wav\t0.0\t2.0\tcat\n"
        "c.wav\t\t\t\n",
        encoding="utf-8",
    )
    (tmp_path / "dur.tsv").write_text("filename\tduration\nc.wav\t2.0\na.wav\t3.0\nb.wav\t3.0\n", encoding="utf-8")
    (tmp_path / "pred.csv").write_text("filename,onset,offset,event_label\na.wav,1.1,2.0,dog\n", encoding="utf-8")
    scores = tmp_path / "scores"
    scores.mkdir()
    rows = {"a": [(0, 1, 0.1, 0.1), (1, 2, 0.1, 0.9), (2, 3, 0.1, 0.1)],
            "b": [(0, 2, 0.9, 0.1), (2, 3, 0.1, 0.1)],
            "c": [(0, 1, 0.1, 0.1), (1, 2, 0.1, 0.1), (2, 3, 0.1, 0.1)]}
    for name, frames in rows.items():
        lines = ["onset\toffset\tcat\tdog", *("\t".join(map(str, frame)) for frame in frames)]
        (scores / f"{name}.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tmp_path


def table_arguments(path):
    return ["evaluate", "--dataset", "table", "--references", str(path / "ref.tsv"), "--durations", str(path / "dur.tsv")]


def test_loader_keeps_empty_recordings(files):
    dataset = sm.adapters.load_event_table(files / "ref.tsv", files / "dur.tsv")
    assert dict(dataset.recording_names) == {0: "a.wav", 1: "b.wav", 2: "c.wav"}
    assert dict(dataset.durations) == {0: 3.0, 1: 3.0, 2: 2.0}
    assert dict(dataset.class_names) == {0: "cat", 1: "dog"}
    assert dataset.references == ((0, 1, 1.0, 2.0), (1, 0, 0.0, 2.0))


@pytest.mark.parametrize(
    ("row", "message"),
    [("d.wav\t0\t1\tdog", "no duration"), ("a.wav\t2\t1\tdog", "positive interval"),
     ("a.wav\tx\t1\tdog", "ref.tsv:5: non-numeric"), ("a.wav\t1\t1.5\t", "ref.tsv:5"),
     ("a.wav\t1\t3.2\tdog", "past the 3.0 s clip")],
)
def test_loader_rejects_bad_rows(files, row, message):
    with (files / "ref.tsv").open("a", encoding="utf-8") as handle:
        handle.write(row + "\n")
    with pytest.raises(ValueError, match=message):
        sm.adapters.load_event_table(files / "ref.tsv", files / "dur.tsv")


def test_overrun_extends_the_recording(files):
    with (files / "ref.tsv").open("a", encoding="utf-8") as handle:
        handle.write("a.wav\t1\t3.2\tdog\n")
    dataset = sm.adapters.load_event_table(files / "ref.tsv", files / "dur.tsv", max_overrun=0.5)
    assert dataset.durations[0] == 3.2


def test_events_and_psds_from_the_command_line(files, capsys):
    arguments = [*table_arguments(files), "--predictions", str(files / "pred.csv"), "--scores", str(files / "scores"),
                 "--fit-scores", "0.1", "--psds-profile", "psds2"]
    assert main(arguments) == 0
    metrics = json.loads(capsys.readouterr().out)["metrics"]
    assert set(metrics) == {"event_f1", "segment_f1", "psds"}
    assert metrics["event_f1"]["n_correct"] == 1
    assert metrics["psds"]["psds"] == 1.0 and metrics["psds"]["config"]["alpha_ct"] == 0.5
    assert main([*table_arguments(files), "--scores", str(files / "scores"), "--fit-scores", "0"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert set(payload["metrics"]) == {"psds"} and payload["predictions"]["n_events"] is None


@pytest.mark.parametrize(
    ("extra", "message"),
    [([], "--predictions, --scores"), (["--metrics", "event_f1"], "require predictions"),
     (["--predictions", "missing.tsv"], "missing.tsv"),
     (["--root", ".", "--metrics", "psds"], "--root")],
)
def test_usage_errors_exit_with_a_message(files, capsys, extra, message):
    with pytest.raises(SystemExit) as exit_info:
        main([*table_arguments(files), *extra])
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


def test_score_files_are_checked(files):
    score_file = files / "scores" / "a.tsv"
    score_file.write_text("onset\toffset\tcat\n0\t1\t0.5\n1.5\t2\t0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="a.tsv:3: frame does not start"):
        sm.report.read_score_directory(files / "scores")
    score_file.write_text("onset\tcat\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected the columns"):
        sm.report.read_score_directory(files / "scores")


def test_scores_cannot_address_a_class_twice(files):
    dataset = sm.adapters.load_event_table(files / "ref.tsv", files / "dur.tsv")
    with pytest.raises(ValueError, match="duplicate class"):
        dataset.encode_scores({"a.wav": ([0.0, 3.0], {"dog": [0.1], 1: [0.2]})})
    with pytest.raises(ValueError, match="duplicate recording"):
        dataset.encode_scores({"a.wav": ([0.0, 3.0], {}), 0: ([0.0, 3.0], {})})
