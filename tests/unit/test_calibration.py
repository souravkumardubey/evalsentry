import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evalsentry.calibration import LabelItem, append_item, load_items, pending
from evalsentry.cli import ExitCode, app
from evalsentry.errors import ConfigError

runner = CliRunner(env={"COLUMNS": "120"})


def _write_items(path: Path, count: int) -> None:
    path.write_text(
        "".join(
            json.dumps({"id": f"i{n}", "input": f"q{n}", "output": {"a": n}, "rubric": "r"}) + "\n"
            for n in range(count)
        )
    )


def test_items_round_trip_and_pending_skips_labelled(tmp_path: Path) -> None:
    items_path, labels = tmp_path / "items.jsonl", tmp_path / "labels.jsonl"
    _write_items(items_path, 3)
    items = load_items(items_path)

    append_item(labels, items[1].model_copy(update={"label": False}))

    progress = pending(items, labels)
    assert [i.id for i in progress.todo] == ["i0", "i2"]
    assert progress.done == 1
    assert load_items(labels) == [
        LabelItem(id="i1", input="q1", output={"a": 1}, rubric="r", label=False)
    ]


@pytest.mark.parametrize(
    ("content", "error"),
    [
        ('{"id": "a", "input": 1, "output": 2}\n', r"items.jsonl:1: invalid item: rubric"),
        ('{"id": "a", "input": 1, "output": 2, "rubric": "r"}\n' * 2, "duplicate item id 'a'"),
        ("not json\n", r"items.jsonl:1: invalid item"),
    ],
)
def test_invalid_items_name_file_and_line(tmp_path: Path, content: str, error: str) -> None:
    path = tmp_path / "items.jsonl"
    path.write_text(content)

    with pytest.raises(ConfigError, match=error):
        load_items(path)


def test_label_command_saves_answers_and_resumes(tmp_path: Path) -> None:
    items_path, labels = tmp_path / "items.jsonl", tmp_path / "labels.jsonl"
    _write_items(items_path, 4)

    # pass, skip, fail, then quit before the last item
    first = runner.invoke(app, ["label", str(items_path), "-o", str(labels)], input="p\ns\nf\nq\n")
    second = runner.invoke(app, ["label", str(items_path), "-o", str(labels)], input="p\np\n")

    assert first.exit_code == ExitCode.OK, first.output
    assert "2/4 labelled" in first.stdout
    assert second.exit_code == ExitCode.OK, second.output
    assert "4/4 labelled" in second.stdout
    assert {i.id: i.label for i in load_items(labels)} == {
        "i0": True,
        "i2": False,
        "i1": True,
        "i3": True,
    }


def test_label_command_reports_bad_input(tmp_path: Path) -> None:
    result = runner.invoke(app, ["label", str(tmp_path / "missing.jsonl")])

    assert result.exit_code == ExitCode.USAGE_ERROR
    assert "cannot read file" in result.stderr
