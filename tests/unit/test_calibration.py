import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evalsentry.calibration import LabelItem, append_item, load_items, pending
from evalsentry.cli import ExitCode, app
from evalsentry.errors import ConfigError
from evalsentry.llm import ChatRequest, ChatResponse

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


class LenientJudge:
    """Passes everything except outputs containing 'rude'; errors on 'crash'."""

    endpoint = "fake://judge"
    calls = 0

    async def complete(self, request: ChatRequest) -> ChatResponse:
        LenientJudge.calls += 1
        text = request.messages[1].content  # the message holding the graded output
        if "crash" in text:
            return ChatResponse(content="not json", model=request.model)
        passed = "rude" not in text
        verdict = {
            "reasoning": "looks fine" if passed else "rude",
            "score": 4 if passed else 1,
            "pass": passed,
        }
        return ChatResponse(content=json.dumps(verdict), model=request.model)

    async def aclose(self) -> None:
        return None


@pytest.fixture
def study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("evalsentry.cli.create_judge_client", lambda _: LenientJudge())
    LenientJudge.calls = 0
    (tmp_path / "suite.yaml").write_text(
        "suite: s\ntarget: {type: python, function: m:f}\njudge: {model: fake-judge}\n"
        "tests: [{id: t, input: x, assert: [{type: contains, value: x}]}]\n"
    )
    rows = (
        [("good", "polite answer", True)] * 6
        + [("sloppy", "polite but wrong", False)] * 3  # judge too lenient here
        + [("rude", "rude answer", False)] * 3
        + [("broken", "crash", True)]
    )
    with (tmp_path / "labels.jsonl").open("w") as file:
        for n, (kind, output, label) in enumerate(rows):
            item = {
                "id": f"{kind}-{n}",
                "input": "q",
                "output": output,
                "rubric": "r",
                "label": label,
            }
            file.write(json.dumps(item) + "\n")
    return tmp_path


def test_calibrate_reports_agreement_mistakes_and_errors(study: Path) -> None:
    result = runner.invoke(
        app, ["calibrate", "labels.jsonl", "--suite", "suite.yaml", "--json-out", "c.json"]
    )

    assert result.exit_code == ExitCode.OK, result.output
    assert "Judge fake-judge vs 12 human labels" in result.stdout
    assert "Agreement 75.0%" in result.stdout
    assert "3 (too lenient)" in result.stdout
    assert "Disagreements (3 of 3)" in result.stdout
    assert "1 item(s) could not be graded" in result.stdout
    report = json.loads((study / "c.json").read_text())
    assert report["agreement"]["too_lenient"] == 3
    assert report["agreement"]["too_strict"] == 0
    assert report["agreement"]["kappa"]["estimate"] == pytest.approx(0.5)


def test_calibrate_min_kappa_gates_and_cache_avoids_repeat_calls(study: Path) -> None:
    first = runner.invoke(
        app, ["calibrate", "labels.jsonl", "--suite", "suite.yaml", "--min-kappa", "0.6"]
    )
    calls_after_first = LenientJudge.calls
    second = runner.invoke(
        app, ["calibrate", "labels.jsonl", "--suite", "suite.yaml", "--min-kappa", "0.4"]
    )

    assert first.exit_code == ExitCode.TESTS_FAILED
    assert second.exit_code == ExitCode.OK
    # Every judge response, including the malformed ones, is served from the cache.
    assert LenientJudge.calls == calls_after_first


@pytest.mark.parametrize(
    ("suite", "error"),
    [
        (
            "suite: s\ntarget: {type: python, function: m:f}\ntests: [{id: t, input: x, assert: "
            "[{type: contains, value: x}]}]\n",
            "suite has no `judge`",
        ),
    ],
)
def test_calibrate_requires_a_judge(study: Path, suite: str, error: str) -> None:
    (study / "suite.yaml").write_text(suite)

    result = runner.invoke(app, ["calibrate", "labels.jsonl", "--suite", "suite.yaml"])

    assert result.exit_code == ExitCode.USAGE_ERROR
    assert error in result.stderr


def test_calibrate_rejects_unlabelled_items(study: Path) -> None:
    (study / "labels.jsonl").write_text(
        json.dumps({"id": "a", "input": "q", "output": "o", "rubric": "r"}) + "\n"
    )

    result = runner.invoke(app, ["calibrate", "labels.jsonl", "--suite", "suite.yaml"])

    assert result.exit_code == ExitCode.USAGE_ERROR
    assert "items without a label: a" in result.stderr
