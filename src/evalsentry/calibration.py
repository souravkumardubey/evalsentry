"""Judge calibration: compare LLM-judge verdicts with human labels on the same outputs."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from evalsentry.assertions import EvalContext, Observation
from evalsentry.assertions.judge import LlmJudge, Verdict
from evalsentry.config.schema import TEST_ID_PATTERN
from evalsentry.errors import ConfigError, ModelError
from evalsentry.llm import ModelHandle
from evalsentry.llm.metering import CostMeter, UsageSummary
from evalsentry.stats import Agreement, agreement


class LabelItem(BaseModel):
    """One output to grade: what the app was asked, what it said, and the rubric.

    ``label`` is the human verdict (true = satisfies the rubric); it is None
    until someone labels the item with ``evalsentry label``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=TEST_ID_PATTERN)
    input: JsonValue
    output: JsonValue
    rubric: str = Field(min_length=1)
    label: bool | None = None


def load_items(path: Path) -> list[LabelItem]:
    """Read a JSONL file of items; errors name the file and line."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ConfigError(f"{path}: cannot read file ({exc.strerror})") from exc

    items: list[LabelItem] = []
    seen: set[str] = set()
    for number, text in enumerate(lines, start=1):
        if not text.strip():
            continue
        try:
            item = LabelItem.model_validate_json(text)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or '<line>'}: {e['msg']}"
                for e in exc.errors()
            )
            raise ConfigError(f"{path}:{number}: invalid item: {problems}") from exc
        if item.id in seen:
            raise ConfigError(f"{path}:{number}: duplicate item id {item.id!r}")
        seen.add(item.id)
        items.append(item)
    return items


def append_item(path: Path, item: LabelItem) -> None:
    """Append one item as a JSONL line, flushed immediately so labels survive a crash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(item.model_dump(), ensure_ascii=False) + "\n")


@dataclass(frozen=True, slots=True)
class LabelProgress:
    todo: list[LabelItem]
    done: int


def pending(items: list[LabelItem], labelled_path: Path) -> LabelProgress:
    """Items not yet in the labels file, so labelling can stop and resume."""
    done = {item.id for item in load_items(labelled_path)} if labelled_path.exists() else set()
    return LabelProgress([item for item in items if item.id not in done], len(done))


@dataclass(frozen=True, slots=True)
class JudgedItem:
    item: LabelItem
    verdict: Verdict | None
    error: str | None = None

    @property
    def judge_pass(self) -> bool | None:
        return None if self.verdict is None else self.verdict.passed


@dataclass(frozen=True, slots=True)
class Calibration:
    items: tuple[JudgedItem, ...]
    agreement: Agreement | None
    usage: UsageSummary

    @property
    def errors(self) -> list[JudgedItem]:
        return [j for j in self.items if j.verdict is None]

    @property
    def disagreements(self) -> list[JudgedItem]:
        return [j for j in self.items if j.verdict is not None and j.judge_pass != j.item.label]


async def calibrate(
    items: Sequence[LabelItem],
    judge: ModelHandle,
    *,
    concurrency: int = 4,
    meter: CostMeter | None = None,
) -> Calibration:
    """Have the judge grade every labelled item and measure agreement with the labels.

    Each item is graded exactly as an ``llm_judge`` assertion with the item's
    rubric would grade it, so the result describes the judge as used in suites.
    Items the judge fails to grade are reported as errors and left out of the
    agreement statistics.
    """
    unlabelled = [item.id for item in items if item.label is None]
    if unlabelled:
        raise ConfigError(f"items without a label: {', '.join(unlabelled[:5])}")
    semaphore = asyncio.Semaphore(concurrency)
    context = EvalContext(judge=judge)

    async def grade(item: LabelItem) -> JudgedItem:
        observation = Observation(input=item.input, output=item.output, latency_ms=0.0)
        async with semaphore:
            try:
                verdict = await LlmJudge(rubric=item.rubric).judge(observation, context)
            except ModelError as exc:
                return JudgedItem(item, None, str(exc))
        return JudgedItem(item, verdict)

    judged = tuple(await asyncio.gather(*(grade(item) for item in items)))
    graded = [j for j in judged if j.verdict is not None]
    result = (
        agreement([bool(j.item.label) for j in graded], [bool(j.judge_pass) for j in graded])
        if graded
        else None
    )
    return Calibration(judged, result, meter.summary if meter else UsageSummary())
