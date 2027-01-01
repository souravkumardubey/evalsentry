"""Judge calibration: compare LLM-judge verdicts with human labels on the same outputs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from evalsentry.config.schema import TEST_ID_PATTERN
from evalsentry.errors import ConfigError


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
