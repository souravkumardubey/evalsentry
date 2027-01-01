"""Keeps the judge calibration study kit working without calling a real model."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from evalsentry.calibration import LabelItem
from evalsentry.config import load_suite
from evalsentry.llm import ChatRequest, ChatResponse

KIT = Path(__file__).parents[2] / "benchmarks" / "judge_calibration"


@pytest.fixture(scope="module")
def make_items() -> ModuleType:
    spec = importlib.util.spec_from_file_location("make_items", KIT / "make_items.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FakeGenerator:
    endpoint = "fake://gen"

    async def complete(self, request: ChatRequest) -> ChatResponse:
        assert request.json_schema is not None
        replies = [f"reply {n} to {request.seed}" for n in range(8)]  # extras are dropped
        return ChatResponse(content=json.dumps({"replies": replies}), model=request.model)

    async def aclose(self) -> None:
        return None


async def test_generates_valid_shuffled_items(make_items: ModuleType) -> None:
    items = await make_items.generate(FakeGenerator(), "m", seed=0)

    parsed = [LabelItem.model_validate(item) for item in items]
    assert len(parsed) == len(make_items.QUESTIONS) * make_items.REPLIES_PER_QUESTION == 150
    assert len({item.id for item in parsed}) == 150
    assert [item.id for item in parsed] != sorted(item.id for item in parsed)
    assert all(item.label is None for item in parsed)


def test_judge_config_loads() -> None:
    suite = load_suite(KIT / "judge.yaml", env={"OPENAI_API_KEY": "sk-test"})

    assert suite.judge is not None
    assert suite.judge.model == "gpt-4o-mini"
