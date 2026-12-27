"""Smoke tests keeping the benchmark harness working as the package evolves."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

PATH = Path(__file__).parents[2] / "benchmarks" / "planted_regressions.py"


@pytest.fixture(scope="module")
def bench() -> ModuleType:
    spec = importlib.util.spec_from_file_location("planted_regressions", PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def test_every_method_sees_every_planted_regression(bench: ModuleType) -> None:
    tallies = bench.run_benchmark(trials=20, seed=3)

    assert set(tallies) == {method.name for method in bench.METHODS}
    for tally in tallies.values():
        assert tally.runs == 20
        assert sum(tally.planted.values()) == 20 * bench.REGRESSIONS_PER_RUN
        assert 0 <= tally.recall <= 1


def test_results_are_reproducible_for_a_seed(bench: ModuleType) -> None:
    first = bench.markdown_table(bench.run_benchmark(trials=10, seed=5))

    assert first == bench.markdown_table(bench.run_benchmark(trials=10, seed=5))
    assert first != bench.markdown_table(bench.run_benchmark(trials=10, seed=6))


def test_naive_detection_flags_unchanged_flaky_tests(bench: ModuleType) -> None:
    tallies = bench.run_benchmark(trials=30, seed=0)

    assert tallies["5 samples, flag any drop"].false_alarms_per_run > 1
