"""Planted-regression benchmark: how well do regression detectors separate signal from noise?

Simulates an LLM app whose tests pass with known probabilities, plants regressions of
known size in a few tests, and measures how often each detection method catches them
(recall) and how often it flags tests that did not change (false alarms).

Runs offline in seconds and is fully reproducible:

    uv run --group bench python benchmarks/planted_regressions.py

Writes benchmarks/results/planted_regressions.md and .svg.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from evalsentry.compare import Change, compare_runs
from evalsentry.models import RunResult, SampleResult, TestResult, TestStatus, aggregate_status

TESTS_PER_RUN = 50
REGRESSIONS_PER_RUN = 5
FLAKY_SHARE = 0.3
DROPS = {"small": 0.3, "medium": 0.5, "large": 0.8}  # absolute pass-rate drop
RESULTS_DIR = Path(__file__).parent / "results"
_T0 = datetime(2026, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class Scenario:
    """True pass probabilities for one base/head pair, and which tests really regressed."""

    base_p: np.ndarray
    head_p: np.ndarray
    drop_size: dict[int, str]  # test index -> planted drop label


def make_scenario(rng: np.random.Generator) -> Scenario:
    flaky = rng.random(TESTS_PER_RUN) < FLAKY_SHARE
    base_p = np.where(
        flaky,
        rng.uniform(0.6, 0.9, TESTS_PER_RUN),
        rng.uniform(0.95, 1.0, TESTS_PER_RUN),
    )
    head_p = base_p.copy()
    drop_size = {}
    for index in rng.choice(TESTS_PER_RUN, REGRESSIONS_PER_RUN, replace=False):
        label = str(rng.choice(list(DROPS)))
        head_p[index] = max(0.0, base_p[index] - DROPS[label])
        drop_size[int(index)] = label
    return Scenario(base_p, head_p, drop_size)


def sample_passes(rng: np.random.Generator, p: np.ndarray, samples: int) -> np.ndarray:
    """Number of passing samples per test."""
    passes: np.ndarray = rng.binomial(samples, p)
    return passes


# A detector gets per-test pass counts for base and head and returns flagged test indices.
Detector = Callable[[np.ndarray, np.ndarray, int], set[int]]


def any_drop(base: np.ndarray, head: np.ndarray, samples: int) -> set[int]:
    """Flag every test whose pass count went down (with one sample: any pass -> fail flip)."""
    return {int(i) for i in np.flatnonzero(head < base)}


def evalsentry_detector(base: np.ndarray, head: np.ndarray, samples: int) -> set[int]:
    """Flag tests evalsentry reports as regressed (Fisher exact + Benjamini-Hochberg)."""
    comparison = compare_runs(_run("base", base, samples), _run("head", head, samples))
    return {
        int(t.test_id)
        for t in comparison.tests
        if t.change is Change.REGRESSED and not t.unverified
    }


def _run(run_id: str, passes: np.ndarray, samples: int) -> RunResult:
    results = []
    for index, passed in enumerate(passes):
        outcomes = tuple(
            SampleResult(status=TestStatus.PASSED if i < passed else TestStatus.FAILED)
            for i in range(samples)
        )
        results.append(
            TestResult(
                suite="sim",
                test_id=str(index),
                status=aggregate_status(outcomes, 1.0),
                samples=outcomes,
            )
        )
    return RunResult(run_id=run_id, started_at=_T0, finished_at=_T0, results=tuple(results))


@dataclass(frozen=True)
class Method:
    name: str
    samples: int
    detect: Detector


METHODS = (
    Method("Single run, flag any pass→fail", 1, any_drop),
    Method("5 samples, flag any drop", 5, any_drop),
    Method("evalsentry, 5 samples", 5, evalsentry_detector),
    Method("evalsentry, 10 samples", 10, evalsentry_detector),
)


@dataclass
class Tally:
    caught: dict[str, int] = field(default_factory=lambda: dict.fromkeys(DROPS, 0))
    planted: dict[str, int] = field(default_factory=lambda: dict.fromkeys(DROPS, 0))
    false_alarms: int = 0
    runs_with_false_alarm: int = 0
    flags: int = 0
    runs: int = 0

    def add(self, scenario: Scenario, flagged: set[int]) -> None:
        self.runs += 1
        self.flags += len(flagged)
        for index, label in scenario.drop_size.items():
            self.planted[label] += 1
            self.caught[label] += index in flagged
        false = flagged - scenario.drop_size.keys()
        self.false_alarms += len(false)
        self.runs_with_false_alarm += bool(false)

    @property
    def recall(self) -> float:
        return sum(self.caught.values()) / sum(self.planted.values())

    def recall_for(self, label: str) -> float:
        return self.caught[label] / self.planted[label] if self.planted[label] else 0.0

    @property
    def false_alarms_per_run(self) -> float:
        return self.false_alarms / self.runs

    @property
    def precision(self) -> float:
        return (self.flags - self.false_alarms) / self.flags if self.flags else 1.0


def run_benchmark(trials: int, seed: int = 0) -> dict[str, Tally]:
    """Every method sees the same scenarios; each draws its own samples from them."""
    rng = np.random.default_rng(seed)
    tallies = {method.name: Tally() for method in METHODS}
    for _ in range(trials):
        scenario = make_scenario(rng)
        for method in METHODS:
            base = sample_passes(rng, scenario.base_p, method.samples)
            head = sample_passes(rng, scenario.head_p, method.samples)
            tallies[method.name].add(scenario, method.detect(base, head, method.samples))
    return tallies


def markdown_table(tallies: dict[str, Tally]) -> str:
    drops = " | ".join(f"Recall, {label} (-{DROPS[label] * 100:.0f} pts)" for label in DROPS)
    lines = [
        f"| Method | Recall | {drops} | False alarms / run | Runs with a false alarm | Precision |",
        "|---|---:|" + "---:|" * len(DROPS) + "---:|---:|---:|",
    ]
    for name, tally in tallies.items():
        per_drop = " | ".join(f"{tally.recall_for(label):.0%}" for label in DROPS)
        lines.append(
            f"| {name} | {tally.recall:.0%} | {per_drop} | {tally.false_alarms_per_run:.2f} "
            f"| {tally.runs_with_false_alarm / tally.runs:.0%} | {tally.precision:.0%} |"
        )
    return "\n".join(lines)


def write_chart(tallies: dict[str, Tally], path: Path) -> None:
    import matplotlib

    matplotlib.use("svg")
    matplotlib.rcParams["svg.hashsalt"] = "evalsentry"  # stable element ids between runs
    import matplotlib.pyplot as plt

    names = list(tallies)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    y = np.arange(len(names))
    left.barh(y, [tallies[n].recall * 100 for n in names], color="#1a7f37")
    left.set_title("Real regressions caught (higher is better)")
    left.set_xlim(0, 100)
    left.set_xlabel("%")
    right.barh(y, [tallies[n].false_alarms_per_run for n in names], color="#d1242f")
    right.set_title("False alarms per run of 50 tests (lower is better)")
    right.set_xlabel("flags on unchanged tests")
    left.set_yticks(y, names)
    left.invert_yaxis()
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-write", action="store_true", help="Print only.")
    args = parser.parse_args()

    tallies = run_benchmark(args.trials, args.seed)
    table = markdown_table(tallies)
    print(table)
    if args.no_write:
        return

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "planted_regressions.md").write_text(
        f"<!-- generated by benchmarks/planted_regressions.py --trials {args.trials} "
        f"--seed {args.seed} -->\n{table}\n",
        encoding="utf-8",
    )
    write_chart(tallies, RESULTS_DIR / "planted_regressions.svg")


if __name__ == "__main__":
    main()
