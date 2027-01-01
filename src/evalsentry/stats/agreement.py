"""Agreement between an LLM judge and human labels."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from evalsentry.stats.bootstrap import DEFAULT_RESAMPLES, DEFAULT_SEED, Interval


@dataclass(frozen=True, slots=True)
class Agreement:
    """How a judge's pass/fail verdicts compare with human labels on the same items."""

    items: int
    both_pass: int
    both_fail: int
    # Judge passed what a human failed: the judge is too lenient.
    judge_only_pass: int
    # Judge failed what a human passed: the judge is too strict.
    judge_only_fail: int
    kappa: Interval | None

    @property
    def accuracy(self) -> float:
        return (self.both_pass + self.both_fail) / self.items if self.items else 0.0


def cohen_kappa(human: Sequence[bool], judge: Sequence[bool]) -> float:
    """Agreement corrected for chance: 1 is perfect, 0 is no better than chance.

    Raw accuracy flatters a judge when most items share one label (a judge
    that always says "pass" is 90% accurate if 90% of items pass); kappa
    subtracts the agreement two raters with those pass rates would reach
    by chance.
    """
    if len(human) != len(judge):
        raise ValueError("human and judge labels must have the same length")
    n = len(human)
    if n == 0:
        raise ValueError("need at least one item")
    return _kappa(np.asarray(human, dtype=bool), np.asarray(judge, dtype=bool))


def _kappa(h: np.ndarray, j: np.ndarray) -> float:
    observed = float(np.mean(h == j))
    h_pass, j_pass = float(h.mean()), float(j.mean())
    expected = h_pass * j_pass + (1 - h_pass) * (1 - j_pass)
    if expected == 1.0:  # both raters gave every item the same single label
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1 - expected)


def agreement(
    human: Sequence[bool],
    judge: Sequence[bool],
    *,
    confidence: float = 0.95,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> Agreement:
    """Confusion counts plus Cohen's kappa with a percentile bootstrap interval."""
    if len(human) != len(judge):
        raise ValueError("human and judge labels must have the same length")
    h = np.asarray(human, dtype=bool)
    j = np.asarray(judge, dtype=bool)
    counts = {
        "both_pass": int(np.sum(h & j)),
        "both_fail": int(np.sum(~h & ~j)),
        "judge_only_pass": int(np.sum(~h & j)),
        "judge_only_fail": int(np.sum(h & ~j)),
    }
    if len(h) < 2:
        return Agreement(items=len(h), kappa=None, **counts)

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(h), size=(resamples, len(h)))
    samples = [_kappa(h[i], j[i]) for i in indices]
    tail = (1 - confidence) / 2
    low, high = np.quantile(samples, [tail, 1 - tail])
    kappa = Interval(_kappa(h, j), float(low), float(high), confidence)
    return Agreement(items=len(h), kappa=kappa, **counts)
