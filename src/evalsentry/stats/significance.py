"""Hypothesis tests for comparing pass/fail outcomes between runs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import comb

# Probabilities within this relative tolerance of the observed table's are treated
# as equal, so floating-point noise cannot exclude tables that are equally extreme.
_RELATIVE_TOLERANCE = 1e-7


def fisher_exact(a: int, b: int, c: int, d: int) -> float:
    """Two-sided p-value of Fisher's exact test for the 2x2 table [[a, b], [c, d]].

    Rows are runs (base, head) and columns are outcomes (passed, not passed).
    The p-value is the probability, with the margins fixed, of a table at
    least as unlikely as the observed one. Exact for any sample size, unlike
    chi-squared approximations that break down with a handful of samples.
    """
    if min(a, b, c, d) < 0:
        raise ValueError("table counts must be non-negative")

    row1, col1, total = a + b, a + c, a + b + c + d
    if total == 0:
        return 1.0
    denominator = comb(total, col1)

    def probability(x: int) -> float:
        return comb(row1, x) * comb(total - row1, col1 - x) / denominator

    observed = probability(a)
    low, high = max(0, col1 - (total - row1)), min(row1, col1)
    p = sum(
        p_x
        for x in range(low, high + 1)
        if (p_x := probability(x)) <= observed * (1 + _RELATIVE_TOLERANCE)
    )
    return min(1.0, p)


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Adjust p-values to control the false discovery rate across many tests.

    Comparing 50 tests at a 5% threshold would flag about 2-3 by chance
    alone. Rejecting where the adjusted p-value is below alpha keeps the
    expected share of false alarms among flagged tests at most alpha.
    Returns adjusted values in the input order.
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_min = 1.0
    for rank in range(m, 0, -1):
        index = order[rank - 1]
        running_min = min(running_min, p_values[index] * m / rank)
        adjusted[index] = running_min
    return adjusted


@dataclass(frozen=True, slots=True)
class OneSided:
    """One-sided Fisher p-value and the smallest p-value the table's margins allow."""

    p_value: float
    min_attainable: float


def fisher_one_sided(a: int, b: int, c: int, d: int, *, greater: bool) -> OneSided:
    """One-sided Fisher exact test for the 2x2 table [[a, b], [c, d]].

    With rows (base, head) and columns (passed, not passed), ``greater=True``
    tests whether base passed more often than head, i.e. a regression:
    p = P(X >= a) for the base pass count X with margins fixed. ``greater=False``
    tests the opposite direction (an improvement).

    ``min_attainable`` is the p-value of the most extreme table the margins
    allow. With few samples it is often large: a test that passed 5/5 in both
    runs can't produce any p-value below 1, whatever happened.
    """
    if min(a, b, c, d) < 0:
        raise ValueError("table counts must be non-negative")
    row1, col1, total = a + b, a + c, a + b + c + d
    if total == 0:
        return OneSided(1.0, 1.0)
    denominator = comb(total, col1)
    low, high = max(0, col1 - (total - row1)), min(row1, col1)

    def probability(x: int) -> float:
        return comb(row1, x) * comb(total - row1, col1 - x) / denominator

    if greater:
        p = sum(probability(x) for x in range(a, high + 1))
        extreme = probability(high)
    else:
        p = sum(probability(x) for x in range(low, a + 1))
        extreme = probability(low)
    return OneSided(min(1.0, p), min(1.0, extreme))


def discrete_fdr(
    p_values: Sequence[float], min_attainable: Sequence[float], alpha: float
) -> list[float | None]:
    """False discovery rate control for discrete tests (Tarone 1990, Gilbert 2005).

    Plain Benjamini-Hochberg counts every test, including ones that cannot
    possibly reach significance (e.g. 5/5 passes in both runs), which with few
    samples makes it so strict that nothing is ever flagged. Tarone's step
    first finds the smallest K such that at most K tests could reach a p-value
    of alpha / K, keeps only those tests, and Gilbert's procedure then applies
    Benjamini-Hochberg to them. The false discovery rate stays below alpha.

    Returns the adjusted p-value of each kept test, or None for tests that
    were set aside because they could not reach significance.
    """
    if len(p_values) != len(min_attainable):
        raise ValueError("p_values and min_attainable must have the same length")
    m = len(p_values)
    keep: list[int] = []
    for k in range(1, m + 1):
        keep = [i for i in range(m) if min_attainable[i] <= alpha / k]
        if len(keep) <= k:
            break

    adjusted: list[float | None] = [None] * m
    for index, value in zip(keep, benjamini_hochberg([p_values[i] for i in keep]), strict=True):
        adjusted[index] = value
    return adjusted
