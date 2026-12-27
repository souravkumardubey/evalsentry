import pytest

from evalsentry.stats import benjamini_hochberg, discrete_fdr, fisher_exact, fisher_one_sided


@pytest.mark.parametrize(
    ("table", "expected"),
    [
        # Fisher's lady tasting tea; also scipy.stats.fisher_exact.
        ((3, 1, 1, 3), 0.4857142857),
        # scipy.stats.fisher_exact([[8, 2], [1, 5]])
        ((8, 2, 1, 5), 0.0349650350),
        # 5/5 passes in the base run vs 1/5 in head: 12/252 by hand.
        ((5, 0, 1, 4), 12 / 252),
        ((5, 0, 5, 0), 1.0),
        ((0, 0, 0, 0), 1.0),
    ],
)
def test_fisher_exact_matches_reference_values(
    table: tuple[int, int, int, int], expected: float
) -> None:
    assert fisher_exact(*table) == pytest.approx(expected, rel=1e-8)


def test_fisher_exact_is_symmetric_in_rows() -> None:
    assert fisher_exact(5, 0, 1, 4) == pytest.approx(fisher_exact(1, 4, 5, 0))


def test_fisher_exact_rejects_negative_counts() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        fisher_exact(-1, 0, 0, 0)


def test_benjamini_hochberg_matches_r_p_adjust() -> None:
    # R: p.adjust(c(0.01, 0.04, 0.03, 0.005), method = "BH")
    adjusted = benjamini_hochberg([0.01, 0.04, 0.03, 0.005])

    assert adjusted == pytest.approx([0.02, 0.04, 0.04, 0.02])


def test_benjamini_hochberg_caps_at_one_and_handles_empty() -> None:
    assert benjamini_hochberg([0.9, 0.8]) == pytest.approx([0.9, 0.9])
    assert benjamini_hochberg([1.0, 1.0, 1.0]) == [1.0, 1.0, 1.0]
    assert benjamini_hochberg([]) == []


@pytest.mark.parametrize(
    ("table", "greater", "p", "min_attainable"),
    [
        # 5/5 passes in base vs 0/5 in head: 1 of 252 equally likely tables.
        ((5, 0, 0, 5), True, 1 / 252, 1 / 252),
        # scipy.stats.fisher_exact([[8, 2], [1, 5]], alternative="greater"/"less");
        # minimums are scipy.stats.hypergeom(16, 10, 9).pmf(9) and .pmf(3)
        ((8, 2, 1, 5), True, 0.0244755245, 0.000874125874),
        ((8, 2, 1, 5), False, 0.9991258741, 0.0104895105),
        # 5/5 in both runs: nothing could have been detected
        ((5, 0, 5, 0), True, 1.0, 1.0),
        ((0, 0, 0, 0), True, 1.0, 1.0),
    ],
)
def test_fisher_one_sided_matches_reference_values(
    table: tuple[int, int, int, int], greater: bool, p: float, min_attainable: float
) -> None:
    result = fisher_one_sided(*table, greater=greater)

    assert result.p_value == pytest.approx(p, rel=1e-8)
    assert result.min_attainable == pytest.approx(min_attainable, rel=1e-8)


def test_discrete_fdr_sets_aside_tests_that_cannot_reach_significance() -> None:
    # Two informative tests and 48 that could never produce p < 1.
    p_values = [0.004, 0.01, *([1.0] * 48)]
    minimums = [0.004, 0.004, *([1.0] * 48)]

    adjusted = discrete_fdr(p_values, minimums, alpha=0.05)

    assert adjusted[:2] == pytest.approx([0.008, 0.01])
    assert adjusted[2:] == [None] * 48
    # Plain Benjamini-Hochberg over all 50 can flag neither.
    assert min(benjamini_hochberg(p_values)) == pytest.approx(0.2)


def test_discrete_fdr_falls_back_to_plain_bh_when_every_test_is_informative() -> None:
    p_values = [0.01, 0.04, 0.03, 0.005]

    assert discrete_fdr(p_values, [0.0] * 4, alpha=0.05) == pytest.approx(
        benjamini_hochberg(p_values)
    )


def test_discrete_fdr_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        discrete_fdr([0.1], [], alpha=0.05)
