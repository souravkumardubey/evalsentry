import pytest

from evalsentry.stats import agreement, cohen_kappa


def test_kappa_matches_reference_value() -> None:
    # sklearn.metrics.cohen_kappa_score([1,1,1,1,0,0,0,0,1,0], [1,1,1,0,0,0,0,1,1,0]) == 0.6
    human = [True, True, True, True, False, False, False, False, True, False]
    judge = [True, True, True, False, False, False, False, True, True, False]

    assert cohen_kappa(human, judge) == pytest.approx(0.6)


def test_kappa_is_zero_for_a_judge_that_always_passes() -> None:
    human = [True] * 9 + [False]

    # 90% accurate, but no better than chance.
    assert cohen_kappa(human, [True] * 10) == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("human", "judge", "expected"),
    [([True, False], [True, False], 1.0), ([True, True], [True, True], 1.0)],
)
def test_kappa_perfect_agreement(human: list[bool], judge: list[bool], expected: float) -> None:
    assert cohen_kappa(human, judge) == expected


def test_agreement_counts_lenient_and_strict_mistakes_with_interval() -> None:
    human = [True] * 40 + [False] * 40
    judge = [True] * 36 + [False] * 4 + [True] * 6 + [False] * 34

    result = agreement(human, judge)

    assert (result.both_pass, result.judge_only_fail) == (36, 4)
    assert (result.judge_only_pass, result.both_fail) == (6, 34)
    assert result.accuracy == pytest.approx(70 / 80)
    assert result.kappa is not None
    assert result.kappa.estimate == pytest.approx(0.75)
    assert result.kappa.low < 0.75 < result.kappa.high
    assert result == agreement(human, judge)  # seeded


def test_agreement_validates_input() -> None:
    with pytest.raises(ValueError, match="same length"):
        agreement([True], [])
    assert agreement([True], [True]).kappa is None
