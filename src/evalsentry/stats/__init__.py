"""Statistics for deciding whether a change between runs is real or noise."""

from evalsentry.stats.agreement import Agreement, agreement, cohen_kappa
from evalsentry.stats.bootstrap import Interval, paired_bootstrap_ci
from evalsentry.stats.significance import (
    OneSided,
    benjamini_hochberg,
    discrete_fdr,
    fisher_exact,
    fisher_one_sided,
)

__all__ = [
    "Agreement",
    "Interval",
    "OneSided",
    "agreement",
    "benjamini_hochberg",
    "cohen_kappa",
    "discrete_fdr",
    "fisher_exact",
    "fisher_one_sided",
    "paired_bootstrap_ci",
]
