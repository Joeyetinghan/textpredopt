"""Reporting behaviour of the multi-seed harness."""

import pytest


def test_ranking_means_tolerate_seeds_of_different_lengths() -> None:
    """A cell whose seeds hold different instance counts must still report.

    The StockNet cells sample whole trading days, so each seed yields a
    different number of instances. ``numpy.mean`` rejects the ragged array that
    produces, which crashed the report before this was handled.
    """

    from textpredopt.harness.multiseed import _mean_of_seed_means

    ragged = [[1.0, 2.0, 3.0], [10.0, 20.0], [5.0]]
    assert _mean_of_seed_means(ragged) == pytest.approx((2.0 + 15.0 + 5.0) / 3)


def test_ranking_means_match_the_grand_mean_when_seeds_are_equal_length() -> None:
    """Equal-length seeds must keep the value every committed report used."""

    from textpredopt.harness.multiseed import _mean_of_seed_means

    rectangular = [[1.0, 2.0], [3.0, 4.0]]
    assert _mean_of_seed_means(rectangular) == pytest.approx(2.5)
