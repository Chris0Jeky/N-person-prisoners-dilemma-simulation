"""Payoff tables and their analytical properties."""

import numpy as np
import pytest

from npdl.core.utils import create_payoff_matrix
from npdl.social.games import (
    GAMES,
    Game,
    collective_risk,
    custom_game,
    linear_dilemma,
    make_game,
    nonlinear_public_goods,
    public_goods,
    snowdrift,
    volunteers_dilemma,
)


@pytest.mark.parametrize("n", [2, 3, 7, 30])
def test_linear_dilemma_is_the_reference_engines_payoff_matrix(n):
    matrix = create_payoff_matrix(n)
    game = linear_dilemma(n)
    np.testing.assert_allclose(game.cooperator, matrix["C"][:n])
    np.testing.assert_allclose(game.defector, matrix["D"][:n])


def test_two_player_linear_dilemma_is_the_prisoners_dilemma():
    np.testing.assert_array_equal(linear_dilemma(2).table, [[1, 5], [0, 3]])


@pytest.mark.parametrize(
    "game, kind",
    [
        (linear_dilemma(5), "prisoners_dilemma"),
        (public_goods(5, 3), "prisoners_dilemma"),
        (public_goods(5, 6), "harmony"),
        (public_goods(5, 0.5), "no_dilemma"),
        (volunteers_dilemma(5), "coexistence"),
        (snowdrift(5), "coexistence"),
        (nonlinear_public_goods(5, 2, 2.0), "coordination"),
        (collective_risk(6, 3, 0.9), "mixed"),
        (collective_risk(6, 3, 0.05), "no_dilemma"),
        (custom_game([1, 2], [0, 3]), "coexistence"),
    ],
)
def test_classification(game, kind):
    assert game.classify() == kind


def test_linear_is_the_limit_of_nonlinear_public_goods():
    near = nonlinear_public_goods(6, 3, 1 + 1e-7)
    np.testing.assert_allclose(near.table, public_goods(6, 3).table, atol=1e-5)


def test_total_payoff_counts_everyone():
    game = public_goods(4, 2)
    # Each contribution of 1 returns 2 to the group
    assert [game.total_payoff(j) for j in range(5)] == pytest.approx([0, 1, 2, 3, 4])


def test_volunteers_dilemma_equilibrium_matches_the_closed_form():
    """Diekmann's mixed equilibrium: 1 - (cost / benefit) ** (1 / (n - 1))."""
    points = volunteers_dilemma(5, benefit=1.0, cost=0.4).equilibria()
    interior = [p for p in points if 0 < p.cooperation < 1]
    assert len(interior) == 1 and interior[0].stable
    assert interior[0].cooperation == pytest.approx(1 - 0.4 ** (1 / 4))


def test_collective_risk_has_an_unstable_and_a_stable_interior_point():
    """Santos & Pacheco 2011: high risk creates a barrier and a mixed state."""
    points = collective_risk(6, 3, risk=0.9, cost=0.1).equilibria()
    assert [p.stable for p in points] == [True, False, True, False]
    assert len(collective_risk(6, 3, risk=0.1, cost=0.1).equilibria()) == 2


def test_catalogue_and_validation():
    assert make_game("public_goods", n=4, r=2).params["r"] == 2
    assert set(GAMES) >= {"linear_dilemma", "collective_risk"}
    with pytest.raises(ValueError, match="unknown game"):
        make_game("chess")
    with pytest.raises(ValueError, match="two players"):
        linear_dilemma(1)
    with pytest.raises(ValueError, match="same length"):
        Game("bad", (1, 2), (1, 2, 3))
    with pytest.raises(ValueError, match="threshold"):
        collective_risk(4, 5, 0.5)


def test_equilibria_next_to_the_ends_are_found():
    low = custom_game([-0.00025, 0.99975], [0, 0]).equilibria()
    assert [p.cooperation for p in low] == pytest.approx([0, 0.00025, 1])
    assert [p.stable for p in low] == [True, False, True]
    high = custom_game([0.99975, -0.00025], [0, 0]).equilibria()
    assert [p.cooperation for p in high] == pytest.approx([0, 0.99975, 1])
    assert [p.stable for p in high] == [False, True, False]


def test_a_neutral_end_adds_no_equilibrium():
    # 0.1 + 0.2 - 0.3 leaves 5.6e-17 where the advantage is really zero
    points = custom_game([0.1 + 0.2, 0.0], [0.3, 1.0]).equilibria()
    assert [p.cooperation for p in points] == [0, 1]
    assert [p.stable for p in points] == [True, False]
