"""Evolutionary results, checked against closed forms and published work."""

from itertools import product

import numpy as np
import pytest

from npdl.social.evolution import (
    evolve_repeated,
    expected_payoffs,
    fixation_probability,
    population_chain,
    rare_mutation_distribution,
)
from npdl.social.games import collective_risk, custom_game, linear_dilemma, public_goods
from npdl.social.institutions import BEHAVIOURS, PunishmentGame, evolve_institutions
from npdl.social.repeated import pure_strategies, tables


@pytest.mark.parametrize("rule", ["fermi", "moran"])
def test_neutral_mutants_fix_with_probability_one_over_size(rule):
    flat = np.ones(49)
    assert fixation_probability(flat, flat, 0.5, rule) == pytest.approx(1 / 50)


def test_fixation_accepts_whole_numbers():
    """Three residents, one mutant that always earns one more: 1 / (1 + 2 terms)."""
    expected = 1 / (1 + np.exp(-1) + np.exp(-2))
    assert fixation_probability([1, 1], [0, 0], 1) == pytest.approx(expected)


def test_constant_advantage_matches_the_moran_closed_form():
    """Relative fitness r: (1 - 1/r) / (1 - 1/r**N)."""
    size, r = 20, 1.1
    # Fitness 1 - s + s * payoff with s = 1 is the payoff itself
    pi_mutant, pi_resident = np.full(size - 1, r), np.ones(size - 1)
    expected = (1 - 1 / r) / (1 - r**-size)
    assert fixation_probability(pi_mutant, pi_resident, 1.0, "moran") == pytest.approx(
        expected
    )


def test_expected_payoffs_of_a_two_player_game():
    """Known result: (a (j-1) + b (N-j)) / (N-1) for a player of type A."""
    a, b, c, d = 3.0, 0.0, 5.0, 1.0
    size = 10
    pi_a, pi_b = expected_payoffs([0, b, a], [d, c, 0], size)
    j = np.arange(1, size)
    np.testing.assert_allclose(pi_a, (a * (j - 1) + b * (size - j)) / (size - 1))
    np.testing.assert_allclose(pi_b, (c * j + d * (size - j - 1)) / (size - 1))


def test_rare_mutation_distribution_of_a_two_state_chain():
    share = rare_mutation_distribution(np.array([[0, 0.2], [0.1, 0]]))
    np.testing.assert_allclose(share, [1 / 3, 2 / 3])


def test_population_chain_is_binomial_without_selection():
    chain = population_chain(linear_dilemma(3), size=20, beta=0.0, mutation=1.0)
    ways = np.array([1.0])
    for _ in range(20):
        ways = np.convolve(ways, [0.5, 0.5])
    np.testing.assert_allclose(chain.distribution, ways, atol=1e-12)
    assert chain.cooperation == pytest.approx(0.5)


def test_hauert_et_al_2007_distributions():
    """'Via freedom to coercion', Fig. 2 and 3: N=5, r=3, M=100, s=0.249."""
    game = PunishmentGame(n=5, r=3, outside_income=1, fine=1, fee=0.3)

    voluntary = evolve_institutions(game)
    assert voluntary == pytest.approx(
        {"punisher": 0.72, "cooperator": 0.14, "loner": 0.09, "defector": 0.05},
        abs=0.006,
    )
    compulsory = evolve_institutions(game, ("cooperator", "defector", "punisher"))
    assert compulsory["defector"] == pytest.approx(1.0, abs=0.005)
    unpunished = evolve_institutions(game, ("cooperator", "defector", "loner"))
    assert unpunished == pytest.approx(
        {"loner": 0.48, "cooperator": 0.39, "defector": 0.13}, abs=0.006
    )


@pytest.mark.parametrize("n", [2, 3, 4])
def test_pinheiro_et_al_2014_all_or_none_prevails(n):
    """Z=100, beta=1, w=0.96, F/N=0.85, errors 0.05, strategies on n + 2 bits.

    Bit ``b_k`` is the response to ``k`` cooperators in the last round. The
    paper calls a bit dominant above 0.75 or below 0.25.
    """
    bits = np.array(list(product((0.0, 1.0), repeat=n + 2)))
    responses = np.stack([bits[:, 1 : n + 1], bits[:, 2 : n + 2]], axis=1)
    outcome = evolve_repeated(
        public_goods(n, 0.85 * n),
        responses,
        size=100,
        beta=1.0,
        error=0.05,
        discount=0.96,
        first=bits[:, 0],
    )
    stationary_bits = outcome.share @ bits
    assert stationary_bits[1] > 0.75 and stationary_bits[-1] > 0.75
    assert (stationary_bits[2:-1] < 0.25).all()
    winner = bits[outcome.share.argmax()]
    assert winner[1] == winner[-1] == 1 and not winner[2:-1].any()


def test_hilbe_et_al_2018_changing_games_rescue_cooperation():
    """Four-player stochastic game: r=1.6 after full cooperation, else r=1.2."""
    strategies = tables(pure_strategies(4))
    good, bad = public_goods(4, 1.6), public_goods(4, 1.2)
    follow = np.ones((2, 5), dtype=int)
    follow[:, 4] = 0
    settings = {"size": 100, "beta": 100.0, "error": 0.001}
    changing = evolve_repeated([good, bad], strategies, next_game=follow, **settings)
    assert changing.cooperation > 0.95
    for game in (good, bad):
        fixed = evolve_repeated(game, strategies, **settings)
        assert fixed.cooperation < 0.15


def test_santos_and_pacheco_2011_risk_sustains_cooperation():
    """Z=50, N=6, M=3, c=0.1, beta=5, mu=0.01."""
    levels = [
        population_chain(collective_risk(6, 3, risk), 50, 5.0, 0.01).cooperation
        for risk in (0.0, 0.5, 1.0)
    ]
    assert levels[0] < 0.1 < levels[1] < levels[2]
    gradient = population_chain(collective_risk(6, 3, 1.0), 50, 5.0, 0.01).gradient
    signs = np.sign(gradient[1:-1])
    assert (np.diff(signs) != 0).sum() == 2  # a barrier, then a mixed state


def test_validation():
    with pytest.raises(ValueError, match="unknown rule"):
        fixation_probability(np.ones(3), np.ones(3), 1, "copy")
    with pytest.raises(ValueError, match="positive"):
        fixation_probability(-np.ones(3) * 5, np.ones(3), 0.9, "moran")
    with pytest.raises(ValueError, match="mutation"):
        population_chain(custom_game([1, 2], [0, 3]), 10, 1.0, 0.0)
    with pytest.raises(ValueError, match="unknown behaviours"):
        evolve_institutions(PunishmentGame(), ("cooperator", "saint"))
    assert len(BEHAVIOURS) == 4
