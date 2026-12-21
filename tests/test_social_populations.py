"""Group play and evolution in a population with standing variety."""

import numpy as np
import pytest

from npdl.social.games import linear_dilemma, public_goods
from npdl.social.populations import _group_play, evolve_population
from npdl.social.repeated import (
    MemoryOne,
    all_d,
    play_group,
    proportional_tft,
)
from npdl.social.votes import Voter, expected_cooperation, make_mutual_layout


def group_play(strategies, game):
    """Payoff and cooperation of each member, from the compiled kernel."""
    n = game.n
    earned, helped = np.zeros(n), np.zeros(n)
    room = np.zeros((2**n, 2**n)), np.zeros(2**n)
    _group_play(np.asarray(strategies), game.table, earned, helped, *room)
    return earned, helped


@pytest.mark.parametrize("n", [2, 3, 4])
def test_group_play_matches_the_exact_solution(n):
    rng = np.random.default_rng(n)
    game = linear_dilemma(n)
    strategies = rng.random((n, 2 * n))
    earned, helped = group_play(strategies, game)
    group = [MemoryOne("x", 0.5, s[:n], s[n:]) for s in strategies]
    exact = play_group(game, group, error=1e-13)
    np.testing.assert_allclose(earned, exact.payoffs, atol=1e-9)
    np.testing.assert_allclose(helped, exact.cooperation, atol=1e-9)


def test_group_play_is_stable_for_tiny_errors():
    """One slip ends cooperation between grim players, however rare slips are."""
    slip = 1e-6
    grim = np.array([slip, slip, slip, 1 - slip])
    earned, helped = group_play([grim, grim], linear_dilemma(2))
    # Cooperation ends at rate 2 * slip and returns only by a double slip
    assert helped[0] == pytest.approx(slip, rel=0.6)
    np.testing.assert_allclose(earned[0], earned[1])


def replay(game, size, mutation, beta, error, generations, seed):
    """The documented process written out plainly, solving every group anew."""
    n = game.n
    rng = np.random.default_rng(seed)
    corner, span = 1 / 3, 1 - 2 * error
    low, high = game.defector[0], game.cooperator[-1]
    kind = rng.random((size, 2 * n))
    people = error + span * rng.random((size, 2 * n))
    people[kind < corner] = error
    people[kind > 1 - corner] = 1 - error
    order = list(range(size))
    cooperation = []
    for _ in range(generations):
        for i in range(size - 1, 0, -1):
            j = int(rng.random() * (i + 1))
            order[i], order[j] = order[j], order[i]
        fitness, helped = np.zeros(size), np.zeros(size)
        for g in range(0, size, n):
            who = order[g : g + n]
            fitness[who], helped[who] = group_play(people[who], game)
        fitness = (fitness - low) / (high - low)
        cooperation.append(helped.mean())
        after = people.copy()
        for i in range(size):
            if rng.random() < mutation:
                for a in range(2 * n):
                    u = rng.random()
                    if u < corner:
                        after[i, a] = error
                    elif u < 2 * corner:
                        after[i, a] = 1 - error
                    else:
                        after[i, a] = error + span * rng.random()
                continue
            j = int(rng.random() * size)
            if rng.random() < 1 / (1 + np.exp(-beta * (fitness[j] - fitness[i]))):
                after[i] = people[j]
        people = after
    return np.array(cooperation)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_remembering_groups_changes_nothing(n):
    """Outcomes of repeated groups are looked up, which must not show."""
    game = linear_dilemma(n)
    settings = dict(size=24, mutation=0.05, beta=5.0, error=0.01, generations=80)
    found = evolve_population(game, seed=n, window=1, **settings)
    plain = replay(game, seed=n, **settings)
    np.testing.assert_allclose(found.cooperation, plain, atol=1e-12)


def test_two_players_reach_the_best_payoff_as_published():
    """arXiv 2608.06147: memory-one players reach it in prisoner's dilemmas."""
    result = evolve_population(
        linear_dilemma(2), size=1000, beta=10, generations=6000, window=1000
    )
    assert result.payoff[-1] > 0.95


def test_little_variety_leaves_defection_in_place():
    result = evolve_population(
        linear_dilemma(3),
        size=60,
        mutation=1e-4,
        generations=500,
        window=100,
        start="defect",
        error=0.01,
    )
    assert result.cooperation.max() < 0.3


def test_results_repeat_for_a_seed_and_are_scaled():
    game = public_goods(3, 2.0)
    settings = dict(size=60, generations=200, window=50, error=0.01)
    a, b, c = (evolve_population(game, seed=s, **settings) for s in (1, 1, 2))
    np.testing.assert_array_equal(a.payoff, b.payoff)
    assert (a.payoff != c.payoff).any()
    # In a linear public good the scaled payoff is the cooperation rate
    np.testing.assert_allclose(a.payoff, a.cooperation)
    assert a.strategy.shape == (2, 3)


def test_input_validation():
    game = linear_dilemma(3)
    with pytest.raises(ValueError, match="multiple of 3"):
        evolve_population(game, size=100)
    with pytest.raises(ValueError, match="error"):
        evolve_population(game, size=30, error=0)
    with pytest.raises(ValueError, match="window"):
        evolve_population(game, size=30, generations=10)
    with pytest.raises(ValueError, match="start"):
        evolve_population(game, size=30, start="kind")
    with pytest.raises(ValueError, match="pay more"):
        evolve_population(public_goods(3, 0.9), size=30)


@pytest.mark.parametrize("agents, shared", [(7, 2), (13, 3), (21, 4)])
def test_mutual_blocks_are_separate_group_games(agents, shared):
    layout = make_mutual_layout(agents)
    for i in range(agents):
        assert sorted(layout.peers[i]) == [j for j in range(agents) if j != i]
        blocks = [
            {i, *layout.peers[i][layout.block[i] == b]} for b in range(layout.votes)
        ]
        for block in blocks:
            assert len(block) == shared + 1
            for j in block - {i}:
                theirs = [
                    {j, *layout.peers[j][layout.block[j] == b]}
                    for b in range(layout.votes)
                ]
                assert block in theirs
    voters = [Voter("tft", explore=0.1)] * (agents - 1) + [Voter("defect", explore=0.1)]
    found = expected_cooperation(voters, shared, layout=layout)[:-1].mean()
    game, tft = linear_dilemma(shared + 1), proportional_tft(shared + 1)
    beside = play_group(game, [tft] * shared + [all_d(shared + 1)], error=0.05)
    among = play_group(game, [tft] * (shared + 1), error=0.05)
    others = layout.votes - 1
    expected = (beside.cooperation[0] + others * among.cooperation[0]) / layout.votes
    assert found == pytest.approx(expected)


def test_mutual_blocks_need_a_known_plane():
    with pytest.raises(ValueError, match="mutual blocks"):
        make_mutual_layout(8)
