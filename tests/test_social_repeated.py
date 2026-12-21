"""Exact repeated play, checked against sampling, theory and the old engine."""

import random

import numpy as np
import pytest

from npdl.core.agents import Agent
from npdl.core.environment import Environment
from npdl.core.utils import create_payoff_matrix
from npdl.social.games import linear_dilemma, public_goods
from npdl.social.repeated import (
    MemoryOne,
    all_c,
    all_d,
    all_or_none,
    grim,
    play_group,
    play_pairs,
    proportional_tft,
    pure_strategies,
    tables,
    threshold_tft,
    zero_determinant,
)


def _random_strategy(rng, n):
    return MemoryOne("random", rng.random(), rng.random(n), rng.random(n))


@pytest.mark.parametrize("options", [{"error": 0.02}, {"discount": 0.9}])
@pytest.mark.parametrize("n", [2, 3, 5])
def test_pair_solver_agrees_with_the_full_state_space(n, options):
    rng = np.random.default_rng(n)
    game = linear_dilemma(n)
    a, b = _random_strategy(rng, n), _random_strategy(rng, n)
    pair = play_pairs(
        game, tables([a]), tables([b]), first_a=a.first, first_b=b.first, **options
    )
    for m in range(n + 1):
        full = play_group(game, [a] * m + [b] * (n - m), **options)
        if m:
            assert pair.payoff_a[0, m] == pytest.approx(full.payoffs[0])
            assert pair.cooperation_a[0, m] == pytest.approx(full.cooperation[0])
        if m < n:
            assert pair.payoff_b[0, m] == pytest.approx(full.payoffs[-1])
            assert pair.cooperation_b[0, m] == pytest.approx(full.cooperation[-1])
    assert np.isnan(pair.payoff_a[0, 0]) and np.isnan(pair.payoff_b[0, n])


def test_unconditional_players_get_the_stage_payoffs():
    game = linear_dilemma(3)
    result = play_group(game, [all_c(3), all_c(3), all_d(3)], discount=0.5)
    np.testing.assert_allclose(result.payoffs, [1.5, 1.5, 5.0])
    np.testing.assert_allclose(result.cooperation, [1, 1, 0])


def test_all_or_none_recovers_from_errors_and_grim_does_not():
    error = 1e-3
    game = public_goods(4, 3)
    aon = play_group(game, [all_or_none(4)] * 4, error=error).cooperation[0]
    assert aon == pytest.approx(1, abs=0.02)
    assert play_group(game, [grim(4)] * 4, error=error).cooperation[0] < 0.01


@pytest.mark.parametrize("seed", range(4))
def test_zero_determinant_strategies_enforce_their_payoff_relation(seed):
    """Hilbe et al. 2015: mean co-player payoff = s * own + (1 - s) * l."""
    rng = np.random.default_rng(seed)
    game = public_goods(4, 1.6)
    slope, baseline = 0.8, 0.6  # generous: baseline is full cooperation
    zd = zero_determinant(game, slope, baseline)
    others = [_random_strategy(rng, 4) for _ in range(3)]
    payoffs = play_group(game, [zd, *others], error=1e-9).payoffs
    assert payoffs[1:].mean() == pytest.approx(
        slope * payoffs[0] + (1 - slope) * baseline, abs=1e-6
    )


def test_the_fair_zero_determinant_strategy_is_proportional_tft():
    game = public_goods(5, 2)
    zd = zero_determinant(game, slope=1.0, baseline=0.5, phi=1.0)
    np.testing.assert_allclose(zd.table, proportional_tft(5).table, atol=1e-12)


def test_impossible_zero_determinant_relations_are_refused():
    with pytest.raises(ValueError, match="cannot be enforced"):
        zero_determinant(public_goods(4, 1.6), slope=0.2, baseline=5.0)


def _reference_cooperation(strategies, rounds, runs):
    """Per-run cooperation in the agent-based engine, shape (runs, rounds)."""
    n = len(strategies)
    out = np.zeros((runs, rounds))
    for run in range(runs):
        random.seed(run)
        env = Environment(
            [Agent(i, strategy=s) for i, s in enumerate(strategies)],
            create_payoff_matrix(n),
        )
        for t in range(rounds):
            moves, _ = env.run_round(use_global_bonus=False)
            out[run, t] = moves[0] == "cooperate"
    return out


def test_exact_solution_matches_the_agent_based_engine():
    """Same game, same strategies, two independent implementations."""
    discount, rounds = 0.8, 50
    group = [proportional_tft(4)] * 3 + [all_d(4)]
    exact = play_group(linear_dilemma(4), group, discount=discount).cooperation[0]
    sampled = _reference_cooperation(
        ["proportional_tit_for_tat"] * 3 + ["always_defect"], rounds, runs=600
    )
    weights = (1 - discount) * discount ** np.arange(rounds)
    per_run = sampled @ weights
    standard_error = per_run.std(ddof=1) / np.sqrt(len(per_run))
    assert abs(per_run.mean() - exact) < 4 * standard_error


def test_deterministic_play_matches_the_agent_based_engine_exactly():
    rounds = 30
    group = [threshold_tft(4, 2)] * 3 + [all_d(4)]
    sampled = _reference_cooperation(["tit_for_tat"] * 3 + ["always_defect"], rounds, 1)
    discount = 0.5
    exact = play_group(linear_dilemma(4), group, discount=discount).cooperation[0]
    weights = (1 - discount) * discount ** np.arange(rounds)
    assert (sampled @ weights)[0] == pytest.approx(exact, abs=1e-8)


def test_input_validation():
    game = linear_dilemma(3)
    with pytest.raises(ValueError, match="error > 0|0 < error"):
        play_group(game, [all_c(3)] * 3)
    with pytest.raises(ValueError, match="3 strategies"):
        play_group(game, [all_c(3)] * 2, error=0.1)
    with pytest.raises(ValueError, match="probabilities"):
        MemoryOne("bad", 1.2, (0, 0), (1, 1))
    with pytest.raises(ValueError, match="next_game"):
        play_pairs([game, game], tables([all_c(3)]), tables([all_d(3)]), error=0.1)
    assert len(pure_strategies(2)) == 16
    with pytest.raises(ValueError, match="too many"):
        pure_strategies(6)


def test_long_run_play_stays_in_games_it_can_reach():
    good, bad = public_goods(2, 1.6), public_goods(2, 1.2)
    a, b = tables([all_c(2)]), tables([all_d(2)])
    alone = play_pairs(good, a, b, error=0.1)
    closed = play_pairs([good, bad], a, b, error=0.1, next_game=[[0] * 3, [1] * 3])
    for x, y in zip(alone, closed):
        np.testing.assert_allclose(x, y)


def test_long_run_play_weighs_the_games_it_can_end_in():
    # The first round decides for ever: all cooperate -> game 1, otherwise game 2
    games = [public_goods(3, r) for r in (1.2, 2.5, 1.5)]
    follow = [[2, 2, 2, 1], [1] * 4, [2] * 4]
    a, b = tables([threshold_tft(3, 1)]), tables([all_c(3)])
    limit = play_pairs(games, a, b, error=0.1, next_game=follow)
    patient = play_pairs(games, a, b, error=0.1, discount=1 - 1e-7, next_game=follow)
    for x, y in zip(limit, patient):
        np.testing.assert_allclose(x, y, atol=1e-5)
    # With m = 0 everyone always cooperates but for errors, so theory is simple
    p = 0.9**3
    ends = [play_pairs(g, a, b, error=0.1).payoff_b[0, 0] for g in games[1:]]
    assert limit.payoff_b[0, 0] == pytest.approx(p * ends[0] + (1 - p) * ends[1])
