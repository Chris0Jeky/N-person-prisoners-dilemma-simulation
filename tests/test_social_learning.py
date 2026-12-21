"""Learned values, habits and long self-play of Q-learners."""

import numpy as np
import pytest

from npdl.social.games import custom_game, linear_dilemma, public_goods
from npdl.social.learning import (
    critical_discount,
    learn_together,
    optimal_values,
    stability_margin,
)
from npdl.social.repeated import all_d, all_or_none, grim
from npdl.studies.learning_groups import predicted_multiplier


def _two_player_boundary(R, P, e):
    """Critical discount of arXiv 2607.13607 with T = 1 and S = 0."""
    return 2 * (1 + P - R) / ((1 - e) * (2 * (R - P) + e * (P - R - 1)))


@pytest.mark.parametrize(
    "R, P, e", [(0.9, 0.1, 0.1), (0.7, 0.1, 0.1), (0.8, 0.2, 0.05)]
)
def test_two_players_match_the_published_boundary(R, P, e):
    game = custom_game([0, R], [P, 1])
    assert critical_discount(game, e) == pytest.approx(
        _two_player_boundary(R, P, e), abs=1e-4
    )


def test_two_player_margins_match_the_published_formulas():
    R, P, e, d = 0.9, 0.1, 0.1, 0.6
    game = custom_game([0, R], [P, 1])
    # Published values are not scaled by 1 - discount
    both = R - 1 + e / 2 * (1 - P - R)
    both += d / 2 * (1 - e) * (2 * R - (2 - e) * P - e * (1 + R))
    alone = ((2 - e) * P + e * (1 - R)) / 2
    assert stability_margin(game, all_or_none(2), e, d) == pytest.approx((1 - d) * both)
    assert stability_margin(game, all_d(2), e, d) == pytest.approx((1 - d) * alone)


@pytest.mark.parametrize("n", [2, 3, 5])
def test_values_satisfy_the_bellman_equation(n):
    """Checked by playing out every joint move of the co-players."""
    game, habit, e, d = public_goods(n, 0.8 * n), all_or_none(n), 0.1, 0.9
    value = optimal_values(game, habit, e, d)
    for own in (0, 1):
        for k in range(n):
            moved = [1] * k + [0] * (n - 1 - k)
            seen = [k - m + own for m in moved]
            wish = [habit.table[m, s] * (1 - e) + e / 2 for m, s in zip(moved, seen)]
            for move in (0, 1):
                total = 0.0
                for joint in range(1 << (n - 1)):
                    bits = [(joint >> i) & 1 for i in range(n - 1)]
                    chance = np.prod([w if b else 1 - w for w, b in zip(wish, bits)])
                    j = sum(bits)
                    total += chance * (
                        (1 - d) * game.table[move, j] + d * value[move, j].max()
                    )
                assert value[own, k, move] == pytest.approx(total)


def test_a_habit_that_pays_to_leave_has_a_negative_margin():
    assert stability_margin(linear_dilemma(3), all_or_none(3), 0.1, 0.0) < 0
    assert stability_margin(linear_dilemma(3), all_d(3), 0.1, 0.9) > 0


def test_paper_payoffs_never_favour_all_or_none():
    assert np.isnan(critical_discount(linear_dilemma(4), 0.1))
    assert predicted_multiplier(4, 0.1, 0.9) == pytest.approx(2.2836, abs=1e-3)


def test_learners_defect_when_the_multiplier_is_low_and_cooperate_when_high():
    low = learn_together(public_goods(3, 1.2), rounds=200_000)
    assert low.cooperation == pytest.approx(0.05, abs=0.01)
    assert low.all_defect > 0.5 and low.habit.max() < 0.2
    high = learn_together(public_goods(3, 2.8), rounds=2_000_000)
    assert high.cooperation > 0.7
    assert high.habit[1, 2] > 0.8 > high.habit[1, 1]


def test_habit_counts_agree_with_the_time_spent_in_each_habit():
    result = learn_together(
        public_goods(2, 1.6), rounds=100_000, start=all_or_none(2), skip=0
    )
    # Learners hold All-or-None at least as often in each situation as jointly
    assert result.habit[0, 0] >= result.all_or_none
    assert 1 - result.habit[0, 1] >= result.all_or_none


def test_runs_repeat_for_a_seed_and_start_from_a_habit():
    game = public_goods(3, 2.5)
    a, b, c = (learn_together(game, rounds=20_000, seed=s) for s in (1, 1, 2))
    assert a.cooperation == b.cooperation != c.cooperation
    kind = learn_together(game, rounds=200, start=all_or_none(3), skip=0)
    mean = learn_together(game, rounds=200, start=all_d(3), skip=0)
    assert kind.cooperation > 0.5 > mean.cooperation


def test_input_validation():
    game = public_goods(3, 2)
    with pytest.raises(ValueError, match="discount"):
        optimal_values(game, all_d(3), 0.1, 1.0)
    with pytest.raises(ValueError, match="habit for 3"):
        optimal_values(game, grim(2), 0.1, 0.9)
    with pytest.raises(ValueError, match="start"):
        learn_together(game, start="kindly")
    with pytest.raises(ValueError, match="skip"):
        learn_together(game, rounds=10, skip=10)
    with pytest.raises(ValueError, match="shares"):
        learn_together(game, rate=0)
