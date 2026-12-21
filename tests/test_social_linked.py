"""Group votes with private favours: exact play, evolution and learners."""

import numpy as np
import pytest

from npdl.social import linked
from npdl.social.evolution import fixation_probability
from npdl.social.linked import (
    GUARDIAN,
    LinkedGame,
    _favours,
    evolve_linked,
    learn_linked,
    needed_share,
)

FRIEND = (0, 0b10100101)  # Win-Stay Lose-Shift with favours, never contributes


def _play(first, second, error, rounds, seed=0):
    """Two partners, decision by decision."""
    rng = np.random.default_rng(seed)
    a = b = 0
    helped = np.zeros(2)
    flip = rng.random((rounds, 4)) < error
    for t in range(rounds):
        put_a, put_b = first[0] ^ flip[t, 0], second[0] ^ flip[t, 1]
        wish_a = (first[1] >> (4 * a + 2 * put_b + b)) & 1
        wish_b = (second[1] >> (4 * b + 2 * put_a + a)) & 1
        a, b = int(wish_a ^ flip[t, 2]), int(wish_b ^ flip[t, 3])
        helped += a, b
    return helped / rounds


@pytest.mark.parametrize(
    "first, second",
    [(FRIEND, FRIEND), (GUARDIAN, GUARDIAN), (GUARDIAN, FRIEND), ((1, 77), (0, 201))],
)
def test_favours_match_step_by_step_play(first, second):
    exact = _favours(np.array([first]), np.array([second]), 0.05)
    sampled = _play(first, second, 0.05, 60_000)
    assert [float(x[0]) for x in exact] == pytest.approx(list(sampled), abs=0.012)


def test_guardians_help_contributors_and_refuse_free_riders():
    pair = np.array([GUARDIAN])
    assert _favours(pair, pair, 0.01)[0][0] > 0.9
    assert _favours(pair, np.array([FRIEND]), 0.01)[0][0] < 0.05


@pytest.mark.parametrize("guardians", [0.0, 0.25])
def test_evolution_matches_payoffs_added_up_person_by_person(guardians, monkeypatch):
    """Two types, every co-player counted one at a time."""
    game, error, size, beta = LinkedGame(4, 1.5, 0.5), 0.02, 12, 3.0
    found = evolve_linked(game, error, size, beta, guardians=guardians)
    types = [tuple(t) for t in found.types.tolist()]
    i, j = types.index(FRIEND), types.index(GUARDIAN)
    fixed = round(guardians * size)
    free = size - fixed

    def earns(me, others):
        rate = {0: error, 1: 1 - error}
        paid = 1 - game.share
        back = game.multiplier * paid / game.n
        total = (back - paid) * rate[me[0]]
        for other in others:
            mine, theirs = _favours(np.array([me]), np.array([other]), error)
            private = game.share * (game.gain * theirs[0] - mine[0])
            total += (private + back * (game.n - 1) * rate[other[0]]) / len(others)
        return total

    def takes_over(mutant, resident):
        guard = [GUARDIAN] * fixed
        pi_m, pi_r = [], []
        for k in range(1, free):
            crowd = [mutant] * k + [resident] * (free - k) + guard
            as_mutant, as_resident = crowd.copy(), crowd.copy()
            as_mutant.remove(mutant)
            as_resident.remove(resident)
            pi_m.append(earns(mutant, as_mutant))
            pi_r.append(earns(resident, as_resident))
        return fixation_probability(pi_m, pi_r, beta)

    # Catch the matrix of takeover chances on its way to the long-run shares
    seen = {}
    monkeypatch.setattr(
        linked, "rare_mutation_distribution", lambda f: seen.setdefault("f", f)[0]
    )
    evolve_linked(game, error, size, beta, guardians=guardians)
    assert seen["f"][i, j] == pytest.approx(takes_over(GUARDIAN, FRIEND))
    assert seen["f"][j, i] == pytest.approx(takes_over(FRIEND, GUARDIAN))


def test_hidden_contributions_leave_free_riding_in_place():
    found = evolve_linked(LinkedGame(5, 1.5, 0.5), size=30, linked=False)
    assert len(found.types) == 32
    assert found.contributions < 0.05 < 0.5 < found.favours


def test_enough_guardians_make_the_rest_contribute():
    game = LinkedGame(5, 1.5, 0.7)
    few, many = (
        evolve_linked(game, size=40, guardians=g).contributions for g in (0.1, 0.8)
    )
    assert few < 0.3 and many > 0.9


def test_favours_count_the_guardians_among_the_partners(monkeypatch):
    """Friends help each other but are refused by guardians in the end."""

    def only_friends(fixation):
        types = [(c, rule) for c in (0, 1) for rule in range(256)]
        return np.array([float(t == FRIEND) for t in types])

    monkeypatch.setattr(linked, "rare_mutation_distribution", only_friends)
    found = evolve_linked(LinkedGame(4, 1.5, 0.5), 0.01, size=20, guardians=0.6)
    among = _favours(np.array([FRIEND]), np.array([FRIEND]), 0.01)[0][0]
    beside = _favours(np.array([FRIEND]), np.array([GUARDIAN]), 0.01)[0][0]
    assert found.favours == pytest.approx((7 * among + 12 * beside) / 19)
    assert beside < among


def test_needed_share_balances_saving_and_loss():
    share = needed_share(20, 1.5, 3.0)
    assert LinkedGame(20, 1.5, share).sacrifice == pytest.approx(share * (3 - 1))
    assert needed_share(4, 5.0, 3.0) == 0


@pytest.mark.parametrize("n, partners", [(5, 2), (6, 4), (4, 3)])
def test_learners_free_ride_without_favours_and_repeat_for_a_seed(n, partners):
    alone = LinkedGame(n, 1.5, 0.0, partners=partners)
    assert learn_linked(alone, rounds=100_000)[0] == pytest.approx(0.05, abs=0.01)
    game = LinkedGame(n, 1.5, 0.6, partners=partners)
    assert learn_linked(game, rounds=5000, seed=3) == learn_linked(
        game, rounds=5000, seed=3
    )


def test_input_validation():
    with pytest.raises(ValueError, match="partners"):
        LinkedGame(4, 1.5, 0.2, partners=4)
    with pytest.raises(ValueError, match="share"):
        LinkedGame(4, 1.5, 1.2)
    with pytest.raises(ValueError, match="error"):
        evolve_linked(LinkedGame(4, 1.5, 0.2), error=0)
    with pytest.raises(ValueError, match="fill a group"):
        evolve_linked(LinkedGame(40, 1.5, 0.2), size=20)
    with pytest.raises(ValueError, match="guardians"):
        evolve_linked(LinkedGame(4, 1.5, 0.2), size=20, guardians=1)
    with pytest.raises(ValueError, match="even"):
        learn_linked(LinkedGame(6, 1.5, 0.2, partners=3))
