"""Stable norms in group games, against published counts and direct simulation."""

import numpy as np
import pytest

from npdl.social.reputation import _mirror, stable_norms


@pytest.fixture(scope="module")
def three():
    return stable_norms(3, 0.02, 0.02, 0.02)


@pytest.mark.parametrize("r, count", [(2, 656), (1.5, 250), (1.1, 128), (1.02, 24)])
def test_counts_match_the_published_ones(three, r, count):
    """arXiv 2604.25175, groups of 3, every error rate 0.02."""
    assert len(three.at(r).norm) == count


def test_the_successful_norms_share_the_published_bits(three):
    stable = three.at(1.1)

    def judged_good(own, good, move):
        return (stable.norm >> (2 * (own * 3 + good) + move)) & 1

    # Among two good co-players cooperation looks good and defection bad
    for own in (0, 1):
        assert judged_good(own, 2, 1).all() and not judged_good(own, 2, 0).any()
    # A good player may refuse a group with one bad member, and does
    assert judged_good(1, 1, 0).all()
    assert (((stable.acts >> 4) & 1) == 0).all()


def _simulate(norm, acts, n, slip, blur, players=6000, rounds=150, seed=0):
    """Share of cooperative moves in a population that shares one opinion."""
    rng = np.random.default_rng(seed)
    good = np.ones(players, dtype=int)
    moved = []
    for _ in range(rounds):
        # Each player acts once towards n - 1 random others
        others = rng.integers(0, players, (players, n - 1))
        situation = good * n + good[others].sum(1)
        move = (acts >> situation) & 1 & (rng.random(players) >= slip)
        looks = (norm >> (2 * situation + move)) & 1
        luck = rng.random(players)
        looks = np.where(luck < blur, 1, np.where(luck < 2 * blur, 0, looks))
        good = looks
        moved.append(move.mean())
    return np.mean(moved[rounds // 2 :])


@pytest.mark.parametrize("n, coarse", [(2, False), (3, False), (5, True)])
def test_cooperation_matches_a_simulated_population(n, coarse):
    found = stable_norms(n, 0.05, 0.05, 0.05, coarse=coarse).at(1.5)
    for i in np.argsort(-found.cooperation)[:3]:
        sampled = _simulate(int(found.norm[i]), int(found.acts[i]), n, 0.05, 0.05)
        assert sampled == pytest.approx(found.cooperation[i], abs=0.01)


def test_simple_norms_are_part_of_the_full_search(three):
    simple = stable_norms(3, 0.02, 0.02, 0.02, coarse=True)
    every = {(a, b): v for a, b, v in zip(three.norm, three.acts, three.need)}
    assert len(simple.norm) > 100
    for a, b, need in zip(simple.norm, simple.acts, simple.need):
        assert every[a, b] == pytest.approx(need)


def test_swapping_the_words_twice_changes_nothing():
    for norm, acts in [(0, 1), (1234, 45), (4095, 7)]:
        assert _mirror(3, *_mirror(3, norm, acts)) == (norm, acts)


def test_more_errors_need_better_payoffs():
    need = [stable_norms(3, e, e, e, coarse=True) for e in (0.01, 0.05)]
    low, high = (f.need[f.cooperation > 0.5].min() for f in need)
    assert 1 < low < high


def test_input_validation():
    with pytest.raises(ValueError, match="two players"):
        stable_norms(1)
    with pytest.raises(ValueError, match="coarse=True"):
        stable_norms(4)
    with pytest.raises(ValueError, match="unique"):
        stable_norms(2, blur_good=0, blur_bad=0)
    with pytest.raises(ValueError, match="chances"):
        stable_norms(2, blur_good=0.6, blur_bad=0.5)


def test_unfair_judgement_keeps_both_wordings():
    found = stable_norms(2, blur_good=0.01, blur_bad=0.1).at(1.5)
    pairs = zip(found.norm.tolist(), found.acts.tolist())
    kept = dict(zip(pairs, found.cooperation))
    assert kept[1, 1] > kept[191, 8] + 0.1
