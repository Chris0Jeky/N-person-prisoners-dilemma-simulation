"""The dial between pairwise and neighbourhood voting."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from npdl.social.games import linear_dilemma
from npdl.social.policies import Always, FromFunction, Observation, TitForTat, play
from npdl.social.repeated import all_d, play_group, proportional_tft
from npdl.social.votes import (
    Voter,
    _plan,
    _play_arrays,
    _play_loops,
    expected_cooperation,
    make_layout,
    simulate_votes,
)

TFT = Voter("tft")
TFT_E = Voter("tft", explore=0.1)
ALL_C, ALL_D = Voter("cooperate"), Voter("defect")
PAPER = Path(__file__).resolve().parents[1] / "paper"


@pytest.mark.parametrize("vote_size", [1, 2, 3, 4, 6, 12, 5])
@pytest.mark.parametrize("shuffled", [False, True])
def test_layout_is_consistent(vote_size, shuffled):
    rng = np.random.default_rng(3) if shuffled else None
    layout = make_layout(13, vote_size, rng)
    for i in range(13):
        assert sorted(layout.peers[i]) == [j for j in range(13) if j != i]
        for j, back in zip(layout.peers[i], layout.back[i]):
            position = list(layout.peers[j]).index(i)
            assert layout.block[j][position] == back
    counts = np.bincount(layout.block[0])
    assert (counts[:-1] == vote_size).all() and counts[-1] <= vote_size


def test_pairwise_voting_quarantines_a_defector():
    """The Collaborative Hill: TFT pairs never notice someone else's defector."""
    cooperation = expected_cooperation([TFT, TFT, ALL_D], vote_size=1)
    np.testing.assert_allclose(cooperation, [0.5, 0.5, 0])


def test_neighbourhood_voting_collapses():
    """The Tragic Valley: with one defector in three, votes halve each round."""
    path = expected_cooperation([TFT, TFT, ALL_D], vote_size=2, rounds=6)
    np.testing.assert_allclose(path[:, 0], 0.5 ** np.arange(6))
    assert expected_cooperation([TFT, TFT, ALL_D], 2)[0] == pytest.approx(0, abs=1e-9)


def test_exact_votes_match_the_markov_solution():
    """Neighbourhood voting is the group game solved in npdl.social.repeated."""
    group = [proportional_tft(4)] * 3 + [all_d(4)]
    # An error rate of 0.05 flips actions, which equals a 10% coin flip
    exact = play_group(linear_dilemma(4), group, error=0.05).cooperation
    noisy = [TFT_E] * 3 + [Voter("defect", explore=0.1)]
    np.testing.assert_allclose(expected_cooperation(noisy, 3), exact, atol=1e-9)


@pytest.mark.parametrize("column, partner", [("AllC", ALL_C), ("AllD", ALL_D)])
def test_theory_reproduces_the_papers_plotted_averages(column, partner):
    """paper/avgStatic100.txt: two TFT-E and one fixed agent, 100 runs.

    The data match a 10% chance of flipping the action, which is a 20% chance of
    a coin flip, and a group share that counts the agent's own last vote.
    """
    data = pd.read_csv(PAPER / "avgStatic100.txt", sep="\t").iloc[20:]
    voters = [Voter("tft", explore=0.2)] * 2 + [partner]
    pairwise = expected_cooperation(voters, 1)[0]
    neighbourhood = expected_cooperation(voters, 2, count_self=True)[0]
    assert data[f"P2_TFT-E+{column}_mean"].mean() == pytest.approx(pairwise, abs=0.01)
    assert data[f"N2_TFT-E+{column}_mean"].mean() == pytest.approx(
        neighbourhood, abs=0.01
    )


@pytest.mark.parametrize("vote_size", [1, 2, 4, 8])
@pytest.mark.parametrize("count_self", [False, True])
def test_simulation_agrees_with_theory(vote_size, count_self):
    voters = [Voter("tft", explore=0.1, generosity=0.1)] * 7 + [ALL_D, Voter("random")]
    exact = expected_cooperation(voters, vote_size, count_self=count_self)[:7].mean()
    result = simulate_votes(
        voters, vote_size, 600, 150, seed=1, window=500, count_self=count_self
    )
    start = expected_cooperation(voters, vote_size, 500, count_self=count_self)
    per_run = result.cooperation[0, :, :7].mean(1)
    error = per_run.std(ddof=1) / np.sqrt(len(per_run))
    assert abs(per_run.mean() - start[:, :7].mean()) < 4 * error
    assert abs(start[-1, :7].mean() - exact) < 1e-3


def test_cooperation_falls_as_votes_are_shared():
    voters = [TFT_E] * 12 + [ALL_D]
    levels = [expected_cooperation(voters, s)[:12].mean() for s in (1, 2, 3, 4, 6, 12)]
    assert all(a > b for a, b in zip(levels, levels[1:]))


def test_payoffs_do_not_depend_on_who_shares_a_vote():
    for size in (1, 2, 4):
        everyone = simulate_votes([ALL_C] * 5, size, 5, 2).payoff
        nobody = simulate_votes([ALL_D] * 5, size, 5, 2).payoff
        np.testing.assert_allclose(everyone, 3)
        np.testing.assert_allclose(nobody, 1)


def test_learners_find_the_dominant_action_against_fixed_partners():
    voters = [Voter("q_learning", explore=0.1)] + [ALL_C, ALL_D]
    for size in (1, 2):
        result = simulate_votes(voters, size, 6000, 40, seed=2, window=1000)
        assert result.cooperation[-1, :, 0].mean() == pytest.approx(0.05, abs=0.02)


def test_simulation_is_reproducible():
    voters = [TFT_E] * 3 + [Voter("q_learning", explore=0.1), Voter("threshold")]
    runs = [simulate_votes(voters, 2, 50, 5, seed=s).cooperation for s in (4, 4, 5)]
    np.testing.assert_array_equal(runs[0], runs[1])
    assert (runs[0] != runs[2]).any()


@pytest.mark.parametrize("vote_size", [1, 2, 3, 6])
def test_policies_play_the_same_game_as_the_batched_engine(vote_size):
    """Threshold voters are deterministic, so both must agree move for move."""

    def threshold(observation):
        if not observation.received:
            return ["cooperate"] * len(observation.groups)
        last = observation.received[-1]
        return [
            (
                "cooperate"
                if sum(last[j] == "cooperate" for j in group) >= 0.5 * len(group)
                else "defect"
            )
            for group in observation.groups
        ]

    transcript = play(
        [FromFunction(threshold)] * 5 + [Always("defect")] * 2, vote_size, 12
    )
    batched = simulate_votes([Voter("threshold")] * 5 + [ALL_D] * 2, vote_size, 12, 1)
    np.testing.assert_allclose(transcript.cooperation, batched.cooperation[:, 0])
    np.testing.assert_allclose(transcript.payoffs, batched.payoff[:, 0])


def test_observations_are_plain_data():
    import json

    seen = []

    def spy(observation: Observation):
        seen.append(json.loads(json.dumps(observation.to_dict())))
        return ["cooperate"] * len(observation.groups)

    play([FromFunction(spy), TitForTat(), Always("defect")], 1, 4, memory=2)
    last = seen[-1]
    assert last["round"] == 3 and len(last["received"]) == 2
    assert last["groups"] == [[1], [2]]
    assert last["received"][-1] == {"1": "cooperate", "2": "defect"}
    assert last["payoffs"][-1] == pytest.approx(1.5)


def test_invalid_answers_are_refused_or_recorded():
    broken = FromFunction(lambda observation: "cooperate")
    with pytest.raises(ValueError, match="must return 1 moves"):
        play([broken, Always("defect"), Always("defect")], 2, 1)
    transcript = play(
        [broken, Always("defect"), Always("defect")], 2, 3, on_invalid="defect"
    )
    assert len(transcript.invalid) == 3
    assert transcript.cooperation[0] == [0, 0, 0]


def test_validation():
    with pytest.raises(ValueError, match="unknown rule"):
        Voter("grim")
    with pytest.raises(ValueError, match="vote_size"):
        make_layout(4, 4)
    with pytest.raises(ValueError, match="no exact solution"):
        expected_cooperation([Voter("q_learning"), ALL_D], 1)
    with pytest.raises(ValueError, match="move must be"):
        Always("abstain")


@pytest.mark.parametrize("memory", [None, 0, 1, 3, 5, 50])
def test_agents_see_the_last_rounds_up_to_their_memory(memory):
    seen = []

    def look(observation):
        seen.append(observation.received)
        return ["cooperate"] * len(observation.groups)

    play([FromFunction(look), Always("defect")], 1, 8, memory=memory)
    limit = 8 if memory is None else memory
    assert [len(history) for history in seen] == [min(t, limit) for t in range(8)]


@pytest.mark.parametrize("vote_size", [1, 3, 4, 8])
@pytest.mark.parametrize("count_self", [False, True])
def test_both_engines_play_the_same_game(vote_size, count_self):
    """Loops and array operations use the same draws, so they agree exactly."""
    learner = Voter("q_learning", explore=0.1, learning_rate=0.2, discount=0.8)
    voters = [learner, TFT_E, Voter("threshold", threshold=0.6), ALL_D, learner]
    voters += [Voter("tft", generosity=0.2), Voter("random"), ALL_C]
    voters += [Voter("defect", explore=0.3)]
    layout = make_layout(len(voters), vote_size, np.random.default_rng(5))
    plan, payoffs = _plan(voters, layout), (3.1, 0.2, 4.7, 1.0)
    results = [
        play(plan, payoffs, 6, 10, 7, count_self, np.random.default_rng(1))
        for play in (_play_loops, _play_arrays)
    ]
    for loops, arrays in zip(*results):
        assert arrays.std() > 0
        np.testing.assert_allclose(loops, arrays, atol=1e-13)
