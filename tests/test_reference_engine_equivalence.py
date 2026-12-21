"""The optimised reference engine must reproduce the original one exactly.

``_original_pairwise_round`` is the pair-by-pair loop the engine used up to
1.0.0, kept here as an oracle. The optimised round counts cooperators instead of
visiting every pair, and must give the same moves, payoffs, scores, memories,
Q-tables and random-number stream.
"""

import hashlib
import logging
import random
from pathlib import Path

import numpy as np
import pytest

from npdl.core.agents import Agent
from npdl.core.environment import Environment
from npdl.core.utils import create_payoff_matrix, get_pairwise_payoffs
from npdl.simulation.runner import run_simulation, setup_experiment

STRATEGIES = [
    "tit_for_tat",
    "q_learning",
    "always_defect",
    "pavlov",
    "proportional_tit_for_tat",
    "hysteretic_q",
    "tit_for_two_tats",
    "suspicious_tit_for_tat",
    "generous_tit_for_tat",
    "wolf_phc",
    "ucb1_q",
    "lra_q",
    "q_learning_adaptive",
    "always_cooperate",
    "random",
]
LEARNERS = (
    "q_learning",
    "q_learning_adaptive",
    "lra_q",
    "hysteretic_q",
    "wolf_phc",
    "ucb1_q",
)


def _original_pairwise_round(env, credit):
    moves = {a.agent_id: a.choose_move([]) for a in env.agents}
    games = {a.agent_id: [] for a in env.agents}
    seen = {a.agent_id: {} for a in env.agents}
    ids = [a.agent_id for a in env.agents]
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            pay_a, pay_b = get_pairwise_payoffs(
                moves[a], moves[b], env.R, env.S, env.T, env.P
            )
            games[a].append(pay_a)
            games[b].append(pay_b)
            seen[a][b] = moves[b]
            seen[b][a] = moves[a]
    totals = {}
    averages = {}
    for agent in env.agents:
        aid = agent.agent_id
        totals[aid] = sum(games[aid])
        averages[aid] = totals[aid] / len(games[aid]) if games[aid] else 0
        agent.score += totals[aid]
        cooperated = sum(1 for m in seen[aid].values() if m == "cooperate")
        share = cooperated / len(seen[aid]) if seen[aid] else 0.5
        agent.update_memory(
            my_move=moves[aid],
            neighbor_moves={
                "opponent_coop_proportion": share,
                "specific_opponent_moves": seen[aid],
            },
            reward=averages[aid],
        )
    for agent in env.agents:
        if agent.strategy_type in LEARNERS:
            context = agent.memory[-1]["neighbor_moves"]
            # Up to 1.0.0 the id here was left over from the loop above, so
            # every learner was credited with the last agent's action and reward.
            credited = agent.agent_id if credit == "own" else env.agents[-1].agent_id
            agent.update_q_value(
                action=moves[credited],
                reward=averages[credited],
                next_state_actions={
                    "opponent_coop_proportion": context["opponent_coop_proportion"]
                },
            )
    return moves, totals


def _build(n, payoffs):
    agents = [
        Agent(f"a{i}", strategy=STRATEGIES[i % len(STRATEGIES)]) for i in range(n)
    ]
    return Environment(
        agents, create_payoff_matrix(n), interaction_mode="pairwise", **payoffs
    )


def _state(env):
    return repr([(a.score, a.q_values, list(a.memory)) for a in env.agents])


@pytest.mark.parametrize("n", [1, 2, 3, 15, 31])
@pytest.mark.parametrize(
    "payoffs",
    [
        {},
        {"R": 4, "S": -1, "T": 7, "P": 0},
        {"R": 3.1, "S": 0.1, "T": 5.7, "P": 1.3},
    ],
    ids=["default", "integers", "floats"],
)
@pytest.mark.parametrize("credit", ["own", "last_agent"])
def test_pairwise_round_matches_the_pair_by_pair_loop(n, payoffs, credit):
    payoffs = {**payoffs, "pairwise_credit": credit}
    random.seed(11)
    original = _build(n, payoffs)
    expected = [_original_pairwise_round(original, credit) for _ in range(40)]
    expected_rng = random.getstate()

    random.seed(11)
    optimised = _build(n, payoffs)
    actual = [optimised.run_round() for _ in range(40)]

    assert actual == expected
    assert _state(optimised) == _state(original)
    assert random.getstate() == expected_rng


def test_pairwise_round_still_rejects_unknown_moves():
    env = _build(3, {})
    env.agents[0].choose_move = lambda neighbors: "abstain"
    with pytest.raises(ValueError, match="Invalid moves"):
        env.run_round()


def _tree_hashes(root):
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(root).rglob("*"))
        if p.is_file()
    }


def test_results_do_not_depend_on_the_number_of_workers(tmp_path):
    outputs = []
    for jobs in (1, 2):
        results = tmp_path / f"results{jobs}"
        code = run_simulation(
            scenario_file="scenarios/express_scenarios.json",
            results_dir=str(results),
            log_dir=str(tmp_path / f"logs{jobs}"),
            num_runs=2,
            jobs=jobs,
        )
        assert code == 0
        outputs.append(_tree_hashes(results))
    assert outputs[0]
    assert outputs[0] == outputs[1]


def test_jobs_must_be_positive(tmp_path):
    with pytest.raises(ValueError, match="jobs"):
        run_simulation(log_dir=str(tmp_path), jobs=0)


def test_pairwise_scenarios_use_their_own_payoffs():
    """The runner used to drop payoff_params in pairwise mode."""
    np.random.seed(0)
    env, _ = setup_experiment(
        {
            "scenario_name": "altered",
            "num_agents": 2,
            "num_rounds": 1,
            "network_type": "fully_connected",
            "interaction_mode": "pairwise",
            "agent_strategies": {"always_cooperate": 1, "always_defect": 1},
            "payoff_params": {"R": 4, "S": -1, "T": 7, "P": 0},
        },
        logging.getLogger("test"),
    )
    _, payoffs = env.run_round()
    assert sorted(payoffs.values()) == [-1, 7]


def _late_cooperation(partner, credit, seed, rounds=3000):
    """Cooperation of a Q-learner in the last quarter of a four-player game."""
    random.seed(seed)
    strategies = ["q_learning", "q_learning", partner, partner]
    env = Environment(
        [Agent(i, strategy=s) for i, s in enumerate(strategies)],
        create_payoff_matrix(4),
        interaction_mode="pairwise",
        pairwise_credit=credit,
    )
    results = env.run_simulation(rounds)[-rounds // 4 :]
    return np.mean([r["moves"][0] == "cooperate" for r in results])


@pytest.mark.parametrize("partner", ["always_cooperate", "always_defect"])
def test_pairwise_learners_find_the_dominant_action(partner):
    """Defection strictly dominates against fixed partners.

    A learner should end at its exploration floor, epsilon / 2 = 0.05.
    """
    for seed in range(3):
        assert _late_cooperation(partner, "own", seed) == pytest.approx(0.05, abs=0.04)


def test_the_old_credit_copied_the_last_agent():
    """Why the default changed: the learner never discovers defection."""
    assert _late_cooperation("always_cooperate", "last_agent", 0) > 0.9


def test_unknown_pairwise_credit_is_rejected():
    with pytest.raises(ValueError, match="pairwise_credit"):
        _build(3, {"pairwise_credit": "someone"})
