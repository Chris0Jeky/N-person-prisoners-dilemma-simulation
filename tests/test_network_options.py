"""Opt-in network behaviour: local payoffs and connected rewiring (#67, #68)."""

import logging
import random
import sys
from pathlib import Path

import networkx as nx
import pytest

from npdl.core.agents import Agent
from npdl.core.environment import Environment
from npdl.core.utils import create_payoff_matrix
from npdl.simulation.runner import setup_experiment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "runners"))
import run_scenario_generator as generator  # noqa: E402

LOGGER = logging.getLogger("test")


def _scenario(**extra):
    return {
        "scenario_name": "network",
        "num_agents": 12,
        "num_rounds": 1,
        "network_type": "scale_free",
        "network_params": {"m": 1},
        "agent_strategies": {"always_cooperate": 12},
        **extra,
    }


@pytest.mark.parametrize("payoff_type", ["linear", "exponential", "threshold"])
def test_local_payoffs_give_full_reward_at_every_degree(payoff_type):
    random.seed(1)
    env, _ = setup_experiment(
        _scenario(payoff_type=payoff_type, payoff_normalization="neighborhood"), LOGGER
    )
    assert len({len(n) for n in env.network.values()}) > 1
    _, payoffs = env.run_round(use_global_bonus=False)
    assert list(payoffs.values()) == pytest.approx([3.0] * 12)


def test_default_payoffs_still_scale_with_degree():
    random.seed(1)
    env, _ = setup_experiment(_scenario(), LOGGER)
    _, payoffs = env.run_round(use_global_bonus=False)
    for agent_id, payoff in payoffs.items():
        assert payoff == pytest.approx(3 * len(env.network[agent_id]) / 11)


def test_the_two_normalizations_agree_on_complete_networks():
    results = []
    for normalization in ("population", "neighborhood"):
        random.seed(3)
        env, _ = setup_experiment(
            _scenario(
                network_type="fully_connected",
                agent_strategies={"random": 6, "q_learning": 6},
                payoff_normalization=normalization,
            ),
            LOGGER,
        )
        results.append([env.run_round() for _ in range(20)])
    for (moves_a, pay_a), (moves_b, pay_b) in zip(*results):
        assert moves_a == moves_b and pay_a == pytest.approx(pay_b)


def test_unknown_normalization_is_refused():
    with pytest.raises(ValueError, match="payoff_normalization"):
        setup_experiment(_scenario(payoff_normalization="local"), LOGGER)


def _rewire(keep_connected, seed):
    random.seed(seed)
    strategies = ["always_cooperate", "always_defect"]
    env = Environment(
        [Agent(i, strategy=strategies[i % 2]) for i in range(20)],
        create_payoff_matrix(20),
        network_type="custom",
        network_params={"graph": nx.random_labeled_tree(20, seed=seed)},
        keep_connected=keep_connected,
    )
    edges = env.graph.number_of_edges()
    env.run_round()
    connected = True
    for _ in range(20):
        env.update_network(rewiring_prob=0.5)
        connected &= nx.is_connected(env.graph)
        assert env.graph.number_of_edges() == edges
    return connected


def test_rewiring_can_keep_the_network_connected():
    assert all(_rewire(True, seed) for seed in range(10))
    assert not all(_rewire(False, seed) for seed in range(10))


def test_candidates_do_not_depend_on_the_evaluation_budget(tmp_path, monkeypatch):
    """#66: evaluation used to reseed the generator between candidates."""
    drawn = {}
    original = generator.generate_random_scenario

    def record(i):
        scenario = original(i)
        # Keep evaluation cheap without touching the random stream
        drawn.setdefault(current, []).append(dict(scenario))
        return {**scenario, "num_rounds": 5}

    monkeypatch.setattr(generator, "generate_random_scenario", record)
    for evaluations in (1, 3):
        current = evaluations
        out = tmp_path / str(evaluations)
        generator.run_scenario_generation(
            num_scenarios_to_generate=3,
            num_eval_runs=evaluations,
            num_save_runs=1,
            top_n_to_save=1,
            results_dir=str(out),
            seed=7,
        )
        metadata = (out / "generated_scenarios_metadata.json").read_text()
        assert "deterministic (seed=7)" in metadata
    assert drawn[1] == drawn[3]
