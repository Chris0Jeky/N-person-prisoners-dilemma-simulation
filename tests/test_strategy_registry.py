"""One list of strategies drives agents, scenarios, logs and saved results."""

import logging

import pandas as pd
import pytest

from npdl.core.agents import Agent
from npdl.core.environment import Environment
from npdl.core.registry import (
    DEFAULTS,
    STRATEGIES,
    find_strategy,
    is_learner,
    register_strategy,
)
from npdl.core.strategies import Strategy
from npdl.core.utils import create_payoff_matrix
from npdl.simulation.runner import execute_run, setup_experiment

QUIET = logging.getLogger("quiet")


def scenario(**changes):
    return {
        "scenario_name": "Registry",
        "num_agents": 4,
        "num_rounds": 5,
        "network_type": "fully_connected",
        "agent_strategies": {"q_learning": 2, "wolf_phc": 2},
        **changes,
    }


def agents_of(**changes):
    return setup_experiment(scenario(**changes), QUIET)[0].agents


@pytest.mark.parametrize("name", sorted(STRATEGIES))
@pytest.mark.parametrize("mode", ["neighborhood", "pairwise"])
def test_every_strategy_plays_in_both_modes(name, mode):
    agents = [Agent(i, name) for i in range(3)]
    env = Environment(agents, create_payoff_matrix(3), interaction_mode=mode)
    results = env.run_simulation(20)
    assert {m for r in results for m in r["moves"].values()} <= {"cooperate", "defect"}
    assert bool(agents[0].q_values) == is_learner(name)


def test_defaults_cover_every_listed_setting():
    for name, entry in STRATEGIES.items():
        assert set(entry.settings) <= set(DEFAULTS), name


def test_settings_reach_only_the_strategies_that_take_them():
    learner, wolf = agents_of(learning_rate=0.3, alpha_win=0.02)[1:3]
    assert learner.strategy.learning_rate == 0.3
    assert wolf.strategy.alpha_win == 0.02
    assert Agent(0, "always_defect", learning_rate=0.3).choose_move([]) == "defect"


def test_settings_of_one_strategy_win_over_those_of_all():
    agents = agents_of(
        learning_rate=0.3, agent_params={"wolf_phc": {"learning_rate": 0.7}}
    )
    assert [a.strategy.learning_rate for a in agents] == [0.3, 0.3, 0.7, 0.7]


def test_group_learners_read_the_scenario():
    agent, *_ = agents_of(
        agent_strategies={"n_person_q_learning": 4}, learning_rate=0.3, N=4
    )
    assert agent.strategy.learning_rate == 0.3 and agent.strategy.N == 4


def test_mistakes_are_named():
    with pytest.raises(ValueError, match="always_cooperate"):
        find_strategy("always_coperate")
    with pytest.raises(TypeError, match="generousity"):
        Agent(0, "generous_tit_for_tat", generousity=0.2)
    with pytest.raises(ValueError, match="q_learning has no setting .*alpha_win"):
        agents_of(agent_params={"q_learning": {"alpha_win": 0.1}})
    with pytest.raises(ValueError, match="already registered"):
        register_strategy("random", Strategy)


def test_your_own_strategy_runs_from_a_scenario(monkeypatch, tmp_path):
    class Alternate(Strategy):
        """Cooperate every ``period`` rounds, and count the rewards seen."""

        def __init__(self, period=2):
            self.period, self.rewards = period, 0

        def choose_move(self, agent, neighbors):
            return "defect" if len(agent.memory) % self.period else "cooperate"

        def update(self, agent, action, reward, neighbor_moves):
            self.rewards += 1

    monkeypatch.setattr("npdl.core.registry.STRATEGIES", dict(STRATEGIES))
    register_strategy("alternate", Alternate, ("period",), learns=True)
    mine = scenario(agent_strategies={"alternate": 4}, period=5)
    env, scores = setup_experiment(mine, QUIET)
    moves = [r["moves"][0] for r in env.run_simulation(6)]
    assert moves == ["cooperate"] + ["defect"] * 4 + ["cooperate"]
    assert env.agents[0].strategy.rewards == 6
    outcome = execute_run(mine, 0, scores, str(tmp_path), QUIET)
    assert outcome.error is None and outcome.save_error is None
    (saved,) = tmp_path.rglob("*_agents.csv")
    assert set(pd.read_csv(saved).strategy) == {"alternate"}
