"""Scenarios in which agents make a separate move towards every opponent."""

import ast
import json
import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from npdl.core.registry import STRATEGIES
from npdl.simulation.runner import run_simulation
from npdl.simulation.scenarios import load_scenarios, setup_experiment

QUIET = logging.getLogger("quiet")
SCENARIOS = Path(__file__).resolve().parents[1] / "scenarios"


def scenario(strategies, mode="individual", **changes):
    return {
        "scenario_name": f"Games_{mode}",
        "num_agents": sum(strategies.values()),
        "num_rounds": 60,
        "network_type": "fully_connected",
        "interaction_mode": "pairwise",
        "pairwise_mode": mode,
        "agent_strategies": strategies,
        **changes,
    }


def play(config, seed=3):
    """Rounds of a scenario, with moves and payoffs keyed by (agent, opponent)."""
    random.seed(seed)
    np.random.seed(seed)
    env, _ = setup_experiment(config, QUIET)
    env.run()
    return env, env.get_round_results()


@pytest.mark.parametrize("name", sorted(STRATEGIES))
@pytest.mark.parametrize("partner", ["tit_for_tat", "randomprob"])
def test_two_players_play_as_in_the_aggregate_mode(name, partner):
    """With one opponent the two pairwise modes are the same game."""
    if name == partner:
        pytest.skip("one entry per strategy")
    pair = {name: 1, partner: 1}
    env, rounds = play(scenario(pair))
    random.seed(3)
    np.random.seed(3)
    whole, _ = setup_experiment(scenario(pair, "aggregate"), QUIET)
    expected = whole.run_simulation(60)
    for found, wanted in zip(rounds, expected):
        for key in ("moves", "payoffs"):
            assert {a: x for (a, _), x in found[key].items()} == wanted[key]
    assert [a.score for a in env.agents] == [a.score for a in whole.agents]
    learned = {state: v for (_, state), v in env.agents[0].q_values.items()}
    assert learned == whole.agents[0].q_values


def test_a_defector_is_quarantined():
    """The Collaborative Hill: 9/10 of moves between reciprocators and one defector."""
    _, rounds = play(scenario({"tit_for_tat": 10, "always_defect": 1}))
    moves = [m for (agent, _), m in rounds[-1]["moves"].items() if agent < 10]
    assert moves.count("cooperate") / len(moves) == pytest.approx(9 / 10)


def test_learners_treat_opponents_differently():
    mix = {"q_learning": 1, "tit_for_tat": 1, "always_defect": 1}
    env, _ = play(scenario(mix, num_rounds=4000, epsilon=0.1, state_type="basic"))
    assert {other for other, _ in env.agents[0].q_values} == {1, 2}


@pytest.mark.parametrize(
    "name, settings, opening",
    [
        ("pavlov", {"initial_move": "defect"}, ["defect", "defect", "defect"]),
        ("tit_for_two_tats", {"memory_length": 1}, ["cooperate"] * 3),
        ("tit_for_two_tats", {}, ["cooperate", "cooperate", "defect"]),
    ],
)
def test_simple_rules_keep_their_settings(name, settings, opening):
    partner = "always_cooperate" if name == "pavlov" else "always_defect"
    _, rounds = play(scenario({name: 1, partner: 1}, num_rounds=3, **settings))
    assert [r["moves"][0, 1] for r in rounds] == opening


def test_learned_values_of_the_native_learner_are_saved(tmp_path):
    config = scenario({"true_pairwise_q_learning": 1, "tit_for_tat": 2})
    path = tmp_path / "one.json"
    path.write_text(json.dumps([config]))
    out = tmp_path / "results"
    folders = {"results_dir": str(out), "log_dir": str(tmp_path / "logs")}
    run_simulation(scenario_file=str(path), num_runs=1, analyze=False, **folders)
    (saved,) = out.rglob("*_agents.csv")
    learner = pd.read_csv(saved).iloc[0]
    assert "avg_cooperate" in learner.final_q_values_avg
    assert {other for other, _ in ast.literal_eval(learner.full_q_values)} == {1, 2}


def test_payoffs_rounds_noise_and_episodes_are_used():
    config = scenario(
        {"always_cooperate": 3},
        num_rounds=50,
        episodes=2,
        noise_level=0.2,
        payoff_params={"R": 4, "S": -1, "T": 6, "P": 0},
    )
    env, rounds = play(config)
    assert [r["round"] for r in rounds] == list(range(100))
    payoffs = [p for r in rounds for p in r["payoffs"].values()]
    assert set(payoffs) == {4, -1, 6, 0}
    assert sum(payoffs) == sum(a.score for a in env.agents)
    flips = np.mean([m == "defect" for r in rounds for m in r["moves"].values()])
    assert flips == pytest.approx(0.2, abs=0.05)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"network_type": "random"}, "fully_connected"),
        ({"payoff_type": "threshold"}, "linear payoffs"),
        ({"pairwise_mode": "single"}, "pairwise_mode"),
        ({"num_agents": 1, "agent_strategies": {"pavlov": 1}}, "two agents"),
    ],
)
def test_what_it_cannot_do_is_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        setup_experiment({**scenario({"tit_for_tat": 3}), **changes}, QUIET)


def test_the_shipped_comparison_file_runs(tmp_path):
    """Grouped files were refused before; shorten this one and run all of it."""
    path = SCENARIOS / "true_pairwise_scenarios.json"
    names = [s["scenario_name"] for s in load_scenarios(str(path))]
    assert len(names) == len(set(names)) == 11
    groups = json.loads(path.read_text())
    for group in groups["scenarios"]:
        for one in group["scenarios"]:
            one["num_rounds"] = 12
    short = tmp_path / "short.json"
    short.write_text(json.dumps(groups))
    out = tmp_path / "results"
    code = run_simulation(
        scenario_file=str(short),
        results_dir=str(out),
        log_dir=str(tmp_path / "logs"),
        num_runs=1,
        analyze=False,
    )
    assert code == 0
    last = {}
    for name in ("Aggregate", "Individual"):
        (saved,) = (out / f"Mixed_Opponents_{name}").rglob("*_rounds.csv")
        table = pd.read_csv(saved)
        last[name] = (table[table["round"] == 11].move == "cooperate").mean()
        assert ("opponent_id" in table) == (name == "Individual")
    # 10 Tit-for-Tat, 5 cooperators and 5 defectors
    assert last["Individual"] == pytest.approx((10 * 14 + 5 * 19) / (20 * 19))
    assert last["Aggregate"] == pytest.approx(5 / 20)
