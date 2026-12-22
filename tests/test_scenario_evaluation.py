"""Playing a scenario repeatedly for the generators and sweeps."""

import math
import os
import sys

import pytest

from npdl.simulation.evaluate import (
    Evaluation,
    evaluate_scenario,
    evaluate_scenarios,
    play_and_save,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "runners"))

from run_scenario_generator import evaluate_scenario_run  # noqa: E402

SCENARIO = {
    "scenario_name": "Evaluated",
    "num_agents": 8,
    "num_rounds": 15,
    "network_type": "small_world",
    "network_params": {"k": 4, "beta": 0.1},
    "agent_strategies": {"q_learning": 4, "random": 4},
}


def cooperation(world, rounds):
    moves = [move for r in rounds for move in r["moves"].values()]
    return {"cooperation": moves.count("cooperate") / len(moves)}


def test_results_depend_on_seeds_and_not_on_workers():
    other = {**SCENARIO, "agent_strategies": {"wolf_phc": 8}}
    work = [(SCENARIO, range(3), cooperation), (other, range(3, 6), cooperation)]
    alone, shared = (evaluate_scenarios(work, jobs) for jobs in (1, 2))
    assert alone == shared
    assert len({run["cooperation"] for run in alone[0].runs}) > 1
    with pytest.raises(ValueError, match="jobs"):
        evaluate_scenarios(work, 0)


def test_individual_games_can_be_evaluated():
    games = {
        **SCENARIO,
        "network_type": "fully_connected",
        "interaction_mode": "pairwise",
        "pairwise_mode": "individual",
        "agent_strategies": {"tit_for_tat": 7, "always_defect": 1},
    }
    (run,) = evaluate_scenario({**games, "num_rounds": 1}, [0], cooperation).runs
    assert run["cooperation"] == pytest.approx(7 / 8)


def test_a_failing_run_is_reported_and_the_rest_kept():
    def measure(world, rounds):
        measure.calls += 1
        if measure.calls == 2:
            raise RuntimeError("no luck")
        return {"calls": measure.calls}

    measure.calls = 0
    found = evaluate_scenario(SCENARIO, range(5, 8), measure)
    assert [run["calls"] for run in found.runs] == [1, 3]
    assert found.errors == ["seed 6: no luck"]


def test_averages_leave_out_missing_values():
    found = Evaluation([{"a": 1.0, "b": math.nan}, {"a": 3.0}], [])
    means = found.averages(spread=True)
    assert means["avg_a"] == 2 and means["std_a"] == 1
    assert math.isnan(means["avg_b"])
    assert Evaluation([], ["x"]).averages() == {}


def test_saved_runs_are_numbered_from_zero(tmp_path):
    assert play_and_save(SCENARIO, [40, 41], str(tmp_path)) == []
    found = sorted(p.parent.name for p in tmp_path.rglob("*_rounds.csv"))
    assert found == ["run_00", "run_01"]


def test_the_generator_measures_clustering():
    """A missing import, hidden by a bare except, made this 0 for every network."""
    (run,) = evaluate_scenario(SCENARIO, [0], evaluate_scenario_run).runs
    assert run["network_clustering"] > 0
