"""From a scenario file to agents that are ready to play."""

import json
import logging
import os
import random
from typing import Any, Dict, List, Tuple, Union

import numpy as np

from npdl.core.agents import Agent
from npdl.core.environment import Environment
from npdl.core.registry import find_strategy
from npdl.core.true_pairwise_adapter import TruePairwiseSimulationAdapter
from npdl.core.utils import create_payoff_matrix
from npdl.experiments import validate_scenario_file
from npdl.simulation.output_paths import validate_scenario_names


def load_scenarios(file_path: str) -> List[Dict[str, Any]]:
    """Load scenario definitions from a JSON file.

    The file holds a list of scenarios, or groups of them for comparison, which are
    turned into one list.

    Args:
        file_path: Path to the JSON file containing scenario definitions

    Returns:
        List of scenario dictionaries

    Raises:
        FileNotFoundError: If the scenario file doesn't exist
        json.JSONDecodeError: If the scenario file is invalid JSON
        ValidationError: If the scenario file fails schema validation
        ValueError: If scenario names are unsafe or collide
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Scenario file not found: {file_path}")

    validate_scenario_file(file_path)
    with open(file_path, "r") as f:
        scenarios = json.load(f)
    if isinstance(scenarios, dict):
        scenarios = _flatten_groups(scenarios)
    validate_scenario_names(scenarios)
    return scenarios


def _flatten_groups(groups: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Turn the grouped file format into the flat one, keeping the group's name."""
    flat = []
    for group in groups["scenarios"]:
        for one in group["scenarios"]:
            flat.append(
                {
                    "network_type": "fully_connected",
                    **one,
                    "scenario_name": one["name"],
                    "group": group["name"],
                    "num_agents": sum(e["count"] for e in one["agent_strategies"]),
                }
            )
    return flat


def _roster(scenario: Dict[str, Any]) -> List[Tuple[str, int, Dict[str, Any]]]:
    """List the strategies of a scenario with their number and own settings.

    ``agent_strategies`` maps strategies to numbers, or lists entries with ``type``,
    ``count`` and settings, which allows one strategy with different settings.
    """
    if "agent_strategies" not in scenario:
        raise ValueError(
            f"Missing 'agent_strategies' in scenario: {scenario['scenario_name']}"
        )
    entries = scenario["agent_strategies"]
    if isinstance(entries, dict):
        own = scenario.get("agent_params", {})
        return [(name, count, own.get(name, {})) for name, count in entries.items()]
    return [
        (
            entry["type"],
            entry["count"],
            {k: v for k, v in entry.items() if k not in ("type", "count")},
        )
        for entry in entries
    ]


def _agent_settings(
    scenario: Dict[str, Any], strategy: str, own: Dict[str, Any]
) -> Dict[str, Any]:
    """Collect what a scenario says about agents with this strategy.

    Settings at the top level hold for every strategy that takes them. Those in
    ``own`` were given for this one and win.
    """
    entry = find_strategy(strategy)
    settings = {
        "strategy": strategy,
        "memory_length": scenario.get("memory_length", 10),
        "q_init_type": scenario.get("q_init_type", "zero"),
        "max_possible_payoff": scenario.get(
            "max_possible_payoff", scenario.get("payoff_params", {}).get("T", 5.0)
        ),
        **{name: scenario[name] for name in entry.settings if name in scenario},
    }
    unknown = set(own) - set(settings) - set(entry.settings)
    if unknown:
        raise ValueError(f"{strategy} has no setting {sorted(unknown)}")
    return {**settings, **own}


def _theoretical_scores(size: int, payoffs: Dict[str, List[float]]) -> Dict[str, float]:
    """Total payoff of a round if all cooperate, all defect, or half do each."""
    helped, exploited = payoffs["C"], payoffs["D"]
    cooperators = size // 2
    half = cooperators * helped[max(0, cooperators - 1)] if cooperators else 0
    half += (size - cooperators) * exploited[min(cooperators, size - 1)]
    return {
        "max_cooperation": size * helped[size - 1],
        "max_defection": size * exploited[0],
        "half_half": half,
    }


def _individual_games(scenario: Dict[str, Any]) -> TruePairwiseSimulationAdapter:
    """Build a game in which agents make a separate move towards every other one."""
    if scenario["network_type"] != "fully_connected":
        raise ValueError("individual pairwise games need a fully_connected network")
    if scenario.get("payoff_type", "linear") != "linear":
        raise ValueError("individual pairwise games have linear payoffs")
    agents: List[Dict[str, Any]] = []
    for strategy, count, own in _roster(scenario):
        if not strategy.startswith("true_pairwise_"):
            own = _agent_settings(scenario, strategy, own)
            own.pop("strategy")
        agents += [
            {**own, "type": strategy, "id": len(agents) + i} for i in range(count)
        ]
    if len(agents) < 2:
        raise ValueError("individual pairwise games need at least two agents")
    payoffs = {"R": 3, "S": 0, "T": 5, "P": 1, **scenario.get("payoff_params", {})}
    games = TruePairwiseSimulationAdapter(
        {
            "agents": agents,
            "rounds": scenario["num_rounds"],
            "episodes": scenario.get("episodes", 1),
            "noise_level": scenario.get("noise_level", 0.0),
            "reset_between_episodes": scenario.get("reset_between_episodes", True),
            "payoffs": tuple(payoffs[name] for name in "RSTP"),
        }
    )
    games.setup()
    return games


#: What a scenario is played in
World = Union[Environment, TruePairwiseSimulationAdapter]


def setup_experiment(
    scenario: Dict[str, Any], logger: logging.Logger
) -> Tuple[World, Dict[str, float]]:
    """Sets up agents and environment for a scenario run.

    Args:
        scenario: Scenario dictionary containing simulation parameters
        logger: Logger object for logging information

    Returns:
        The environment, or the set of individual games, and theoretical scores

    Raises:
        ValueError: If the scenario contains invalid parameters
    """
    logger.debug(f"Setting up agents for scenario: {scenario['scenario_name']}")
    # Create payoff matrix
    payoff_type = scenario.get("payoff_type", "linear")
    payoff_params = scenario.get("payoff_params", {})
    payoff_matrix = create_payoff_matrix(
        scenario["num_agents"], payoff_type=payoff_type, params=payoff_params
    )

    normalization = scenario.get("payoff_normalization", "population")
    if normalization not in ("population", "neighborhood"):
        raise ValueError(
            "payoff_normalization must be 'population' or 'neighborhood', "
            f"got {normalization!r}"
        )

    def payoffs_for_degree(degree):
        """Payoffs by the cooperating share of an agent's own neighbours."""
        return create_payoff_matrix(
            degree + 1, payoff_type=payoff_type, params=payoff_params
        )

    theoretical_scores = _theoretical_scores(scenario["num_agents"], payoff_matrix)

    # Create environment
    interaction_mode = scenario.get("interaction_mode", "neighborhood")
    pairwise_mode = scenario.get("pairwise_mode", "aggregate")
    if pairwise_mode not in ("aggregate", "individual"):
        raise ValueError(
            f"pairwise_mode must be 'aggregate' or 'individual', got {pairwise_mode!r}"
        )
    if interaction_mode == "pairwise" and pairwise_mode == "individual":
        return _individual_games(scenario), theoretical_scores

    agents: List[Agent] = []
    for strategy, count, own in _roster(scenario):
        settings = _agent_settings(scenario, strategy, own)
        agents += [Agent(len(agents) + i, **settings) for i in range(count)]
    env = Environment(
        agents,
        payoff_matrix,
        network_type=scenario["network_type"],
        network_params=scenario.get("network_params", {}),
        logger=logger,
        interaction_mode=interaction_mode,
        R=payoff_params.get("R", 3),
        S=payoff_params.get("S", 0),
        T=payoff_params.get("T", 5),
        P=payoff_params.get("P", 1),
        pairwise_credit=scenario.get("pairwise_credit", "own"),
        neighborhood_update=scenario.get("neighborhood_update", "after_memory"),
        payoffs_for_degree=(
            payoffs_for_degree if normalization == "neighborhood" else None
        ),
        keep_connected=scenario.get("keep_connected", False),
    )
    return env, theoretical_scores


def play_scenario(
    scenario: Dict[str, Any], seed: int, logger: logging.Logger
) -> Tuple[World, List[Dict[str, Any]], Dict[str, float]]:
    """Set a scenario up and play it, reproducibly for a seed.

    Returns:
        The agents' world after play, one entry per round, and theoretical scores.
    """
    random.seed(seed)
    np.random.seed(seed)
    world, theoretical_scores = setup_experiment(scenario, logger)
    return world, play(world, scenario), theoretical_scores


def play(world: World, scenario: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Play the rounds a scenario asks for."""
    if isinstance(world, TruePairwiseSimulationAdapter):
        world.run()
        return world.get_round_results()
    return world.run_simulation(
        scenario["num_rounds"],
        logging_interval=scenario.get("logging_interval", 10),
        use_global_bonus=scenario.get("use_global_bonus", False),
        rewiring_interval=scenario.get("rewiring_interval", 0),
        rewiring_prob=scenario.get("rewiring_prob", 0.0),
    )
