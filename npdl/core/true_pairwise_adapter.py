"""
Adapter to integrate true pairwise mode with the existing simulation framework.

This module provides compatibility between the new true pairwise implementation
and the existing agent/environment infrastructure.
"""

import random
from copy import deepcopy
from typing import Any, Dict, List, Optional

import numpy as np

from .agents import Agent
from .registry import is_learner
from .true_pairwise import (
    TruePairwiseAdaptive,
    TruePairwiseAgent,
    TruePairwiseEnvironment,
    TruePairwiseGTFT,
    TruePairwisePavlov,
    TruePairwiseQLearning,
    TruePairwiseTFT,
)


class TruePairwiseAgentAdapter(TruePairwiseAgent):
    """Lets any agent of the reference engine treat every opponent separately.

    Simple reciprocal rules read the memory of the one opponent. All others, learners
    included, get an independent copy of the agent for each opponent, so what is
    learned about one never leaks into the play against another.
    """

    def __init__(self, base_agent: Agent, memory_length: int = 10):
        super().__init__(base_agent.agent_id, memory_length)
        self.base_agent = base_agent
        self.strategy_type = base_agent.strategy_type
        self.copies: Dict[str, Agent] = {}

        # Map strategy types to behavior
        self.strategy_map = {
            "tit_for_tat": self._tft_behavior,
            "generous_tit_for_tat": self._gtft_behavior,
            "suspicious_tit_for_tat": self._stft_behavior,
            "tit_for_two_tats": self._tf2t_behavior,
            "pavlov": self._pavlov_behavior,
            "always_cooperate": lambda _: "cooperate",
            "always_defect": lambda _: "defect",
            "random": lambda _: np.random.choice(["cooperate", "defect"]),
        }

    def choose_action_for_opponent(self, opponent_id: str, round_num: int) -> str:
        """Choose action based on the wrapped agent's strategy."""
        if self.strategy_type in self.strategy_map:
            memory = self.get_opponent_memory(opponent_id)
            return self.strategy_map[self.strategy_type](memory)
        return self._copy_for(opponent_id).choose_move([])

    def _copy_for(self, opponent_id: str) -> Agent:
        if opponent_id not in self.copies:
            self.copies[opponent_id] = deepcopy(self.base_agent)
        return self.copies[opponent_id]

    @staticmethod
    def _seen(opponent_id: str, move: str) -> Dict[str, Any]:
        """One opponent's move in the form pairwise strategies read."""
        return {
            "opponent_coop_proportion": 1.0 if move == "cooperate" else 0.0,
            "specific_opponent_moves": {opponent_id: move},
        }

    def update_memory(
        self, opponent_id: str, my_move: str, opponent_move: str, reward: float
    ):
        """Update memory for a specific opponent interaction."""
        super().update_memory(opponent_id, my_move, opponent_move, reward)
        if self.strategy_type not in self.strategy_map:
            seen = self._seen(opponent_id, opponent_move)
            self._copy_for(opponent_id).update_memory(my_move, seen, reward)

    def learn(self, opponent_id: str, chosen_action: str, reward: float) -> None:
        """Teach the copy that played this opponent."""
        if is_learner(self.strategy_type):
            copy = self._copy_for(opponent_id)
            share = copy.memory[-1]["neighbor_moves"]["opponent_coop_proportion"]
            copy.update_q_value(
                chosen_action, reward, {"opponent_coop_proportion": share}
            )

    def reset_episode_memory(self, opponent_id: Optional[str] = None):
        """Forget past games but keep what was learned from them."""
        super().reset_episode_memory(opponent_id)
        for other, copy in self.copies.items():
            if opponent_id is None or other == opponent_id:
                copy.memory.clear()
                copy.last_state_representation = None

    @property
    def q_values(self) -> Dict[Any, Dict[str, float]]:
        """Learned values by ``(opponent, situation)``."""
        return {
            (other, state): values
            for other, copy in self.copies.items()
            for state, values in copy.q_values.items()
        }

    def _tft_behavior(self, memory) -> str:
        """Tit-for-Tat behavior."""
        last_move = memory.get_last_move()
        if last_move is None:
            return "cooperate"
        return last_move

    def _gtft_behavior(self, memory) -> str:
        """Generous Tit-for-Tat behavior."""
        last_move = memory.get_last_move()
        if last_move is None:
            return "cooperate"
        if last_move == "defect":
            if np.random.random() < self.base_agent.strategy.generosity:
                return "cooperate"
        return last_move

    def _stft_behavior(self, memory) -> str:
        """Suspicious Tit-for-Tat behavior."""
        last_move = memory.get_last_move()
        if last_move is None:
            return "defect"  # Start with defection
        return last_move

    def _tf2t_behavior(self, memory) -> str:
        """Tit-for-Two-Tats behavior."""
        if len(memory.interaction_history) < 2:
            return "cooperate"

        # Check last two opponent moves
        last_two = [
            memory.interaction_history[-2]["opponent_move"],
            memory.interaction_history[-1]["opponent_move"],
        ]

        # Defect only if opponent defected twice in a row
        if all(move == "defect" for move in last_two):
            return "defect"
        return "cooperate"

    def _pavlov_behavior(self, memory) -> str:
        """Pavlov (Win-Stay/Lose-Shift) behavior."""
        if not memory.interaction_history:
            return "cooperate"

        last_interaction = memory.interaction_history[-1]
        my_last_move = last_interaction["my_move"]
        reward = last_interaction["reward"]

        # Win-stay: If got good reward (3 or 5), repeat move
        # Lose-shift: If got bad reward (0 or 1), switch move
        if reward >= 3:
            return my_last_move
        else:
            return "defect" if my_last_move == "cooperate" else "cooperate"


def create_true_pairwise_agent(agent_config: Dict[str, Any]) -> TruePairwiseAgent:
    """Factory function to create true pairwise agents from configuration."""

    agent_type = agent_config.get("type", "tit_for_tat")
    agent_id = agent_config.get("id")
    if agent_id is None:
        agent_id = f"agent_{random.randint(0, 9999)}"

    # Direct true pairwise implementations
    if agent_type == "true_pairwise_tft":
        return TruePairwiseTFT(
            agent_id,
            nice=agent_config.get("nice", True),
            forgiving_probability=agent_config.get("forgiving_probability", 0.0),
        )
    elif agent_type == "true_pairwise_gtft":
        return TruePairwiseGTFT(
            agent_id, generosity=agent_config.get("generosity", 0.1)
        )
    elif agent_type == "true_pairwise_pavlov":
        return TruePairwisePavlov(agent_id)
    elif agent_type == "true_pairwise_q_learning":
        return TruePairwiseQLearning(
            agent_id,
            learning_rate=agent_config.get("learning_rate", 0.1),
            discount_factor=agent_config.get("discount_factor", 0.95),
            epsilon=agent_config.get("epsilon", 0.1),
            state_type=agent_config.get("state_representation", "memory_enhanced"),
        )
    elif agent_type == "true_pairwise_adaptive":
        return TruePairwiseAdaptive(
            agent_id, assessment_period=agent_config.get("assessment_period", 10)
        )
    else:
        # Create wrapper for existing agent types
        base_config = agent_config.copy()
        base_config.pop("type", None)  # Remove 'type' as it's not an Agent parameter
        base_config.pop("id", None)  # Remove 'id' as we pass it separately

        base_agent = Agent(agent_id=agent_id, strategy=agent_type, **base_config)

        return TruePairwiseAgentAdapter(base_agent, memory_length=10)


class TruePairwiseSimulationAdapter:
    """Adapter to run true pairwise simulations with existing infrastructure."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.agents = []
        self.environment = None
        self.results = None

    def setup(self):
        """Set up the simulation from configuration."""
        # Create agents
        for agent_config in self.config["agents"]:
            agent = create_true_pairwise_agent(agent_config)
            self.agents.append(agent)

        # Create environment
        self.environment = TruePairwiseEnvironment(
            agents=self.agents,
            episodes=self.config.get("episodes", 1),
            rounds_per_episode=self.config.get("rounds", 100),
            noise_level=self.config.get("noise_level", 0.0),
            reset_between_episodes=self.config.get("reset_between_episodes", True),
            payoffs=self.config.get("payoffs", (3, 0, 5, 1)),
        )

    def run(self) -> Dict[str, Any]:
        """Run the simulation and return results."""
        if not self.environment:
            self.setup()

        self.results = self.environment.run_simulation()
        return self.results

    def get_results_for_analysis(self) -> Dict[str, Any]:
        """Convert results to format expected by existing analysis tools."""
        if not self.results:
            raise ValueError("No results available. Run simulation first.")

        # Convert to expected format
        converted_results = {
            "agents": {},
            "rounds": [],
            "network": {"type": "fully_connected", "interaction_mode": "true_pairwise"},
        }

        # Agent data
        for agent_id, stats in self.results["final_statistics"].items():
            if agent_id != "global":
                converted_results["agents"][agent_id] = {
                    "total_score": stats["total_score"],
                    "cooperation_rate": stats["overall_cooperation_rate"],
                    "strategy_type": (self.environment.agents[agent_id].strategy_type),
                    "opponent_relationships": stats["opponent_relationships"],
                }

        # Round data
        for round_data in self.results["round_data"]:
            converted_results["rounds"].append(
                {
                    "round": round_data["round"],
                    "episode": round_data["episode"],
                    "cooperation_rate": round_data["cooperation_rate"],
                    "total_payoff": round_data["total_payoff"],
                }
            )

        return converted_results

    def get_round_results(self) -> List[Dict[str, Any]]:
        """Rounds in the form of :meth:`Environment.run_simulation`.

        An agent makes one move per opponent here, so moves and payoffs are keyed by
        ``(agent, opponent)`` instead of ``agent``. Rounds count on over episodes.
        """
        if not self.results:
            raise ValueError("No results available. Run simulation first.")
        rounds: List[Dict[str, Any]] = []
        for episode in self.results["episodes"]:
            now = None
            for game in episode["results"]:
                if game["round"] != now:
                    now = game["round"]
                    rounds.append({"round": len(rounds), "moves": {}, "payoffs": {}})
                one, two = game["agent1_id"], game["agent2_id"]
                rounds[-1]["moves"][one, two] = game["action1"]
                rounds[-1]["moves"][two, one] = game["action2"]
                rounds[-1]["payoffs"][one, two] = game["payoff1"]
                rounds[-1]["payoffs"][two, one] = game["payoff2"]
        return rounds

    def export_network_structure(self) -> Dict[str, Any]:
        """Describe who meets whom: everyone meets everyone."""
        ids = [agent.agent_id for agent in self.agents]
        return {
            "nodes": ids,
            "edges": [[a, b] for i, a in enumerate(ids) for b in ids[i + 1 :]],
            "network_type": "fully_connected",
            "network_params": {},
        }

    def export_to_csv(self, filepath: str):
        """Export results to CSV format."""
        import pandas as pd

        if not self.results:
            raise ValueError("No results available. Run simulation first.")

        # Create dataframes
        agent_df = pd.DataFrame.from_dict(
            self.results["final_statistics"], orient="index"
        ).drop("global")

        round_df = pd.DataFrame(self.results["round_data"])

        # Save to CSV
        agent_df.to_csv(f"{filepath}_agents.csv")
        round_df.to_csv(f"{filepath}_rounds.csv")

        # Save detailed interaction data
        interactions = []
        for episode_data in self.results["episodes"]:
            for interaction in episode_data["results"]:
                interactions.append(interaction)

        interaction_df = pd.DataFrame(interactions)
        interaction_df.to_csv(f"{filepath}_interactions.csv")

        print(f"Results exported to {filepath}_*.csv")
