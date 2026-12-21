"""Strategies that follow a fixed rule, and the base class of all strategies.

Those that learn are in :mod:`npdl.core.learners`. Every strategy is listed, with the
settings it takes, in :mod:`npdl.core.registry`.
"""

import random
from typing import TYPE_CHECKING, Dict

if TYPE_CHECKING:
    from npdl.core.agents import Agent


class Strategy:
    """Base Strategy class that all specific strategies inherit from."""

    def choose_move(self, agent, neighbors):
        """Choose the next move for the agent.

        Args:
            agent: The agent making the decision
            neighbors: List of neighbor agent IDs

        Returns:
            String: "cooperate" or "defect"
        """

        raise NotImplementedError("Subclasses must implement choose_move")

    def update(
        self, agent: "Agent", action: str, reward: float, neighbor_moves: Dict[int, str]
    ) -> None:
        """Update the agent's Q-values based on the received reward.

        Implements the Q-learning update rule with dynamic learning rate adjustment
        based on the cooperation levels of neighbors.

        Args:
            agent: The agent that performed the action
            action: The action that was taken ("cooperate" or "defect")
            reward: The reward received
            neighbor_moves: Dictionary mapping neighbor IDs to their moves
        """

        pass  # Default implementation does nothing


class RandomStrategy(Strategy):
    """Choose moves uniformly at random, ignoring history and neighbors."""

    def choose_move(self, agent, neighbors):
        """Return a uniformly random move."""
        return random.choice(["cooperate", "defect"])


class AlwaysCooperateStrategy(Strategy):
    """Always cooperate, regardless of history or neighbors."""

    def choose_move(self, agent, neighbors):
        """Return "cooperate" unconditionally."""
        return "cooperate"


class AlwaysDefectStrategy(Strategy):
    """Always defect, regardless of history or neighbors."""

    def choose_move(self, agent, neighbors):
        """Return "defect" unconditionally."""
        return "defect"


class TitForTatStrategy(Strategy):
    """Ecosystem-aware Tit-for-Tat: cooperate when enough neighbors cooperated."""

    def __init__(self, cooperation_threshold: float = 0.5):
        """Initialize TitForTat strategy.

        Args:
            cooperation_threshold: Minimum proportion of neighbors that must cooperate
                                 for this agent to cooperate (default: 0.5)
        """
        self.cooperation_threshold = cooperation_threshold

    def choose_move(self, agent, neighbors):  # neighbors arg kept for API consistency
        """Choose the move for a TitForTat agent.

        In pairwise mode with specific moves: defects if ANY specific opponent defected.
        In pairwise mode with aggregate: cooperates based on cooperation proportion.
        In neighborhood mode: cooperates based on proportion of neighbors who cooperated.

        The key improvement is that in neighborhood mode, TFT now considers the
        cooperation proportion of ALL connected neighbors, not just a random one.
        This makes it properly respond to the ecosystem's cooperation level.
        """
        if not agent.memory:
            return "cooperate"

        last_round_info = agent.memory[-1]
        interaction_context = last_round_info.get("neighbor_moves", {})

        # CASE 1: Pairwise mode with specific opponent moves
        if (
            isinstance(interaction_context, dict)
            and "specific_opponent_moves" in interaction_context
        ):
            specific_moves = interaction_context["specific_opponent_moves"]
            if not specific_moves:  # No opponents played against this agent
                return "cooperate"
            # True TFT: defect if ANY specific opponent defected
            if "defect" in specific_moves.values():
                return "defect"
            return "cooperate"  # All specific opponents cooperated

        # CASE 2: Pairwise mode fallback or general aggregate
        elif (
            isinstance(interaction_context, dict)
            and "opponent_coop_proportion" in interaction_context
        ):
            coop_proportion = interaction_context["opponent_coop_proportion"]
            # Use the threshold for decision
            return (
                "cooperate"
                if coop_proportion >= self.cooperation_threshold
                else "defect"
            )

        # CASE 3: Standard neighborhood mode - IMPROVED!
        elif isinstance(interaction_context, dict) and interaction_context:
            # Calculate cooperation proportion among connected neighbors
            neighbor_moves = list(interaction_context.values())
            if not neighbor_moves:
                return "cooperate"

            cooperation_count = neighbor_moves.count("cooperate")
            cooperation_proportion = cooperation_count / len(neighbor_moves)

            # Cooperate if the proportion of cooperating neighbors meets the threshold
            return (
                "cooperate"
                if cooperation_proportion >= self.cooperation_threshold
                else "defect"
            )

        return "cooperate"


class ProportionalTitForTatStrategy(Strategy):
    """Cooperate with probability equal to the observed cooperation proportion."""

    def __init__(self):
        """Proportional TFT: cooperates with probability equal to cooperation proportion."""
        pass

    def choose_move(self, agent, neighbors):
        """Choose move based on proportion of neighbors who cooperated.

        This matches the pTFT behavior from the 3-person experiment:
        - First round: cooperate
        - Subsequent rounds: cooperate with probability = cooperation proportion
        """
        if not agent.memory:
            return "cooperate"

        last_round_info = agent.memory[-1]
        interaction_context = last_round_info.get("neighbor_moves", {})

        # CASE 1: Pairwise mode with specific opponent moves
        if (
            isinstance(interaction_context, dict)
            and "specific_opponent_moves" in interaction_context
        ):
            specific_moves = interaction_context["specific_opponent_moves"]
            if not specific_moves:
                return "cooperate"
            cooperation_count = list(specific_moves.values()).count("cooperate")
            cooperation_proportion = cooperation_count / len(specific_moves)
            return "cooperate" if random.random() < cooperation_proportion else "defect"

        # CASE 2: Pairwise mode with aggregate proportion
        elif (
            isinstance(interaction_context, dict)
            and "opponent_coop_proportion" in interaction_context
        ):
            coop_proportion = interaction_context["opponent_coop_proportion"]
            return "cooperate" if random.random() < coop_proportion else "defect"

        # CASE 3: Standard neighborhood mode
        elif isinstance(interaction_context, dict) and interaction_context:
            neighbor_moves = list(interaction_context.values())
            if not neighbor_moves:
                return "cooperate"
            cooperation_count = neighbor_moves.count("cooperate")
            cooperation_proportion = cooperation_count / len(neighbor_moves)
            return "cooperate" if random.random() < cooperation_proportion else "defect"

        return "cooperate"


class GenerousTitForTatStrategy(Strategy):
    """Forgiving Tit-for-Tat: retaliates probabilistically, otherwise cooperates."""

    def __init__(self, generosity=0.1):
        self.generosity = generosity

    def choose_move(self, agent, neighbors):
        """Cooperate unless a defection is observed, then forgive with generosity probability."""
        if not agent.memory:
            return "cooperate"

        last_round_info = agent.memory[-1]
        interaction_context = last_round_info.get("neighbor_moves", {})

        any_defected_flag = False
        # CASE 1: Pairwise mode with specific opponent moves
        if (
            isinstance(interaction_context, dict)
            and "specific_opponent_moves" in interaction_context
        ):
            specific_moves = interaction_context["specific_opponent_moves"]
            if not specific_moves:
                return "cooperate"
            if "defect" in specific_moves.values():
                any_defected_flag = True

        # CASE 2: Pairwise mode fallback or general aggregate
        elif (
            isinstance(interaction_context, dict)
            and "opponent_coop_proportion" in interaction_context
        ):
            coop_proportion = interaction_context["opponent_coop_proportion"]
            if coop_proportion < 0.99:  # If not all cooperated
                any_defected_flag = True

        # CASE 3: Standard neighborhood mode
        elif isinstance(interaction_context, dict) and interaction_context:
            # GTFT traditionally reacts to a single opponent's move. Here, if any neighbor defects.
            if "defect" in interaction_context.values():
                any_defected_flag = True
        else:  # No context or empty context
            return "cooperate"

        if any_defected_flag:
            return "cooperate" if random.random() < self.generosity else "defect"
        return "cooperate"


class SuspiciousTitForTatStrategy(Strategy):
    """Suspicious Tit-for-Tat: defects on the first move, then mimics."""

    def choose_move(self, agent, neighbors):
        """Defect first; thereafter copy a neighbor's previous move."""
        if not agent.memory:
            return "defect"  # Start with defection

        last_round_info = agent.memory[-1]
        interaction_context = last_round_info.get("neighbor_moves", {})

        # CASE 1: Pairwise mode with specific opponent moves
        if (
            isinstance(interaction_context, dict)
            and "specific_opponent_moves" in interaction_context
        ):
            specific_moves = interaction_context["specific_opponent_moves"]
            if not specific_moves:
                return "defect"  # No opponents, maintain suspicion
            if "defect" in specific_moves.values():
                return "defect"
            return "cooperate"

        # CASE 2: Pairwise mode fallback or general aggregate
        elif (
            isinstance(interaction_context, dict)
            and "opponent_coop_proportion" in interaction_context
        ):
            coop_proportion = interaction_context["opponent_coop_proportion"]
            return "cooperate" if coop_proportion >= 0.99 else "defect"

        # CASE 3: Standard neighborhood mode
        elif isinstance(interaction_context, dict) and interaction_context:
            # Similar to TFT, but after the initial defection.
            random_neighbor_id = random.choice(list(interaction_context.keys()))
            return interaction_context.get(random_neighbor_id, "defect")

        return "defect"


class TitForTwoTatsStrategy(Strategy):
    """Tit-for-Two-Tats: defects only after two consecutive defections."""

    def choose_move(self, agent, neighbors):
        """Cooperate unless an opponent defected in both of the last two rounds."""
        if len(agent.memory) < 2:
            return "cooperate"

        last_round_info = agent.memory[-1]
        prev_round_info = agent.memory[-2]

        last_interaction_context = last_round_info.get("neighbor_moves", {})
        prev_interaction_context = prev_round_info.get("neighbor_moves", {})

        # CASE 1: Pairwise mode with specific opponent moves
        if (
            isinstance(last_interaction_context, dict)
            and "specific_opponent_moves" in last_interaction_context
            and isinstance(prev_interaction_context, dict)
            and "specific_opponent_moves" in prev_interaction_context
        ):

            last_specific = last_interaction_context["specific_opponent_moves"]
            prev_specific = prev_interaction_context["specific_opponent_moves"]

            if not last_specific or not prev_specific:
                return "cooperate"

            # Defect if ANY opponent defected against this agent in both of the last two rounds
            # This requires checking common opponents if the set of opponents can change.
            # Assuming for simplicity that the set of opponents is relatively stable or we react to any such pattern.
            common_opponents = set(last_specific.keys()) & set(prev_specific.keys())
            if (
                not common_opponents
            ):  # No common opponents from last two rounds with specific data
                # Fallback: if *overall average* cooperation was low twice, defect.
                # This is a weaker heuristic for TF2T in pairwise if opponent sets change rapidly.
                last_coop_prop = last_interaction_context.get(
                    "opponent_coop_proportion", 1.0
                )
                prev_coop_prop = prev_interaction_context.get(
                    "opponent_coop_proportion", 1.0
                )
                if (
                    last_coop_prop < 0.5 and prev_coop_prop < 0.5
                ):  # Heuristic: majority defected twice
                    return "defect"
                return "cooperate"

            for opp_id in common_opponents:
                if (
                    last_specific.get(opp_id) == "defect"
                    and prev_specific.get(opp_id) == "defect"
                ):
                    return "defect"
            return "cooperate"

        # CASE 2: Pairwise mode fallback or general aggregate
        elif (
            isinstance(last_interaction_context, dict)
            and "opponent_coop_proportion" in last_interaction_context
            and isinstance(prev_interaction_context, dict)
            and "opponent_coop_proportion" in prev_interaction_context
        ):

            last_coop_prop = last_interaction_context["opponent_coop_proportion"]
            prev_coop_prop = prev_interaction_context["opponent_coop_proportion"]
            # Defect if aggregate cooperation was low (<0.5 implies more than half defected) in both previous rounds
            if last_coop_prop < 0.5 and prev_coop_prop < 0.5:
                return "defect"
            return "cooperate"

        # CASE 3: Standard neighborhood mode
        elif (
            isinstance(last_interaction_context, dict)
            and last_interaction_context
            and isinstance(prev_interaction_context, dict)
            and prev_interaction_context
        ):

            common_neighbors = list(
                set(last_interaction_context.keys())
                & set(prev_interaction_context.keys())
            )
            if not common_neighbors:
                return "cooperate"

            # TF2T traditionally reacts to a *single* opponent it's tracking.
            # In N-IPD, it's often simplified to react to a random common neighbor.
            random_neighbor_id = random.choice(common_neighbors)
            last_opponent_move = last_interaction_context.get(
                random_neighbor_id, "cooperate"
            )
            prev_opponent_move = prev_interaction_context.get(
                random_neighbor_id, "cooperate"
            )

            if last_opponent_move == "defect" and prev_opponent_move == "defect":
                return "defect"
            return "cooperate"

        return "cooperate"


class PavlovStrategy(Strategy):
    """Win-stay, lose-shift: repeat successful moves, change failing ones."""

    def __init__(self, initial_move="cooperate"):
        self.initial_move = initial_move

    def choose_move(self, agent, neighbors):
        """Keep the last move after good rewards, switch after poor ones."""
        if not agent.memory:
            return self.initial_move

        last_round_info = agent.memory[-1]
        last_move = last_round_info["my_move"]
        last_reward = last_round_info["reward"]

        # Handle pairwise case where reward might be different scale
        # In pairwise mode, the reward might be averaged across multiple opponents
        interaction_context = last_round_info.get("neighbor_moves", {})
        if (
            isinstance(interaction_context, dict)
            and "opponent_coop_proportion" in interaction_context
        ):
            # Adjust threshold - if average reward is better than P, keep move
            # This should work with typical PD values (e.g., R=3, S=0, T=5, P=1)
            if last_reward > 1.5:  # Above midpoint between P(1) and R(3)
                return last_move  # Keep the same move
            else:
                return "defect" if last_move == "cooperate" else "cooperate"  # Switch

        # Standard win-stay, lose-shift for neighborhood mode
        if last_reward >= 3:  # High reward threshold
            return last_move  # Keep the same move
        else:
            return "defect" if last_move == "cooperate" else "cooperate"  # Switch


class RandomProbStrategy(Strategy):
    """Cooperate with a fixed independent probability each round."""

    def __init__(self, prob_coop=0.5):
        self.prob_coop = prob_coop

    def choose_move(self, agent, neighbors):
        """Cooperate with fixed probability prob_coop."""
        return "cooperate" if random.random() < self.prob_coop else "defect"
