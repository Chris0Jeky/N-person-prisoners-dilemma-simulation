"""The agent of the reference engine: a strategy with a memory and a score."""

from collections import deque
from typing import List

from npdl.core.learners import (  # noqa: F401  (kept importable from here)
    AdaptiveQLearningStrategy,
    HystereticQLearningStrategy,
    LRAQLearningStrategy,
    QLearningStrategy,
    UCB1QLearningStrategy,
    WolfPHCStrategy,
)
from npdl.core.registry import DEFAULTS, create_strategy, find_strategy, is_learner
from npdl.core.strategies import (  # noqa: F401  (kept importable from here)
    AlwaysCooperateStrategy,
    AlwaysDefectStrategy,
    GenerousTitForTatStrategy,
    PavlovStrategy,
    ProportionalTitForTatStrategy,
    RandomProbStrategy,
    RandomStrategy,
    Strategy,
    SuspiciousTitForTatStrategy,
    TitForTatStrategy,
    TitForTwoTatsStrategy,
)


class Agent:
    """An autonomous player with a strategy, memory, and score."""

    def __init__(
        self,
        agent_id,
        strategy="random",
        memory_length=10,
        *,
        q_init_type="zero",
        max_possible_payoff=5.0,
        **settings,
    ):
        """Create an agent.

        Args:
            agent_id: Identifier, unique within an environment.
            strategy: Name of a registered strategy.
            memory_length: Rounds the agent remembers.
            q_init_type: Starting values of a learner: "zero", "optimistic" or
                "random".
            max_possible_payoff: Scale of optimistic and random starting values.
            **settings: Settings of the strategy, by default those in
                ``npdl.core.registry.DEFAULTS``. Settings that belong to other
                strategies are ignored, so a mixed group can share one set.
        """
        entry = find_strategy(strategy)
        unknown = set(settings) - set(DEFAULTS) - set(entry.settings)
        if unknown:
            raise TypeError(f"{strategy} has no setting {sorted(unknown)}")
        given = {**DEFAULTS, **settings}
        self.agent_id = agent_id
        self.strategy_type = strategy
        self.q_init_type = q_init_type
        self.max_possible_payoff = max_possible_payoff
        self.strategy = create_strategy(
            strategy, **{name: given[name] for name in entry.settings if name in given}
        )

        # Initialize agent state
        self.score = 0
        self.memory = deque(maxlen=memory_length)  # Use deque with max length
        self.q_values = {}  # Change to empty dict to support state-based Q-values
        self.last_state_representation = None  # Track state for Q-learning

    def choose_move(self, neighbors: List[int]) -> str:
        """Choose "cooperate" or "defect", given the ids of the neighbours."""
        return self.strategy.choose_move(self, neighbors)

    def update_q_value(self, action, reward, next_state_actions):
        """Update Q-values if the agent uses Q-learning."""
        if is_learner(self.strategy_type):
            self.strategy.update(self, action, reward, next_state_actions)

    def update_memory(self, my_move, neighbor_moves, reward):
        """Update the agent's memory with the result of the last round."""
        self.memory.append(
            {
                "my_move": my_move,
                "neighbor_moves": neighbor_moves,
                "reward": reward,
            }
        )

    def reset(self):
        """Reset the agent's state for a new simulation."""
        self.score = 0
        self.memory.clear()
        self.q_values = {}
        self.last_state_representation = None
