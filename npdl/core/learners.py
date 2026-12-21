"""Strategies that learn from every round: the Q-learning family."""

import math
import random
from typing import TYPE_CHECKING, Hashable

from npdl.core.strategies import Strategy

if TYPE_CHECKING:
    from npdl.core.agents import Agent


class QLearningStrategy(Strategy):
    """Standard Q-learning with epsilon-greedy exploration."""

    def __init__(
        self, learning_rate=0.1, discount_factor=0.9, epsilon=0.1, state_type="basic"
    ):
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.state_type = state_type

    def _get_current_state(self, agent: "Agent") -> Hashable:
        """Get the current state representation for Q-learning.
        Handles both neighborhood and pairwise (aggregate) interaction context.
        """
        if not agent.memory:
            return "initial"

        last_round_info = agent.memory[-1]
        # Use a consistent key for the interaction context
        interaction_context = last_round_info.get("neighbor_moves", {})

        if self.state_type == "basic":
            return "standard"

        # Check for pairwise mode aggregate information first
        if (
            isinstance(interaction_context, dict)
            and "opponent_coop_proportion" in interaction_context
        ):
            coop_proportion = interaction_context["opponent_coop_proportion"]

            # PAIRWISE STATE LOGIC
            if self.state_type == "proportion":
                return (round(coop_proportion, 2),)  # Round for fewer states
            elif self.state_type == "proportion_discretized":
                # Discretize cooperation proportion into bins
                if coop_proportion <= 0.2:
                    state_feature = 0.2
                elif coop_proportion <= 0.4:
                    state_feature = 0.4
                elif coop_proportion <= 0.6:
                    state_feature = 0.6
                elif coop_proportion <= 0.8:
                    state_feature = 0.8
                else:
                    state_feature = 1.0
                return (state_feature,)
            elif self.state_type == "memory_enhanced":
                own_last_move = agent.memory[-1]["my_move"]
                # Default previous move to current if memory is short
                own_prev_move = (
                    agent.memory[-2]["my_move"]
                    if len(agent.memory) >= 2
                    else own_last_move
                )
                own_last_bin = 1 if own_last_move == "cooperate" else 0
                own_prev_bin = 1 if own_prev_move == "cooperate" else 0

                opponent_state_bin = 0  # Low
                if coop_proportion > 0.67:
                    opponent_state_bin = 2  # High
                elif coop_proportion > 0.33:
                    opponent_state_bin = 1  # Med
                return (own_last_bin, own_prev_bin, opponent_state_bin)
            elif (
                self.state_type == "count"
            ):  # For pairwise, this is a discretized proportion
                num_bins = (
                    agent.memory.maxlen if agent.memory.maxlen else 10
                )  # Or a fixed reasonable number like 5 or 10
                discretized_count = int(
                    round(coop_proportion * (num_bins - 1))
                )  # Bins 0 to N-1
                return (discretized_count,)
            elif self.state_type == "threshold":
                return (coop_proportion > 0.5,)
            else:  # Fallback for unhandled pairwise state type
                return ("pairwise_agg", round(coop_proportion, 1))  # Simple tuple

        # NEIGHBORHOOD STATE LOGIC
        elif (
            isinstance(interaction_context, dict) and interaction_context
        ):  # Standard neighborhood dict
            num_neighbors = len(interaction_context)
            if num_neighbors == 0:
                return "no_neighbors"  # Should be caught by empty interaction_context earlier

            num_cooperating_neighbors = list(interaction_context.values()).count(
                "cooperate"
            )
            coop_proportion = num_cooperating_neighbors / num_neighbors

            if self.state_type == "proportion":
                return (round(coop_proportion, 2),)
            elif self.state_type == "proportion_discretized":
                # Discretize the proportion into bins (5 bins)
                if coop_proportion <= 0.2:
                    state_feature = 0.2
                elif coop_proportion <= 0.4:
                    state_feature = 0.4
                elif coop_proportion <= 0.6:
                    state_feature = 0.6
                elif coop_proportion <= 0.8:
                    state_feature = 0.8
                else:
                    state_feature = 1.0
                return (state_feature,)
            elif self.state_type == "memory_enhanced":
                own_last_move = agent.memory[-1]["my_move"]
                own_prev_move = (
                    agent.memory[-2]["my_move"]
                    if len(agent.memory) >= 2
                    else own_last_move
                )
                own_last_bin = 1 if own_last_move == "cooperate" else 0
                own_prev_bin = 1 if own_prev_move == "cooperate" else 0

                neighbor_state_bin = 0  # Low
                if coop_proportion > 0.67:
                    neighbor_state_bin = 2  # High
                elif coop_proportion > 0.33:
                    neighbor_state_bin = 1  # Med
                return (own_last_bin, own_prev_bin, neighbor_state_bin)
            elif self.state_type == "count":
                return (num_cooperating_neighbors,)
            elif self.state_type == "threshold":
                return (coop_proportion > 0.5,)
            else:  # Fallback for unhandled neighborhood state type
                return "standard_neighborhood"

        return "unknown_context_fallback"  # Fallback if interaction_context is not recognized

    def _initialize_q_values_for_state(self, agent: "Agent", state: Hashable) -> None:
        """Initialize Q-values for a new state based on the agent's initialization type.

        Creates initial Q-values for a previously unseen state, using different
        initialization strategies (zero, optimistic, or random) as specified by
        the agent's q_init_type parameter.

        Args:
            agent: The agent whose Q-values are being initialized
            state: The state for which to initialize Q-values
        """

        if agent.q_init_type == "optimistic":
            init_val = agent.max_possible_payoff
        elif agent.q_init_type == "random":
            init_val = random.uniform(-0.1, 0.1)
        else:  # Default to zero initialization
            init_val = 0.0
        agent.q_values[state] = {"cooperate": init_val, "defect": init_val}

    def _ensure_state_exists(self, agent, state):
        """Checks if state exists in the Q-table and initializes if not."""
        if state not in agent.q_values:
            self._initialize_q_values_for_state(agent, state)

    def choose_move(self, agent, neighbors):
        """Select a move epsilon-greedily from current Q-values."""
        # Get current state
        current_state = self._get_current_state(agent)
        agent.last_state_representation = current_state

        self._ensure_state_exists(agent, current_state)

        # Exploration (epsilon-greedy)
        if random.random() < self.epsilon:
            return random.choice(["cooperate", "defect"])

        # Exploitation - choose action with highest Q-value
        if (
            agent.q_values[current_state]["cooperate"]
            >= agent.q_values[current_state]["defect"]
        ):
            return "cooperate"
        else:
            return "defect"

    def update(self, agent, action, reward, interaction_context_for_next_state):
        """Update Q-values based on the Q-learning formula.

        Args:
            agent: The agent whose Q-values are being updated
            action: The action that was taken
            reward: The reward received
            interaction_context_for_next_state: The interaction context from this round's outcomes

        Note: The 'next_state' is determined based on the *newest* entry in memory,
        which reflects the outcome of 'action' taken in 'state_executed'.
        """
        state_executed = agent.last_state_representation
        if state_executed is None:
            return

        # The 'next_state' is determined based on the *newest* entry in memory,
        # which reflects the outcome of 'action' taken in 'state_executed'.
        next_state = self._get_current_state(
            agent
        )  # This correctly uses the latest memory
        self._ensure_state_exists(agent, next_state)

        best_next_q = max(agent.q_values[next_state].values())
        current_q = agent.q_values[state_executed][action]

        # Standard Q-update rule
        agent.q_values[state_executed][action] = (
            1 - self.learning_rate
        ) * current_q + self.learning_rate * (
            reward + self.discount_factor * best_next_q
        )


class AdaptiveQLearningStrategy(QLearningStrategy):
    """Q-learning with adaptive exploration decay."""

    def __init__(
        self,
        learning_rate=0.1,
        discount_factor=0.9,
        epsilon=0.9,
        min_epsilon=0.01,
        decay_rate=0.99,
        state_type="basic",
    ):
        super().__init__(learning_rate, discount_factor, epsilon, state_type)
        self.min_epsilon = min_epsilon
        self.decay_rate = decay_rate

    def update(self, agent, action, reward, neighbor_moves):
        """Decay exploration after each update, floored at min_epsilon."""
        super().update(agent, action, reward, neighbor_moves)

        # Decay epsilon over time
        self.epsilon = max(self.min_epsilon, self.epsilon * self.decay_rate)


class LRAQLearningStrategy(QLearningStrategy):
    """Learning Rate Adjusting Q-Learning Strategy.

    This strategy dynamically adjusts its learning rate based on the cooperation
    levels of neighbors. It increases the learning rate after cooperative outcomes
    to reinforce successful cooperation patterns, and decreases it after defection
    to slow down learning from potentially suboptimal interactions.

    This approach helps overcome the tendency of standard Q-learning to converge
    to defection in social dilemma games by giving more weight to cooperative
    experiences.
    """

    def __init__(
        self,
        learning_rate=0.1,
        discount_factor=0.9,
        epsilon=0.1,
        increase_rate=0.1,
        decrease_rate=0.05,
        state_type="proportion_discretized",
    ):
        super().__init__(learning_rate, discount_factor, epsilon, state_type)
        self.increase_rate = increase_rate  # For cooperation
        self.decrease_rate = decrease_rate  # For defection
        self.base_learning_rate = learning_rate
        self.min_learning_rate = 0.01
        self.max_learning_rate = 0.9

    def update(self, agent, action, reward, neighbor_moves):
        """Nudge the learning rate toward cooperative experiences."""
        # Handle both pairwise and neighborhood modes
        if (
            isinstance(neighbor_moves, dict)
            and "opponent_coop_proportion" in neighbor_moves
        ):
            # Pairwise mode - neighbor_moves contains opponent_coop_proportion
            coop_proportion = neighbor_moves["opponent_coop_proportion"]
            coop_neighbors = coop_proportion  # Using the proportion directly
            total_neighbors = 1  # In proportional terms
        else:
            # Standard neighborhood mode
            coop_neighbors = list(neighbor_moves.values()).count("cooperate")
            total_neighbors = len(neighbor_moves) if neighbor_moves else 1
            coop_proportion = (
                coop_neighbors / total_neighbors if total_neighbors > 0 else 0
            )

        # Adjust learning rate based on cooperation level and agent's own action
        if action == "cooperate" and coop_proportion > 0.5:
            # Cooperating with cooperators - increase learning rate
            self.learning_rate = min(
                self.max_learning_rate, self.learning_rate + self.increase_rate
            )
        elif action == "defect" and coop_proportion > 0.5:
            # Defecting against cooperators - decrease learning rate
            self.learning_rate = max(
                self.min_learning_rate, self.learning_rate - self.decrease_rate
            )

        # Use the adjusted learning rate for the standard Q-update
        super().update(agent, action, reward, neighbor_moves)

        # Slowly return to base rate when not adjusted (regression to mean)
        if self.learning_rate > self.base_learning_rate:
            self.learning_rate = max(self.base_learning_rate, self.learning_rate - 0.01)
        elif self.learning_rate < self.base_learning_rate:
            self.learning_rate = min(self.base_learning_rate, self.learning_rate + 0.01)


class HystereticQLearningStrategy(QLearningStrategy):
    """Hysteretic Q-Learning Strategy for resilient cooperation.

    This strategy uses different learning rates for positive and negative experiences.
    Positive updates (when the target Q-value is higher than current) use the
    optimistic learning rate, while negative updates use the slower pessimistic
    rate. This creates an optimistic agent that is more resistant to occasional
    defections.

    Hysteretic Q-learning helps maintain cooperation in unstable, non-stationary
    environments by being slower to learn negative outcomes.
    """

    def __init__(
        self,
        learning_rate=0.1,
        discount_factor=0.9,
        epsilon=0.1,
        beta=0.01,
        optimistic_learning_rate=None,
        pessimistic_learning_rate=None,
        state_type="proportion_discretized",
    ):
        super().__init__(learning_rate, discount_factor, epsilon, state_type)
        if optimistic_learning_rate is None:
            optimistic_learning_rate = learning_rate
        if pessimistic_learning_rate is None:
            pessimistic_learning_rate = beta
        self.optimistic_learning_rate = optimistic_learning_rate
        self.pessimistic_learning_rate = pessimistic_learning_rate
        # Legacy alias for the pessimistic (negative-experience) rate.
        self.beta = pessimistic_learning_rate

    def update(self, agent, action, reward, neighbor_moves):
        """Update Q-values asymmetrically: fast for gains, slow for losses."""
        # Get the state representation that was used for the action
        state_executed = agent.last_state_representation
        if state_executed is None:
            return

        # Calculate the next state
        next_state = self._get_current_state(agent)

        # Ensure next state exists in Q-table
        if next_state not in agent.q_values:
            agent.q_values[next_state] = {"cooperate": 0.0, "defect": 0.0}

        # Calculate the target Q-value
        best_next_q = max(agent.q_values[next_state].values())
        target = reward + self.discount_factor * best_next_q
        current = agent.q_values[state_executed][action]

        # Use different learning rates for positive and negative updates
        if target > current:  # Positive experience
            agent.q_values[state_executed][action] = (
                1 - self.optimistic_learning_rate
            ) * current + self.optimistic_learning_rate * target
        else:  # Negative experience - learn more slowly
            agent.q_values[state_executed][action] = (
                1 - self.pessimistic_learning_rate
            ) * current + self.pessimistic_learning_rate * target


class WolfPHCStrategy(QLearningStrategy):
    """Win or Learn Fast Policy Hill-Climbing Strategy.

    This strategy keeps an explicit stochastic policy per state and hill-climbs
    it toward the greedy action. The climbing step depends on whether the agent
    is "winning" (current policy beats its historical average policy) or
    "losing": it learns quickly when performing worse than average and
    cautiously when doing better than average.

    WoLF-PHC helps achieve convergence in multi-agent settings by dynamically
    balancing between exploration and exploitation, improving stability in
    non-stationary environments.
    """

    def __init__(
        self,
        learning_rate=0.1,
        discount_factor=0.9,
        epsilon=0.1,
        alpha_win=0.05,
        alpha_lose=0.2,
        alpha_avg=0.01,
        win_learning_rate=None,
        lose_learning_rate=None,
        min_policy_prob=0.05,
        state_type="proportion_discretized",
    ):
        super().__init__(learning_rate, discount_factor, epsilon, state_type)
        if win_learning_rate is not None:
            alpha_win = win_learning_rate
        if lose_learning_rate is not None:
            alpha_lose = lose_learning_rate
        self.alpha_win = alpha_win
        self.alpha_lose = alpha_lose
        self.win_learning_rate = alpha_win
        self.lose_learning_rate = alpha_lose
        self.alpha_avg = alpha_avg
        self.min_policy_prob = min_policy_prob
        self.average_payoff = 0.0
        self.policy = {}  # {state: {'cooperate': prob, 'defect': prob}}
        self.policy_counts = {}  # {state: {'cooperate': count, 'defect': count}}
        self.average_policy = {}  # {state: {'cooperate': prob, 'defect': prob}}

    def _update_average_policy(self, state: Hashable) -> None:
        """Update the average policy for a given state.

        Tracks the average policy (probability distribution over actions)
        for a state over time. This is used to determine whether the agent
        is "winning" or "losing" compared to historical performance.

        Args:
            state: The state for which to update the average policy
        """

        if state not in self.policy_counts:
            return

        total_actions = sum(self.policy_counts[state].values())
        if total_actions == 0:
            return

        if state not in self.average_policy:
            self.average_policy[state] = {"cooperate": 0.5, "defect": 0.5}

        for action in ["cooperate", "defect"]:
            action_count = self.policy_counts[state][action]
            action_prob = action_count / total_actions
            current_avg = self.average_policy[state][action]
            # Exponential moving average of the policy
            self.average_policy[state][action] = (
                1 - self.alpha_avg
            ) * current_avg + self.alpha_avg * action_prob

    @staticmethod
    def _greedy_action(q_coop: float, q_def: float) -> str:
        """Return the greedy action, breaking exact ties at random.

        A deterministic tie-break would ratchet the policy toward one action
        while Q-values sit at an exact fixed point (e.g. optimistic init),
        starving the other action of samples; random ties keep the policy
        mixed until Q-values discriminate.
        """
        if q_coop == q_def:
            return random.choice(["cooperate", "defect"])
        return "cooperate" if q_coop > q_def else "defect"

    def _hill_climb_policy(
        self, state: Hashable, best_action: str, step: float
    ) -> None:
        """Move the state's policy toward the greedy action by step.

        The best action's probability grows by step while the other action's
        shrinks by the same amount; the result is clipped to
        [min_policy_prob, 1 - min_policy_prob] and renormalized so the
        policy stays a valid explorative distribution (a deterministic
        policy would stop sampling the other action and could lock in a
        premature convergence forever).

        Args:
            state: The state whose policy to adjust
            best_action: The greedy action to move toward
            step: The hill-climbing step size (win or lose rate)
        """
        if state not in self.policy:
            self.policy[state] = {"cooperate": 0.5, "defect": 0.5}
        other_action = "defect" if best_action == "cooperate" else "cooperate"
        policy = self.policy[state]
        floor = self.min_policy_prob
        policy[best_action] = min(1.0 - floor, policy[best_action] + step)
        policy[other_action] = max(floor, policy[other_action] - step)
        total = policy["cooperate"] + policy["defect"]
        if total > 0:
            policy["cooperate"] /= total
            policy["defect"] /= total

    def choose_move(self, agent, neighbors):
        """Sample an action from the current state's stochastic policy."""
        # Get current state
        current_state = self._get_current_state(agent)
        agent.last_state_representation = current_state

        self._ensure_state_exists(agent, current_state)

        # Initialize policy tracking if needed
        if current_state not in self.policy:
            self.policy[current_state] = {"cooperate": 0.5, "defect": 0.5}
        if current_state not in self.policy_counts:
            self.policy_counts[current_state] = {"cooperate": 0, "defect": 0}
        if current_state not in self.average_policy:
            self.average_policy[current_state] = {"cooperate": 0.5, "defect": 0.5}

        # Sample from the stochastic policy
        if random.random() < self.policy[current_state]["cooperate"]:
            chosen_action = "cooperate"
        else:
            chosen_action = "defect"

        # Increment count for the chosen action
        self.policy_counts[current_state][chosen_action] += 1

        return chosen_action

    def update(self, agent, action, reward, neighbor_moves):
        """Update Q-values, then hill-climb the policy: small step when winning, big step when losing."""
        # Get the state that was used for the action
        state_executed = agent.last_state_representation
        if state_executed is None:
            return

        # Standard Q-learning update with the base learning rate
        next_state = self._get_current_state(agent)
        self._ensure_state_exists(agent, next_state)
        best_next_q = max(agent.q_values[next_state].values())
        current_q = agent.q_values[state_executed][action]
        agent.q_values[state_executed][action] = (
            1 - self.learning_rate
        ) * current_q + self.learning_rate * (
            reward + self.discount_factor * best_next_q
        )

        # Update average payoff
        self.average_payoff = (
            1 - self.alpha_avg
        ) * self.average_payoff + self.alpha_avg * reward

        # Update average policy for the state
        self._update_average_policy(state_executed)

        # Compare the current policy against the average policy
        q_coop = agent.q_values[state_executed]["cooperate"]
        q_def = agent.q_values[state_executed]["defect"]
        policy = self.policy.get(state_executed, {"cooperate": 0.5, "defect": 0.5})
        V_pi = policy["cooperate"] * q_coop + policy["defect"] * q_def

        # Get average policy values (ensure state exists)
        if state_executed not in self.average_policy:
            self.average_policy[state_executed] = {"cooperate": 0.5, "defect": 0.5}
        avg_pi_coop = self.average_policy[state_executed]["cooperate"]
        avg_pi_def = self.average_policy[state_executed]["defect"]
        V_pi_avg = avg_pi_coop * q_coop + avg_pi_def * q_def

        # Hill-climbing step: small when winning, large when losing
        step = self.alpha_win if V_pi >= V_pi_avg else self.alpha_lose
        best_action = self._greedy_action(q_coop, q_def)
        self._hill_climb_policy(state_executed, best_action, step)


class UCB1QLearningStrategy(QLearningStrategy):
    """Upper Confidence Bound Q-Learning Strategy.

    This strategy replaces the standard ε-greedy exploration with UCB1 algorithm
    from multi-armed bandit research. It balances exploration and exploitation
    by considering both the estimated value of actions and the uncertainty in
    those estimates.

    UCB1 provides more informed exploration by prioritizing actions with high
    potential value or high uncertainty, which can lead to faster convergence to
    optimal policies compared to random exploration.
    """

    def __init__(
        self,
        exploration_constant=2.0,
        learning_rate=0.1,
        discount_factor=0.9,
        state_type="proportion_discretized",
    ):
        super().__init__(
            learning_rate, discount_factor, 0.0, state_type
        )  # Set epsilon to 0, using UCB instead
        self.exploration_constant = exploration_constant
        self.action_counts = {}  # {state: {'cooperate': count, 'defect': count}}
        self.total_count = 0

    def choose_move(self, agent, neighbors):
        """Pick the move with the highest upper confidence bound."""
        self.total_count += 1
        current_state = self._get_current_state(agent)
        agent.last_state_representation = current_state

        # Initialize Q-values and counts if state is new
        if current_state not in agent.q_values:
            agent.q_values[current_state] = {"cooperate": 0.0, "defect": 0.0}
        if current_state not in self.action_counts:
            self.action_counts[current_state] = {"cooperate": 0, "defect": 0}

        # Calculate UCB values
        ucb_values = {}
        total_log = math.log(self.total_count + 1)  # Pre-compute logarithm

        for action in ["cooperate", "defect"]:
            q_value = agent.q_values[current_state][action]
            count = self.action_counts[current_state][action]

            if count == 0:
                # If an action hasn't been tried, prioritize it
                ucb_values[action] = float("inf")
            else:
                # UCB formula: Q-value + C * sqrt(log(total_count) / count)
                exploration_bonus = self.exploration_constant * math.sqrt(
                    total_log / count
                )
                ucb_values[action] = q_value + exploration_bonus

        # Choose action with highest UCB value
        if ucb_values["cooperate"] == float("inf") and ucb_values["defect"] == float(
            "inf"
        ):
            # First time in this state, choose randomly
            chosen_action = random.choice(["cooperate", "defect"])
        elif ucb_values["cooperate"] >= ucb_values["defect"]:
            chosen_action = "cooperate"
        else:
            chosen_action = "defect"

        return chosen_action

    def update(self, agent, action, reward, neighbor_moves):
        """Refresh Q-values and the running average payoff."""
        state_executed = agent.last_state_representation
        if state_executed is None:
            return

        # Increment count for the executed action
        if state_executed not in self.action_counts:
            self.action_counts[state_executed] = {"cooperate": 0, "defect": 0}
        self.action_counts[state_executed][action] += 1

        # Standard Q-learning update
        super().update(agent, action, reward, neighbor_moves)
