# environment.py
import logging
import random
from typing import Any, Dict, Hashable, List, Optional, Set, Tuple, Union

import networkx as nx
import numpy as np

from npdl.core.agents import LEARNING_STRATEGIES
from npdl.core.logging_utils import log_network_stats, log_round_stats


class Environment:
    """Environment class that manages agent interactions and network structure."""

    def __init__(
        self,
        agents,
        payoff_matrix,
        network_type="fully_connected",
        network_params=None,
        logger=None,
        interaction_mode="neighborhood",
        **kwargs,
    ):
        """Initialize the environment.

        Args:
            agents: List of Agent objects
            payoff_matrix: Dictionary mapping actions to payoff lists
            network_type: Type of network to create ("fully_connected",
                "random", "small_world", "scale_free", "regular", or
                "custom" with network_params={"graph": nx.Graph} whose
                nodes match the agent IDs)
            network_params: Parameters for network creation
            logger: Logger object (if None, uses the root logger)
            interaction_mode: Mode of interaction - "neighborhood" (original) or "pairwise"
            **kwargs: Additional parameters including 2-player PD payoff values
                (R, S, T, P) and ``pairwise_credit``. "own" (default) teaches
                each pairwise learner from its own action and reward.
                "last_agent" reproduces releases up to 1.0.0, where every
                learner was taught from the last agent's action and reward.
                ``neighborhood_update``: "after_memory" (default) lets
                neighbourhood learners see the round they just played before
                they judge what comes next. "before_memory" reproduces releases
                up to 1.0.0, where they judged it from the round before.
                ``payoffs_for_degree``: a function from an agent's number of
                neighbours to its payoff matrix. By default all agents share
                ``payoff_matrix``, indexed by cooperating neighbours, so on
                sparse networks full local cooperation earns less than R.
                ``keep_connected``: if true, rewiring never cuts an edge whose
                loss would disconnect the network.
        """
        self.agents = agents
        self.payoff_matrix = payoff_matrix
        self.network_type = network_type
        self.network_params = network_params or {}
        self.logger = logger or logging.getLogger()
        self.interaction_mode = interaction_mode

        # Store 2-player PD payoff values for pairwise interactions
        self.R = kwargs.get("R", 3)  # Reward for mutual cooperation
        self.S = kwargs.get("S", 0)  # Sucker's payoff
        self.T = kwargs.get("T", 5)  # Temptation to defect
        self.P = kwargs.get("P", 1)  # Punishment for mutual defection

        self.pairwise_credit = kwargs.get("pairwise_credit", "own")
        if self.pairwise_credit not in ("own", "last_agent"):
            raise ValueError(
                "pairwise_credit must be 'own' or 'last_agent', "
                f"got {self.pairwise_credit!r}"
            )

        self.neighborhood_update = kwargs.get("neighborhood_update", "after_memory")
        if self.neighborhood_update not in ("after_memory", "before_memory"):
            raise ValueError(
                "neighborhood_update must be 'after_memory' or 'before_memory', "
                f"got {self.neighborhood_update!r}"
            )

        self._payoffs_for_degree = kwargs.get("payoffs_for_degree")
        self._degree_payoffs: Dict[int, Dict[str, List[float]]] = {}
        self.keep_connected = kwargs.get("keep_connected", False)

        # Create network graph
        self.graph = self._create_network_graph()

        # Log network statistics
        log_network_stats(self.graph, self.network_type, self.logger)

        # Convert graph to neighbor dictionary for faster lookup
        self.network = {
            agent.agent_id: list(self.graph.neighbors(agent.agent_id))
            for agent in self.agents
        }

        # Store history of states
        self.history = []

    def _create_network_graph(self):
        """Create a NetworkX graph based on the specified network type and parameters."""
        num_agents = len(self.agents)

        agent_ids = [agent.agent_id for agent in self.agents]
        num_agents = len(agent_ids)

        # Use agent_ids when creating the graph structure
        if self.network_type == "fully_connected":
            # Create graph and add nodes explicitly using agent IDs
            graph = nx.Graph()
            graph.add_nodes_from(agent_ids)
            # Add edges between all pairs of agent IDs
            for i in range(num_agents):
                for j in range(i + 1, num_agents):
                    graph.add_edge(agent_ids[i], agent_ids[j])

        elif self.network_type == "random":
            # Create graph with sequential nodes, then relabel
            graph_seq = nx.erdos_renyi_graph(
                num_agents, self.network_params.get("probability", 0.5)
            )
            # Ensure connectivity (keep existing logic)
            if not nx.is_connected(graph_seq) and num_agents > 1:
                components = list(nx.connected_components(graph_seq))
                for i in range(len(components) - 1):
                    node1_seq = random.choice(list(components[i]))
                    node2_seq = random.choice(list(components[i + 1]))
                    graph_seq.add_edge(node1_seq, node2_seq)
                self.logger.info(
                    "Random graph was disconnected. Added edges to connect components."
                )
            # Relabel nodes 0..N-1 to the actual agent IDs
            mapping = {i: agent_ids[i] for i in range(num_agents)}
            graph = nx.relabel_nodes(graph_seq, mapping)

        elif self.network_type == "small_world":
            k = min(self.network_params.get("k", 4), num_agents - 1)
            beta = self.network_params.get("beta", 0.2)
            if num_agents > 2 and k < 2:
                raise ValueError(
                    "small_world needs k >= 2: agents are joined to k // 2 "
                    f"neighbours on each side, so k={k} leaves everyone alone"
                )
            if num_agents <= max(k, 2):
                # Create complete graph using agent IDs directly
                graph = nx.Graph()
                graph.add_nodes_from(agent_ids)
                for i in range(num_agents):
                    for j in range(i + 1, num_agents):
                        graph.add_edge(agent_ids[i], agent_ids[j])
                self.logger.warning(
                    f"Not enough agents for SW k={k}. Creating complete graph."
                )
            else:
                graph_seq = nx.watts_strogatz_graph(num_agents, k, beta)
                mapping = {i: agent_ids[i] for i in range(num_agents)}
                graph = nx.relabel_nodes(graph_seq, mapping)

        elif self.network_type == "scale_free":
            m = min(self.network_params.get("m", 2), num_agents - 1)
            if num_agents <= m:
                graph = nx.Graph()
                graph.add_nodes_from(agent_ids)
                for i in range(num_agents):
                    for j in range(i + 1, num_agents):
                        graph.add_edge(agent_ids[i], agent_ids[j])
                self.logger.warning(
                    f"Not enough agents for SF m={m}. Creating complete graph."
                )
            else:
                graph_seq = nx.barabasi_albert_graph(num_agents, m)
                mapping = {i: agent_ids[i] for i in range(num_agents)}
                graph = nx.relabel_nodes(graph_seq, mapping)

        elif self.network_type == "regular":
            k = min(self.network_params.get("k", 4), num_agents - 1)

            adjusted_k = k  # logic to adjust k if needed
            if num_agents <= adjusted_k:
                graph = nx.Graph()
                graph.add_nodes_from(agent_ids)
                for i in range(num_agents):
                    for j in range(i + 1, num_agents):
                        graph.add_edge(agent_ids[i], agent_ids[j])
                self.logger.warning(
                    f"Not enough agents for Regular k={k}. Creating complete graph."
                )
            elif adjusted_k % 2 == 1 and num_agents % 2 == 1:
                # Handle this case as before (e.g., k-1 or error)
                adjusted_k = k - 1
                self.logger.warning(
                    f"Both k={k} and N={num_agents} are odd. Using k={adjusted_k}."
                )
                graph_seq = nx.random_regular_graph(adjusted_k, num_agents)
                mapping = {i: agent_ids[i] for i in range(num_agents)}
                graph = nx.relabel_nodes(graph_seq, mapping)
            else:
                graph_seq = nx.random_regular_graph(adjusted_k, num_agents)
                mapping = {i: agent_ids[i] for i in range(num_agents)}
                graph = nx.relabel_nodes(graph_seq, mapping)

        elif self.network_type == "custom":
            graph = self.network_params.get("graph")
            if graph is None:
                raise ValueError(
                    "network_type='custom' requires "
                    "network_params={'graph': G} with G a networkx Graph "
                    "whose nodes match the agent IDs"
                )
            graph = graph.copy()

        else:
            raise ValueError(f"Unknown network type: {self.network_type}")

            # Ensure all provided agent IDs are nodes in the final graph
        assert set(graph.nodes()) == set(agent_ids)

        return graph

    def get_neighbors(self, agent_id):
        """Get the neighbors of an agent.

        Args:
            agent_id: ID of the agent

        Returns:
            List of neighbor agent IDs
        """
        return self.network[agent_id]

    def calculate_payoffs(self, moves, include_global_bonus=True):
        """Calculate payoffs for all agents based on their moves and neighbors' moves.

        Args:
            moves: Dictionary mapping agent_id to move
            include_global_bonus: Whether to include a bonus for global cooperation

        Returns:
            Dictionary mapping agent_id to payoff
        """
        payoffs = {}

        # Calculate global cooperation rate if needed
        if include_global_bonus:
            global_coop_rate = list(moves.values()).count("cooperate") / len(moves)
            # Quadratic bonus - grows faster as cooperation increases
            global_bonus = global_coop_rate**2 * 2  # Max bonus of 2 when all cooperate

        payoffs_c = self.payoff_matrix["C"]
        payoffs_d = self.payoff_matrix["D"]
        for agent in self.agents:
            agent_id = agent.agent_id
            neighbors = self.network[agent_id]

            # Skip if agent has no neighbors (isolated node)
            if not neighbors:
                payoffs[agent_id] = 0
                continue

            num_cooperating_neighbors = [moves[n_id] for n_id in neighbors].count(
                "cooperate"
            )

            if self._payoffs_for_degree is not None:
                degree = len(neighbors)
                if degree not in self._degree_payoffs:
                    self._degree_payoffs[degree] = self._payoffs_for_degree(degree)
                payoffs_c = self._degree_payoffs[degree]["C"]
                payoffs_d = self._degree_payoffs[degree]["D"]

            if moves[agent_id] == "cooperate":
                payoff = payoffs_c[num_cooperating_neighbors]
                # Add cooperation bonus only for cooperators if enabled
                if include_global_bonus:
                    payoff = payoff + global_bonus
                payoffs[agent_id] = payoff
            else:  # defect
                payoffs[agent_id] = payoffs_d[num_cooperating_neighbors]

        return payoffs

    def run_round(self, use_global_bonus=True, rewiring_prob=0.0):
        """Run a single round of the simulation.

        Args:
            use_global_bonus: Whether to include global cooperation bonus in payoffs
            rewiring_prob: Probability to rewire network edges after this round

        Returns:
            Tuple of (moves, payoffs) dictionaries
        """
        if self.interaction_mode == "pairwise":
            return self._run_pairwise_round(rewiring_prob=rewiring_prob)
        else:
            # Original neighborhood-based interaction
            return self._run_neighborhood_round(use_global_bonus, rewiring_prob)

    def _run_neighborhood_round(self, use_global_bonus=True, rewiring_prob=0.0):
        """Run a single round using the original neighborhood-based interaction model.

        Args:
            use_global_bonus: Whether to include global cooperation bonus in payoffs
            rewiring_prob: Probability to rewire network edges after this round

        Returns:
            Tuple of (moves, payoffs) dictionaries
        """
        # Agents choose moves
        moves = {
            agent.agent_id: agent.choose_move(self.get_neighbors(agent.agent_id))
            for agent in self.agents
        }

        # Calculate payoffs
        payoffs = self.calculate_payoffs(moves, include_global_bonus=use_global_bonus)

        # Update agent states
        for agent in self.agents:
            agent_id = agent.agent_id
            my_move = moves[agent_id]
            my_payoff = payoffs[agent_id]
            agent.score += my_payoff

            neighbor_moves = {n_id: moves[n_id] for n_id in self.network[agent_id]}

            # A learner reads the situation it has reached from its memory
            if self.neighborhood_update == "after_memory":
                agent.update_memory(my_move, neighbor_moves, my_payoff)
                agent.update_q_value(my_move, my_payoff, neighbor_moves)
            else:
                agent.update_q_value(my_move, my_payoff, neighbor_moves)
                agent.update_memory(my_move, neighbor_moves, my_payoff)

        # Optionally update network structure
        if rewiring_prob > 0:
            self.update_network(rewiring_prob=rewiring_prob)

        return moves, payoffs

    def _run_pairwise_round(self, rewiring_prob=0.0):
        """Run a single round using pairwise interactions between all agents.

        In this mode:
        - Each agent plays a separate 2-player game with every other agent
        - Agents make a single move choice that applies to all their games
        - Memory stores both specific opponent moves (for reactive strategies)
          and aggregate cooperation proportion (for RL strategies)
        """
        # Step 1: Each agent chooses one move for the round.
        # This choice is based on their memory from the *previous* round.
        agent_moves_for_round = {}
        for agent in self.agents:
            move = agent.choose_move(
                []
            )  # Reactive strategies will parse their specific memory format
            agent_moves_for_round[agent.agent_id] = move

        # Step 2: Play the pairwise games
        #
        # Every agent makes one move against everyone, so its games are fully
        # described by its own move and the number of cooperating opponents.
        # Counting them replaces an explicit loop over all N(N-1)/2 pairs.
        for move in agent_moves_for_round.values():
            if move not in ("cooperate", "defect"):
                raise ValueError("Invalid moves")

        num_opponents = len(self.agents) - 1
        total_cooperators = list(agent_moves_for_round.values()).count("cooperate")
        # Integer payoffs can be multiplied out. Float payoffs are summed game by
        # game, in opponent order, so rounding matches the pair-by-pair loop.
        exact_payoffs = all(
            isinstance(v, int) for v in (self.R, self.S, self.T, self.P)
        )

        # Step 3: Aggregate Results & Update Agents' Memory and Score
        round_total_payoffs = {}
        round_avg_payoffs_for_learning = {}

        for agent in self.agents:
            agent_id = agent.agent_id
            my_move = agent_moves_for_round[agent_id]

            # What this agent saw every opponent do, in agent order
            opponent_moves = agent_moves_for_round.copy()
            del opponent_moves[agent_id]

            if my_move == "cooperate":
                opponent_cooperators = total_cooperators - 1
                vs_cooperator, vs_defector = self.R, self.S
            else:
                opponent_cooperators = total_cooperators
                vs_cooperator, vs_defector = self.T, self.P

            if exact_payoffs:
                total_payoff_this_round = (
                    opponent_cooperators * vs_cooperator
                    + (num_opponents - opponent_cooperators) * vs_defector
                )
            else:
                total_payoff_this_round = sum(
                    [
                        vs_cooperator if move == "cooperate" else vs_defector
                        for move in opponent_moves.values()
                    ]
                )
            avg_payoff_this_round = (
                total_payoff_this_round / num_opponents if num_opponents > 0 else 0
            )

            round_total_payoffs[agent_id] = total_payoff_this_round
            round_avg_payoffs_for_learning[agent_id] = (
                avg_payoff_this_round  # For RL agent reward signal
            )

            agent.score += total_payoff_this_round  # Update score with total from all pairwise games

            opp_coop_prop = (
                opponent_cooperators / num_opponents if num_opponents > 0 else 0.5
            )

            # This is the crucial memory structure for pairwise
            interaction_context_for_memory = {
                "opponent_coop_proportion": opp_coop_prop,  # For RL agents
                "specific_opponent_moves": opponent_moves,  # For reactive
            }

            agent.update_memory(
                my_move=my_move,
                neighbor_moves=interaction_context_for_memory,  # This dict is passed
                reward=avg_payoff_this_round,  # RL agents learn from average reward
            )

        # Step 4: Q-Value Updates for RL Agents
        # This step uses the memory *just updated* in Step 3.
        # The strategy's `update` method will call `_get_current_state` which reads this new memory.
        for agent in self.agents:
            if agent.strategy_type in LEARNING_STRATEGIES:

                # The `next_state_actions` argument to update_q_value is the context
                # of the *current* round's outcomes that the *strategy's update method* receives.
                # QLearningStrategy.update itself calls _get_current_state for the next_state.
                # For LRA-Q, it needs the current opponent_coop_proportion.
                current_outcome_context = {
                    "opponent_coop_proportion": agent.memory[-1]["neighbor_moves"][
                        "opponent_coop_proportion"
                    ]
                }

                credited_id = (
                    agent.agent_id
                    if self.pairwise_credit == "own"
                    else self.agents[-1].agent_id
                )
                agent.update_q_value(
                    action=agent_moves_for_round[credited_id],
                    reward=round_avg_payoffs_for_learning[credited_id],
                    next_state_actions=current_outcome_context,
                )

        if rewiring_prob > 0:
            self.update_network(rewiring_prob=rewiring_prob)

        return agent_moves_for_round, round_total_payoffs

    def run_simulation(
        self,
        num_rounds,
        logging_interval=10,
        use_global_bonus=True,
        rewiring_interval=0,
        rewiring_prob=0.0,
    ):
        """Run a full simulation for the specified number of rounds.

        Args:
            num_rounds: Number of rounds to simulate
            logging_interval: Log statistics every N rounds
            use_global_bonus: Whether to include global cooperation bonus in payoffs
            rewiring_interval: Interval (in rounds) to perform network rewiring
            rewiring_prob: Probability of rewiring per edge when rewiring occurs

        Returns:
            List of round results
        """
        results = []

        for round_num in range(num_rounds):
            # Determine if we should rewire the network this round
            do_rewiring = (
                rewiring_interval > 0
                and rewiring_prob > 0
                and round_num > 0
                and round_num % rewiring_interval == 0
            )

            # Run a single round
            moves, payoffs = self.run_round(
                use_global_bonus=use_global_bonus,
                rewiring_prob=rewiring_prob if do_rewiring else 0.0,
            )

            # Store results
            results.append({"round": round_num, "moves": moves, "payoffs": payoffs})

            # Log statistics
            log_round_stats(
                round_num, self.agents, moves, payoffs, self.logger, logging_interval
            )

        self.logger.info(f"Simulation completed: {num_rounds} rounds")
        return results

    def run(
        self,
        rounds: int,
        logging_interval: int = 10,
        use_global_bonus: bool = True,
        rewiring_interval: int = 0,
        rewiring_prob: float = 0.0,
    ):
        """Compatibility wrapper to run a simulation for a number of rounds.

        Some older parts of the codebase (and tests) expect :meth:`run` to be
        available on the :class:`Environment` class.  It simply delegates to
        :meth:`run_simulation` which contains the real implementation.

        Args:
            rounds: Number of rounds to simulate.
            logging_interval: How often to log statistics.
            use_global_bonus: Whether to include the global cooperation bonus.
            rewiring_interval: Interval for network rewiring.
            rewiring_prob: Probability of rewiring edges.

        Returns:
            List of round result dictionaries as produced by
            :meth:`run_simulation`.
        """

        return self.run_simulation(
            num_rounds=rounds,
            logging_interval=logging_interval,
            use_global_bonus=use_global_bonus,
            rewiring_interval=rewiring_interval,
            rewiring_prob=rewiring_prob,
        )

    def update_network(self, rewiring_prob=0.05, cooperation_bias=0.7):
        """Dynamically update the network structure during simulation.

        Args:
            rewiring_prob: Probability of rewiring an edge
            cooperation_bias: Tendency to prefer connections with similar cooperation level

        Returns:
            Number of edges rewired
        """
        if rewiring_prob <= 0:
            return 0

        # Create a copy of the graph
        G = self.graph.copy()

        # Count rewired edges
        rewired_count = 0

        # Calculate cooperation rates for all agents
        coop_rates = {}
        for agent in self.agents:
            if agent.memory:
                # Look at last 10 moves (or fewer if not available)
                recent_moves = [entry["my_move"] for entry in agent.memory]
                coop_count = sum(1 for move in recent_moves if move == "cooperate")
                coop_rates[agent.agent_id] = (
                    coop_count / len(recent_moves) if recent_moves else 0.5
                )
            else:
                coop_rates[agent.agent_id] = 0.5  # Default if no memory

        # For each edge, decide whether to rewire
        edges = list(G.edges())
        for u, v in edges:
            if random.random() < rewiring_prob:
                # Get cooperation rates
                u_coop_rate = coop_rates.get(u, 0.5)
                v_coop_rate = coop_rates.get(v, 0.5)

                # Higher probability to disconnect if cooperation rates differ significantly
                # or if both agents are defectors
                disconnect_prob = abs(u_coop_rate - v_coop_rate)
                if u_coop_rate < 0.3 and v_coop_rate < 0.3:  # Both are defectors
                    disconnect_prob += 0.2  # Additional bias to break defector links

                if random.random() < disconnect_prob:
                    # Remove the existing edge
                    G.remove_edge(u, v)
                    if self.keep_connected and not nx.has_path(G, u, v):
                        G.add_edge(u, v)
                        continue

                    # Find potential new neighbors for u
                    potential_nodes = []
                    for node in G.nodes():
                        if node != u and node != v and not G.has_edge(u, node):
                            node_coop_rate = coop_rates.get(node, 0.5)

                            # Calculate similarity score
                            similarity = 1 - abs(u_coop_rate - node_coop_rate)

                            # Higher similarity means higher chance to be selected
                            # Add node multiple times based on similarity
                            weight = int(similarity * 10) + 1
                            potential_nodes.extend([node] * weight)

                    if potential_nodes:
                        # Rewire to a new neighbor (weighted by similarity)
                        new_neighbor = random.choice(potential_nodes)
                        G.add_edge(u, new_neighbor)
                        rewired_count += 1
                    else:
                        # If no potential new neighbors, restore the original edge
                        G.add_edge(u, v)

        if rewired_count > 0:
            # Update the graph and network dictionary
            self.graph = G
            self.network = {
                agent.agent_id: list(G.neighbors(agent.agent_id))
                for agent in self.agents
            }
            self.logger.info(f"Network updated: {rewired_count} edges rewired")

        return rewired_count

    def get_network_metrics(self):
        """Calculate and return network metrics.

        Returns:
            Dictionary of network metrics
        """
        G = self.graph

        metrics = {
            "num_nodes": G.number_of_nodes(),
            "num_edges": G.number_of_edges(),
            "avg_degree": (
                sum(dict(G.degree()).values()) / G.number_of_nodes()
                if G.number_of_nodes() > 0
                else 0
            ),
            "density": nx.density(G),
        }

        # Add additional metrics for connected graphs
        if G.number_of_nodes() > 1:
            try:
                if nx.is_connected(G):
                    metrics["avg_clustering"] = nx.average_clustering(G)
                    metrics["avg_path_length"] = nx.average_shortest_path_length(G)
                    metrics["diameter"] = nx.diameter(G)
                else:
                    # Get the largest connected component
                    largest_cc = max(nx.connected_components(G), key=len)
                    largest_cc_graph = G.subgraph(largest_cc)

                    metrics["largest_cc_size"] = len(largest_cc)
                    metrics["avg_clustering"] = nx.average_clustering(
                        G
                    )  # This works for disconnected graphs
                    metrics["avg_path_length_largest_cc"] = (
                        nx.average_shortest_path_length(largest_cc_graph)
                    )
                    metrics["diameter_largest_cc"] = nx.diameter(largest_cc_graph)
            except Exception as e:
                self.logger.warning(f"Error calculating some network metrics: {e}")

        return metrics

    def export_network_structure(self):
        """Export the network structure as a dictionary for visualization.

        Returns:
            Dictionary containing nodes and edges information
        """
        G = self.graph

        # Create dictionary representation of the network
        export_data = {
            "nodes": list(G.nodes()),
            "edges": list(G.edges()),
            "network_type": self.network_type,
            "network_params": self.network_params,
        }

        # Add node attributes if available
        node_attrs = {}
        for node in G.nodes():
            # Check if node has any attributes
            if G.nodes[node]:
                node_attrs[node] = G.nodes[node].copy()

        if node_attrs:
            export_data["node_attributes"] = node_attrs

        # Add network metrics
        export_data["metrics"] = self.get_network_metrics()

        return export_data
