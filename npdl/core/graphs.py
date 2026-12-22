"""Who can meet whom: the networks a scenario can ask for.

Each network type is a function of the number of agents, its parameters and a logger,
and returns a graph with nodes ``0 .. size - 1``. Those with chance in them draw from
the global generators, which the runner seeds. Add one by listing it in ``NETWORKS``.
"""

import logging
import random
from typing import Any, Callable, Dict, Hashable, Sequence

import networkx as nx


def _random(size: int, params: Dict[str, Any], logger: logging.Logger) -> nx.Graph:
    graph = nx.erdos_renyi_graph(size, params.get("probability", 0.5))
    if size > 1 and not nx.is_connected(graph):
        parts = [list(part) for part in nx.connected_components(graph)]
        for one, two in zip(parts, parts[1:]):
            graph.add_edge(random.choice(one), random.choice(two))
        logger.info("Random graph was disconnected. Added edges to connect components.")
    return graph


def _small_world(size: int, params: Dict[str, Any], logger: logging.Logger) -> nx.Graph:
    k = min(params.get("k", 4), size - 1)
    if size > 2 and k < 2:
        raise ValueError(
            "small_world needs k >= 2: agents are joined to k // 2 "
            f"neighbours on each side, so k={k} leaves everyone alone"
        )
    if size <= max(k, 2):
        logger.warning(f"Not enough agents for SW k={k}. Creating complete graph.")
        return nx.complete_graph(size)
    return nx.watts_strogatz_graph(size, k, params.get("beta", 0.2))


def _scale_free(size: int, params: Dict[str, Any], logger: logging.Logger) -> nx.Graph:
    m = min(params.get("m", 2), size - 1)
    return nx.barabasi_albert_graph(size, m)


def _regular(size: int, params: Dict[str, Any], logger: logging.Logger) -> nx.Graph:
    k = min(params.get("k", 4), size - 1)
    if k % 2 == 1 and size % 2 == 1:
        logger.warning(f"Both k={k} and N={size} are odd. Using k={k - 1}.")
        k -= 1
    return nx.random_regular_graph(k, size)


def _complete(size: int, params: Dict[str, Any], logger: logging.Logger) -> nx.Graph:
    return nx.complete_graph(size)


NETWORKS: Dict[str, Callable[[int, Dict[str, Any], logging.Logger], nx.Graph]] = {
    "fully_connected": _complete,
    "random": _random,
    "small_world": _small_world,
    "scale_free": _scale_free,
    "regular": _regular,
}


def build_graph(
    ids: Sequence[Hashable],
    network_type: str,
    params: Dict[str, Any],
    logger: logging.Logger,
) -> nx.Graph:
    """Build a network whose nodes are ``ids``.

    ``"custom"`` takes a copy of ``params["graph"]``, whose nodes must be ``ids``.
    """
    if network_type == "custom":
        graph = params.get("graph")
        if graph is None:
            raise ValueError(
                "network_type='custom' requires network_params={'graph': G} with G a "
                "networkx Graph whose nodes match the agent IDs"
            )
        graph = graph.copy()
    elif network_type in NETWORKS:
        graph = NETWORKS[network_type](len(ids), params, logger)
        graph = nx.relabel_nodes(graph, dict(enumerate(ids)))
    else:
        raise ValueError(
            f"Unknown network type: {network_type}; choose from "
            f"{', '.join([*NETWORKS, 'custom'])}"
        )
    if set(graph.nodes()) != set(ids):
        raise ValueError("the nodes of the network must be the agent IDs")
    return graph
