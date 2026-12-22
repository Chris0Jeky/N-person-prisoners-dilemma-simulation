"""The networks a scenario can ask for."""

import logging

import networkx as nx
import pytest

from npdl.core.graphs import NETWORKS, build_graph

LOGGER = logging.getLogger("test")
PARAMS = {"probability": 0.02, "k": 4, "m": 2, "beta": 0.3}


@pytest.mark.parametrize("network_type", list(NETWORKS))
@pytest.mark.parametrize("size", [2, 3, 5, 12])
def test_every_network_joins_the_agents_it_is_given(network_type, size):
    ids = [f"agent {i}" for i in range(size)]
    graph = build_graph(ids, network_type, PARAMS, LOGGER)
    assert set(graph) == set(ids)
    assert nx.is_connected(graph)
    assert nx.number_of_selfloops(graph) == 0


def test_an_odd_regular_network_drops_one_neighbour():
    graph = build_graph(range(7), "regular", {"k": 3}, LOGGER)
    assert {degree for _, degree in graph.degree()} == {2}


def test_a_custom_network_is_copied_and_checked():
    given = nx.path_graph(3)
    graph = build_graph(range(3), "custom", {"graph": given}, LOGGER)
    graph.remove_edge(0, 1)
    assert given.has_edge(0, 1)
    with pytest.raises(ValueError, match="must be the agent IDs"):
        build_graph(range(4), "custom", {"graph": given}, LOGGER)
    with pytest.raises(ValueError, match="requires network_params"):
        build_graph(range(3), "custom", {}, LOGGER)


def test_an_unknown_network_lists_the_known_ones():
    with pytest.raises(ValueError, match="Unknown network type: ring.*small_world"):
        build_graph(range(3), "ring", {}, LOGGER)
