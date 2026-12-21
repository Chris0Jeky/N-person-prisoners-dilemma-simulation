"""Exact network thresholds and group games on networks."""

import networkx as nx
import numpy as np
import pytest

from npdl.social import networks
from npdl.social.games import linear_dilemma, public_goods
from npdl.social.networks import (
    GroupStructure,
    coalescence_times,
    critical_ratio,
    edge_groups,
    fixation_on_graph,
    neighbourhood_groups,
    random_groups,
    simulate_groups,
)


def _joined_stars(leaves, hub_to_hub):
    graph = nx.disjoint_union(nx.star_graph(leaves), nx.star_graph(leaves))
    graph.add_edge(0, leaves + 1 if hub_to_hub else leaves + 2)
    return graph


def _ceiling_fan(blades):
    graph = nx.Graph()
    for i in range(blades):
        a, b = 2 * i + 1, 2 * i + 2
        graph.add_edges_from([(0, a), (0, b), (a, b)])
    return graph


@pytest.mark.parametrize("size, degree", [(20, 2), (30, 3), (50, 4), (60, 6)])
def test_regular_graphs_match_the_closed_form(size, degree):
    """(N - 2) / (N / k - 2), whatever the wiring."""
    graph = nx.random_regular_graph(degree, size, seed=degree)
    if not nx.is_connected(graph):
        graph = nx.circulant_graph(size, range(1, degree // 2 + 1))
    assert critical_ratio(graph) == pytest.approx((size - 2) / (size / degree - 2))


def test_examples_from_allen_et_al_2017():
    """The first values are exact, the others are limits for large graphs."""
    assert critical_ratio(nx.complete_graph(3)) == pytest.approx(-2)
    assert critical_ratio(nx.star_graph(8)) == float("inf")
    assert critical_ratio(_joined_stars(60, True)) == pytest.approx(5 / 2, abs=0.04)
    assert critical_ratio(_joined_stars(60, False)) == pytest.approx(3, abs=0.04)
    assert critical_ratio(_ceiling_fan(50)) == pytest.approx(8, abs=0.4)


def test_coalescence_times_satisfy_their_recursion():
    graph = nx.barabasi_albert_graph(25, 2, seed=1)
    tau = coalescence_times(graph)
    walk = nx.to_numpy_array(graph)
    walk /= walk.sum(1, keepdims=True)
    expected = 1 + 0.5 * (walk @ tau + tau @ walk.T)
    np.fill_diagonal(expected, 0)
    np.testing.assert_allclose(tau, expected, rtol=1e-8)
    np.testing.assert_allclose(tau, tau.T, rtol=1e-8)


def test_simulated_fixation_crosses_neutral_at_the_threshold():
    pytest.importorskip("numba")
    graph = nx.cycle_graph(12)  # threshold (12 - 2) / (6 - 2) = 2.5
    below, above = (
        12 * fixation_on_graph(graph, b, selection=0.05, trials=200_000, seed=1)
        for b in (1.0, 4.0)
    )
    # Standard error of 12 * p at p = 1/12 is 0.0074
    assert below < 1 - 4 * 0.0074 and above > 1 + 4 * 0.0074


@pytest.mark.parametrize("seed", [0, 1])
def test_compiled_and_plain_python_loops_agree(seed, monkeypatch):
    pytest.importorskip("numba")
    structure = neighbourhood_groups(nx.grid_2d_graph(6, 6, periodic=True))
    games = {5: public_goods(5, 4)}
    fast = simulate_groups(structure, games, sweeps=40, seed=seed)
    monkeypatch.setattr(networks, "_imitate", networks._imitate.py_func)
    slow = simulate_groups(structure, games, sweeps=40, seed=seed)
    np.testing.assert_array_equal(fast, slow)


def test_group_payoffs_decide_who_wins():
    structure = neighbourhood_groups(nx.grid_2d_graph(12, 12, periodic=True))
    # r > n: contributing always pays. r = 1: it never does.
    wins = simulate_groups(structure, {5: public_goods(5, 9)}, noise=0.1, sweeps=400)
    loses = simulate_groups(structure, {5: public_goods(5, 1)}, noise=0.1, sweeps=400)
    assert wins[-1] == 1 and loses[-1] == 0


def test_random_groups_are_regular_and_simple():
    structure = random_groups(60, 3, 4, seed=5)
    assert len(structure.groups) == 80
    counts = np.bincount(np.ravel(structure.groups))
    assert (counts == 4).all()
    assert all(len(set(g)) == 3 for g in structure.groups)


def test_pairwise_games_run_on_edges():
    structure = edge_groups(nx.cycle_graph(30))
    history = simulate_groups(structure, {2: linear_dilemma(2)}, sweeps=300)
    assert history[-1] == 0  # defection dominates and a ring gives no shelter here


def test_validation():
    with pytest.raises(ValueError, match="connected"):
        critical_ratio(nx.empty_graph(3))
    with pytest.raises(ValueError, match="distinct"):
        GroupStructure(3, [[0, 0], [1, 2]])
    with pytest.raises(ValueError, match="belong to a group"):
        GroupStructure(4, [[0, 1], [1, 2]])
    with pytest.raises(ValueError, match="no game given"):
        simulate_groups(edge_groups(nx.cycle_graph(4)), {3: linear_dilemma(3)})
    with pytest.raises(ValueError, match="multiple"):
        random_groups(10, 3, 1)


@pytest.mark.parametrize("players, size, each, seed", [(10, 5, 4, 0), (60, 3, 4, 37)])
def test_random_groups_survive_a_swap_that_repairs_a_later_group(
    players, size, each, seed
):
    groups = random_groups(players, size, each, seed).groups
    assert all(len(set(g)) == size for g in groups)
    assert (np.bincount(np.concatenate(groups)) == each).all()
