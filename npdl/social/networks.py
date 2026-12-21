"""Cooperation on networks: exact thresholds and fast simulation.

Two questions about a population whose members only meet their neighbours:

* **When does structure favour cooperation?** For weak selection there is an
  exact answer for any graph (Allen et al. 2017): cooperation is favoured when
  the benefit-to-cost ratio exceeds a number that depends only on the graph.
  :func:`critical_ratio` computes it, and :func:`fixation_on_graph` checks it by
  simulation.
* **What happens in group games on a network?** :class:`GroupStructure` lists
  who plays with whom, in groups of any size, so it covers ordinary networks and
  higher-order ones. :func:`simulate_groups` lets strategies spread by imitation.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from npdl.social._jit import njit
from npdl.social.games import Game


def coalescence_times(graph: nx.Graph) -> np.ndarray:
    """Expected meeting times of two random walks started at each pair of nodes."""
    walk = _walk(graph)
    size = len(walk)
    off = ~np.eye(size, dtype=bool)

    def apply(x):
        tau = np.zeros((size, size))
        tau[off] = x
        moved = 0.5 * (walk @ tau + tau @ walk.T)
        return x - moved[off]

    count = size * (size - 1)
    solution, status = gmres(
        LinearOperator((count, count), matvec=apply, dtype=float),
        np.ones(count),
        rtol=1e-11,
        restart=min(200, count),
        maxiter=500,
    )
    if status != 0:
        raise RuntimeError("coalescence times did not converge")
    tau = np.zeros((size, size))
    tau[off] = solution
    return tau


def _walk(graph: nx.Graph) -> np.ndarray:
    if graph.number_of_nodes() < 2 or not nx.is_connected(graph):
        raise ValueError("the graph must be connected and have at least two nodes")
    weights = nx.to_numpy_array(graph)
    return weights / weights.sum(1, keepdims=True)


def critical_ratio(graph: nx.Graph) -> float:
    """Benefit-to-cost ratio above which weak selection favours cooperation.

    Donation game, payoffs averaged over neighbours, death-birth updating, on any
    connected, possibly weighted graph: ``t2 / (t3 - t1)`` where ``t_n`` is the
    expected coalescence time from the two ends of an ``n``-step random walk
    (Allen et al. 2017). ``inf`` means no ratio is enough. A negative value means
    the structure favours spite: paying to harm others.
    """
    walk = _walk(graph)
    tau = coalescence_times(graph)
    weights = nx.to_numpy_array(graph).sum(1)
    start = weights / weights.sum()
    steps = [
        float((start[:, None] * np.linalg.matrix_power(walk, n) * tau).sum())
        for n in (1, 2, 3)
    ]
    gap = steps[2] - steps[0]
    return float("inf") if abs(gap) < 1e-7 * steps[1] else steps[1] / gap


def _flatten(lists: Sequence[Sequence[int]]) -> Tuple[np.ndarray, np.ndarray]:
    """Turn a list of lists into row starts and one flat array."""
    starts = np.concatenate([[0], np.cumsum([len(x) for x in lists])])
    flat = np.array([j for x in lists for j in x], dtype=np.int64)
    return starts.astype(np.int64), flat


def _neighbour_lists(graph: nx.Graph) -> Tuple[np.ndarray, np.ndarray]:
    order = {node: i for i, node in enumerate(graph.nodes())}
    return _flatten(
        [[order[j] for j in graph.neighbors(node)] for node in graph.nodes()]
    )


@njit(cache=True)
def _fixation(starts, flat, benefit, cost, selection, trials, rng):
    size = len(starts) - 1
    fixed = 0
    for _ in range(trials):
        state = np.zeros(size, dtype=np.int64)
        state[rng.integers(0, size)] = 1
        cooperators = 1
        while 0 < cooperators < size:
            dead = rng.integers(0, size)
            total = 0.0
            chosen = -1
            for e in range(starts[dead], starts[dead + 1]):
                j = flat[e]
                helped = 0
                for f in range(starts[j], starts[j + 1]):
                    helped += state[flat[f]]
                payoff = (
                    benefit * helped / (starts[j + 1] - starts[j]) - cost * state[j]
                )
                fitness = 1.0 + selection * payoff
                total += fitness
                # Keep j with probability fitness / total: a weighted choice
                if rng.random() * total < fitness:
                    chosen = j
            cooperators += state[chosen] - state[dead]
            state[dead] = state[chosen]
        fixed += cooperators > 0
    return fixed


def fixation_on_graph(
    graph: nx.Graph,
    benefit: float,
    cost: float = 1.0,
    selection: float = 0.02,
    trials: int = 100_000,
    seed: int = 0,
) -> float:
    """Share of trials in which one random cooperator takes over a graph.

    Death-birth updating of the donation game on an unweighted graph. Structure
    favours cooperation when this exceeds ``1 / graph.number_of_nodes()``.
    """
    _walk(graph)  # validates connectivity
    starts, flat = _neighbour_lists(graph)
    rng = np.random.default_rng(seed)
    return _fixation(starts, flat, benefit, cost, selection, trials, rng) / trials


@dataclass(frozen=True)
class GroupStructure:
    """Which groups play together, and whom each player can imitate.

    Args:
        players: Number of players.
        groups: Members of each group; sizes may differ.
        contacts: Whom each player may copy. By default everyone it shares a
            group with, more often the more groups they share.
    """

    players: int
    groups: Sequence[Sequence[int]]
    contacts: Optional[Sequence[Sequence[int]]] = None

    def __post_init__(self):
        for group in self.groups:
            if len(group) < 2 or len(set(group)) != len(group):
                raise ValueError("groups need at least two distinct players")
            if min(group) < 0 or max(group) >= self.players:
                raise ValueError("group members must be player indices")
        if len({p for g in self.groups for p in g}) != self.players:
            raise ValueError("every player must belong to a group")
        if self.contacts is not None:
            if len(self.contacts) != self.players or not all(self.contacts):
                raise ValueError("every player needs at least one contact")


def neighbourhood_groups(graph: nx.Graph) -> GroupStructure:
    """One group per node: the node and its neighbours (the spatial game).

    Players copy direct neighbours only, though they also share groups with
    their neighbours' neighbours.
    """
    starts, flat = _neighbour_lists(graph)
    size = graph.number_of_nodes()
    contacts = [list(map(int, flat[starts[i] : starts[i + 1]])) for i in range(size)]
    return GroupStructure(size, [[i, *c] for i, c in enumerate(contacts)], contacts)


def edge_groups(graph: nx.Graph) -> GroupStructure:
    """One two-player group per edge."""
    order = {node: i for i, node in enumerate(graph.nodes())}
    return GroupStructure(len(order), [[order[u], order[v]] for u, v in graph.edges()])


def random_groups(players: int, size: int, each: int, seed: int = 0) -> GroupStructure:
    """Random groups of ``size`` with every player in ``each`` of them.

    A random regular hypergraph. Memberships are shuffled and then repaired by
    swaps until no player sits twice in one group.
    """
    if players * each % size:
        raise ValueError("players * each must be a multiple of size")
    if size > players:
        raise ValueError("groups cannot be larger than the population")
    rng = np.random.default_rng(seed)
    slots = rng.permutation(np.repeat(np.arange(players), each)).reshape(-1, size)
    for _ in range(100_000):
        ordered = np.sort(slots, axis=1)
        bad = np.flatnonzero((ordered[:, 1:] == ordered[:, :-1]).any(1))
        if not len(bad):
            return GroupStructure(players, slots.tolist())
        for g in bad:
            row = slots[g].tolist()
            place = next((i for i, p in enumerate(row) if p in row[:i]), None)
            if place is None:  # an earlier swap in this pass already repaired it
                continue
            h, k = rng.integers(len(slots)), rng.integers(size)
            slots[g, place], slots[h, k] = slots[h, k], slots[g, place]
    raise RuntimeError("could not build simple groups; try fewer memberships")


@njit(cache=True)
def _imitate(
    group_starts,
    members,
    of_starts,
    member_of,
    contact_starts,
    contacts,
    pay_offsets,
    pay_c,
    pay_d,
    state,
    noise,
    sweeps,
    rng,
):
    players = len(state)
    in_group = np.zeros(len(group_starts) - 1, dtype=np.int64)
    for g in range(len(in_group)):
        for e in range(group_starts[g], group_starts[g + 1]):
            in_group[g] += state[members[e]]
    total = 0
    for i in range(players):
        total += state[i]
    history = np.zeros(sweeps)

    for sweep in range(sweeps):
        for _ in range(players):
            x = rng.integers(0, players)
            many = contact_starts[x + 1] - contact_starts[x]
            y = contacts[contact_starts[x] + rng.integers(0, many)]
            if state[x] == state[y]:
                continue
            gap = 0.0  # payoff of y minus payoff of x
            for who, sign in ((x, -1.0), (y, 1.0)):
                for e in range(of_starts[who], of_starts[who + 1]):
                    h = member_of[e]
                    base = pay_offsets[h]
                    if state[who]:
                        gap += sign * pay_c[base + in_group[h] - 1]
                    else:
                        gap += sign * pay_d[base + in_group[h]]
            if rng.random() * (1.0 + np.exp(-gap / noise)) < 1.0:
                change = state[y] - state[x]
                state[x] = state[y]
                total += change
                for e in range(of_starts[x], of_starts[x + 1]):
                    in_group[member_of[e]] += change
        history[sweep] = total / players
        if total == 0 or total == players:
            history[sweep:] = total / players
            break
    return history


def simulate_groups(
    structure: GroupStructure,
    games: Dict[int, Game],
    noise: float = 0.5,
    sweeps: int = 1000,
    initial: float = 0.5,
    seed: int = 0,
) -> np.ndarray:
    """Share of cooperators after each sweep of imitation.

    One elementary step picks a player and one of its contacts at random, and the
    player copies that contact with probability
    ``1 / (1 + exp((own - other) / noise))``. Payoffs add up over all groups. A
    sweep is one step per player.

    Args:
        structure: Who plays with whom.
        games: The game played in groups of each size that occurs.
        noise: Uncertainty of imitation; smaller is stricter.
        sweeps: Sweeps to run. Uniform populations stop early.
        initial: Share of cooperators at the start, placed at random.
        seed: Seed for placement and dynamics.
    """
    if noise <= 0:
        raise ValueError("noise must be positive")
    sizes = np.array([len(g) for g in structure.groups])
    missing = sorted({int(s) for s in set(sizes)} - set(games))
    if missing:
        raise ValueError(f"no game given for groups of size {missing}")
    wrong = [s for s, g in games.items() if g.n != s]
    if wrong:
        raise ValueError(f"game sizes do not match their keys: {wrong}")

    offsets: Dict[int, int] = {}
    pay_c: List[float] = []
    pay_d: List[float] = []
    for size, game in games.items():
        offsets[size] = len(pay_c)
        pay_c.extend(game.cooperator)
        pay_d.extend(game.defector)

    member_of: List[List[int]] = [[] for _ in range(structure.players)]
    for g, group in enumerate(structure.groups):
        for p in group:
            member_of[p].append(g)
    contacts = structure.contacts or [
        [q for g in member_of[p] for q in structure.groups[g] if q != p]
        for p in range(structure.players)
    ]
    rng = np.random.default_rng(seed)
    state = (rng.random(structure.players) < initial).astype(np.int64)
    return _imitate(
        *_flatten(structure.groups),
        *_flatten(member_of),
        *_flatten(contacts),
        np.array([offsets[int(s)] for s in sizes], dtype=np.int64),
        np.array(pay_c),
        np.array(pay_d),
        state,
        float(noise),
        int(sweeps),
        rng,
    )
