"""Repeated n-player games between memory-one strategies, solved exactly.

A memory-one strategy looks at its own last action and at how many co-players
cooperated. That covers unconditional play, threshold and proportional
Tit-for-Tat, All-or-None (Win-Stay Lose-Shift), Grim and the zero-determinant
strategies, in games of any size.

Play between such strategies is a Markov chain, so long-run payoffs and
cooperation rates can be computed without sampling. :func:`play_group` handles
any mix of strategies; :func:`play_pairs` handles many two-strategy groups at
once and is what the evolutionary analysis uses.
"""

from dataclasses import dataclass
from itertools import product
from math import comb
from typing import List, NamedTuple, Optional, Sequence, Union

import numpy as np
from scipy.sparse.csgraph import connected_components

from npdl.social.games import Game


@dataclass(frozen=True)
class MemoryOne:
    """A memory-one strategy for an n-player game.

    Args:
        name: Label.
        first: Probability of cooperating in the first round.
        after_defect: Entry ``k`` is the probability of cooperating after
            defecting while ``k`` co-players cooperated.
        after_cooperate: The same after cooperating.
    """

    name: str
    first: float
    after_defect: tuple
    after_cooperate: tuple

    def __post_init__(self):
        for row in ("after_defect", "after_cooperate"):
            object.__setattr__(self, row, tuple(map(float, getattr(self, row))))
        if len(self.after_defect) != len(self.after_cooperate):
            raise ValueError("both response rows need one entry per co-player count")
        values = np.array([self.first, *self.after_defect, *self.after_cooperate])
        if not ((values >= 0) & (values <= 1)).all():
            raise ValueError(f"{self.name}: probabilities must lie in [0, 1]")

    @property
    def n(self) -> int:
        """Group size this strategy is written for."""
        return len(self.after_defect)

    @property
    def table(self) -> np.ndarray:
        """Responses as ``table[own last action][k]`` with 1 = cooperate."""
        return np.array([self.after_defect, self.after_cooperate])


def all_c(n: int) -> MemoryOne:
    """Always cooperate."""
    return MemoryOne("AllC", 1.0, (1.0,) * n, (1.0,) * n)


def all_d(n: int) -> MemoryOne:
    """Always defect."""
    return MemoryOne("AllD", 0.0, (0.0,) * n, (0.0,) * n)


def threshold_tft(n: int, needed: int, generosity: float = 0.0) -> MemoryOne:
    """Cooperate if at least ``needed`` co-players did, else with ``generosity``."""
    row = tuple(1.0 if k >= needed else generosity for k in range(n))
    return MemoryOne(f"TFT{needed}", 1.0, row, row)


def proportional_tft(n: int) -> MemoryOne:
    """Cooperate with the share of co-players who did (the paper's group TFT)."""
    row = tuple(k / (n - 1) for k in range(n))
    return MemoryOne("pTFT", 1.0, row, row)


def all_or_none(n: int) -> MemoryOne:
    """Cooperate after a unanimous round, defect otherwise.

    Win-Stay Lose-Shift for n players (Pinheiro et al. 2014).
    """
    return MemoryOne(
        "AoN",
        1.0,
        tuple(1.0 if k == 0 else 0.0 for k in range(n)),
        tuple(1.0 if k == n - 1 else 0.0 for k in range(n)),
    )


def grim(n: int) -> MemoryOne:
    """Cooperate until anyone, oneself included, defects."""
    return MemoryOne(
        "Grim",
        1.0,
        (0.0,) * n,
        tuple(1.0 if k == n - 1 else 0.0 for k in range(n)),
    )


def zero_determinant(
    game: Game, slope: float, baseline: float, phi: Optional[float] = None
) -> MemoryOne:
    """A strategy that forces a linear relation between payoffs.

    Whatever the co-players do, their average payoff equals ``slope`` times this
    player's payoff plus ``(1 - slope) * baseline`` (Hilbe et al. 2015, whose
    formula is used here). ``phi`` sets how fast that happens; by default the
    largest feasible value.

    Raises:
        ValueError: If no memory-one strategy enforces the relation.
    """
    n = game.n
    k = np.arange(n)
    a = np.array(game.cooperator)
    b = np.array(game.defector)
    b_next = np.append(b[1:], 0.0)  # weighted by zero at k = n - 1
    a_prev = np.insert(a[:-1], 0, 0.0)  # weighted by zero at k = 0
    down = (1 - slope) * (baseline - a) - (n - k - 1) / (n - 1) * (b_next - a)
    up = (1 - slope) * (baseline - b) + k / (n - 1) * (b - a_prev)
    # Cooperate with 1 + phi * down after C and phi * up after D
    if (down > 1e-12).any() or (up < -1e-12).any():
        raise ValueError(
            f"slope {slope} with baseline {baseline} cannot be enforced in {game.name}"
        )
    size = max(np.abs(down).max(), np.abs(up).max())
    if phi is None:
        phi = 1.0 / size
    if phi <= 0 or phi * size > 1 + 1e-12:
        raise ValueError(f"phi must lie in (0, {1.0 / size:.6g}], got {phi}")
    return MemoryOne(
        f"ZD(s={slope:g},l={baseline:g})",
        1.0,
        tuple(np.clip(phi * up, 0, 1)),
        tuple(np.clip(1 + phi * down, 0, 1)),
    )


def pure_strategies(n: int) -> List[MemoryOne]:
    """All ``2 ** (2n)`` deterministic memory-one strategies, first move aside.

    The first move copies the response to full cooperation. It has no effect on
    long-run averages once players make errors.
    """
    if n > 5:
        raise ValueError(f"2**{2 * n} strategies are too many; use n <= 5")
    out = []
    for bits in product((0.0, 1.0), repeat=2 * n):
        name = "".join(str(int(b)) for b in bits[:n])
        name += "|" + "".join(str(int(b)) for b in bits[n:])
        out.append(MemoryOne(name, bits[-1], bits[:n], bits[n:]))
    return out


class GroupResult(NamedTuple):
    """Per-player outcome of a repeated game."""

    payoffs: np.ndarray
    cooperation: np.ndarray


def _with_errors(p, error):
    return np.asarray(p) * (1 - 2 * error) + error


def _check_horizon(error, discount):
    if discount is None and not 0 < error <= 0.5:
        raise ValueError("long-run averages need 0 < error <= 0.5, or a discount < 1")
    if discount is not None and not 0 <= discount < 1:
        raise ValueError(f"discount must lie in [0, 1), got {discount}")
    if not 0 <= error <= 0.5:
        raise ValueError(f"error must lie in [0, 0.5], got {error}")


def _occupancy(transition, start, discount):
    """Average time in each state; works on stacks of chains."""
    size = transition.shape[-1]
    eye = np.eye(size)
    if discount is not None:
        lhs = np.swapaxes(eye - discount * transition, -1, -2)
        return np.linalg.solve(lhs, (1 - discount) * start[..., None])[..., 0]
    # With errors every strategy leaves the same moves possible, so the chains of a
    # stack share their classes. Several games can split them into more than one.
    possible = (transition.reshape(-1, size, size) > 0).any(0)
    count, label = connected_components(possible, connection="strong")
    if count == 1:
        return _stationary(transition)
    leaves = possible & (label[:, None] != label[None, :])
    closed = [c for c in range(count) if not leaves[label == c].any()]
    passing = np.flatnonzero(~np.isin(label, closed))
    # Expected visits to the states that play leaves for good
    inner = transition[..., passing[:, None], passing]
    lhs = np.swapaxes(np.eye(len(passing)) - inner, -1, -2)
    visits = np.linalg.solve(lhs, start[..., passing][..., None])
    time = np.zeros(transition.shape[:-1])
    for c in closed:
        here = np.flatnonzero(label == c)
        enter = (transition[..., passing[:, None], here] * visits).sum((-1, -2))
        chance = start[..., here].sum(-1) + enter
        inside = _stationary(transition[..., here[:, None], here])
        time[..., here] = chance[..., None] * inside
    return time


def _stationary(transition):
    """Stationary distribution: replace one balance equation by normalisation."""
    eye = np.eye(transition.shape[-1])
    lhs = np.swapaxes(eye - transition, -1, -2).copy()
    lhs[..., -1, :] = 1.0
    rhs = np.zeros(transition.shape[:-1] + (1,))
    rhs[..., -1, 0] = 1.0
    return np.linalg.solve(lhs, rhs)[..., 0]


def play_group(
    game: Game,
    group: Sequence[MemoryOne],
    error: float = 0.0,
    discount: Optional[float] = None,
) -> GroupResult:
    """Exact payoffs and cooperation of every player in one group.

    Args:
        game: Stage game.
        group: One strategy per player.
        error: Chance that an intended action flips.
        discount: Continuation probability. ``None`` takes the average over
            infinitely many rounds, which needs ``error > 0`` to be unique.
    """
    n = game.n
    _check_horizon(error, discount)
    if len(group) != n or any(s.n != n for s in group):
        raise ValueError(f"{game.name} needs {n} strategies written for {n} players")
    if n > 12:
        raise ValueError("2**n states is too many beyond n = 12; use play_pairs")
    states = np.array(list(product((0, 1), repeat=n)))
    others = states.sum(1, keepdims=True) - states
    respond = np.stack(
        [
            _with_errors(s.table, error)[states[:, i], others[:, i]]
            for i, s in enumerate(group)
        ],
        axis=1,
    )
    first = _with_errors([s.first for s in group], error)
    choose = np.where(states[None, :, :] == 1, respond[:, None], 1 - respond[:, None])
    transition = choose.prod(2)
    start = np.where(states == 1, first, 1 - first).prod(1)
    time = _occupancy(transition, start, discount)
    return GroupResult(time @ game.table[states, others], time @ states)


class PairResult(NamedTuple):
    """Outcomes for groups with ``m`` players of type A, ``m = 0 .. n``.

    Arrays have shape ``(batch, n + 1)``. Entries for a type that is absent
    (A at ``m = 0``, B at ``m = n``) are NaN.
    """

    payoff_a: np.ndarray
    payoff_b: np.ndarray
    cooperation_a: np.ndarray
    cooperation_b: np.ndarray


def _binomial(count: int, p: np.ndarray) -> np.ndarray:
    """Binomial probabilities, last axis 0..count."""
    j = np.arange(count + 1)
    ways = np.array([comb(count, i) for i in j], dtype=float)
    return ways * p[..., None] ** j * (1 - p[..., None]) ** (count - j)


def _convolve(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    out = np.zeros(x.shape[:-1] + (x.shape[-1] + y.shape[-1] - 1,))
    for i in range(x.shape[-1]):
        out[..., i : i + y.shape[-1]] += x[..., i : i + 1] * y
    return out


def _next_cooperators(count, now, seen, table):
    """Distribution of cooperators next round in a block of equal players.

    ``now`` of the ``count`` players cooperated and ``seen`` players of the whole
    group did.
    """
    batch = table.shape[0]
    stay = _binomial(now, table[:, 1, seen - 1]) if now else np.ones((batch, 1))
    join = (
        _binomial(count - now, table[:, 0, seen])
        if count > now
        else np.ones((batch, 1))
    )
    return _convolve(stay, join)


def play_pairs(
    games: Union[Game, Sequence[Game]],
    a: np.ndarray,
    b: np.ndarray,
    error: float = 0.0,
    discount: Optional[float] = None,
    first_a: Union[float, np.ndarray] = 1.0,
    first_b: Union[float, np.ndarray] = 1.0,
    next_game: Optional[np.ndarray] = None,
) -> PairResult:
    """Exact outcomes for many strategy pairs and every group composition.

    Only the number of cooperators of each type matters, so a group of ``n``
    needs at most ``(n + 2) ** 2 / 4`` states instead of ``2 ** n``.

    Args:
        games: The stage game, or several of the same size for a stochastic game
            in which the players' actions decide which one comes next.
        a: Response tables of the first strategies, shape ``(batch, 2, n)``.
        b: Response tables of the second strategies, same shape.
        error: Chance that an intended action flips.
        discount: Continuation probability, or ``None`` for the long-run average.
        first_a: First-round cooperation of A.
        first_b: First-round cooperation of B.
        next_game: ``next_game[g][j]`` is the index of the game that follows game
            ``g`` when ``j`` players cooperated. Play starts in game 0.
    """
    games = [games] if isinstance(games, Game) else list(games)
    n = games[0].n
    if any(g.n != n for g in games):
        raise ValueError("all games must have the same number of players")
    _check_horizon(error, discount)
    a = _with_errors(np.atleast_3d(a), error)
    b = _with_errors(np.atleast_3d(b), error)
    if a.shape != b.shape or a.shape[1:] != (2, n):
        raise ValueError(f"strategy tables must both have shape (batch, 2, {n})")
    batch = a.shape[0]
    if next_game is None:
        if len(games) > 1:
            raise ValueError("several games need next_game")
        next_game = np.zeros((1, n + 1), dtype=int)
    next_game = np.asarray(next_game)
    if next_game.shape != (len(games), n + 1):
        raise ValueError(f"next_game must have shape ({len(games)}, {n + 1})")
    p_a = np.broadcast_to(_with_errors(first_a, error), (batch,))
    p_b = np.broadcast_to(_with_errors(first_b, error), (batch,))

    out = [np.full((batch, n + 1), np.nan) for _ in range(4)]
    for m in range(n + 1):
        cells = [
            (g, i, j)
            for g in range(len(games))
            for i in range(m + 1)
            for j in range(n - m + 1)
        ]
        block = (m + 1) * (n - m + 1)
        transition = np.zeros((batch, len(cells), len(cells)))
        for row, (g, i, j) in enumerate(cells):
            seen = i + j
            joint = (
                _next_cooperators(m, i, seen, a)[:, :, None]
                * _next_cooperators(n - m, j, seen, b)[:, None, :]
            ).reshape(batch, block)
            at = int(next_game[g, seen]) * block
            transition[:, row, at : at + block] = joint
        start = np.zeros((batch, len(cells)))
        start[:, :block] = (
            _binomial(m, p_a)[:, :, None] * _binomial(n - m, p_b)[:, None, :]
        ).reshape(batch, block)
        time = _occupancy(transition, start, discount)

        g_, i_, j_ = np.array(cells).T
        tables = np.stack([g.table for g in games])
        seen = i_ + j_
        pay_c = tables[g_, 1, np.maximum(seen - 1, 0)]
        pay_d = tables[g_, 0, np.minimum(seen, n - 1)]
        if m:
            out[0][:, m] = time @ ((i_ * pay_c + (m - i_) * pay_d) / m)
            out[2][:, m] = time @ (i_ / m)
        if m < n:
            size = n - m
            out[1][:, m] = time @ ((j_ * pay_c + (size - j_) * pay_d) / size)
            out[3][:, m] = time @ (j_ / size)
    return PairResult(*out)


def tables(strategies: Sequence[MemoryOne]) -> np.ndarray:
    """Stack response tables into the shape :func:`play_pairs` takes."""
    return np.stack([s.table for s in strategies])
