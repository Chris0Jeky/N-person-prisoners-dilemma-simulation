"""Evolution of behaviour in finite, well-mixed populations.

Groups of ``n`` are drawn at random from ``size`` individuals, and behaviour that
earns more spreads by one of two rules. Under the Fermi rule an individual copies
another with a probability that grows with the payoff difference. In a Moran
process individuals reproduce in proportion to fitness. When exploration is rare
the population is almost always uniform, and its long-run composition follows
from the chance that a single mutant takes over (its fixation probability).
"""

from math import comb
from typing import Callable, NamedTuple, Optional, Sequence, Union

import numpy as np
from scipy.special import logsumexp

from npdl.social.games import Game
from npdl.social.repeated import play_pairs


def hypergeometric(size: int, marked: int, draws: int) -> np.ndarray:
    """P(k marked among ``draws`` taken without replacement), k = 0..draws."""
    ways = [comb(marked, k) * comb(size - marked, draws - k) for k in range(draws + 1)]
    return np.array(ways, dtype=float) / comb(size, draws)


def expected_payoffs(group_a, group_b, size: int):
    """Mean payoffs when groups are drawn at random from the population.

    Args:
        group_a: ``(..., n + 1)`` payoffs of an A player in a group with ``m``
            A players. Entry 0 is ignored.
        group_b: The same for a B player. Entry ``n`` is ignored.
        size: Population size.

    Returns:
        ``(pi_a, pi_b)`` with last axis ``j = 1 .. size - 1``, the number of A
        players in the population.
    """
    group_a, group_b = np.array(group_a), np.array(group_b)
    n = group_a.shape[-1] - 1
    group_a[..., 0] = group_b[..., n] = 0.0
    if size < n:
        raise ValueError(f"population of {size} cannot fill groups of {n}")
    for_a = np.stack(
        [hypergeometric(size - 1, j - 1, n - 1) for j in range(1, size)], axis=1
    )
    for_b = np.stack(
        [hypergeometric(size - 1, j, n - 1) for j in range(1, size)], axis=1
    )
    return group_a[..., 1:] @ for_a, group_b[..., :n] @ for_b


def fixation_probability(
    pi_mutant, pi_resident, selection: float, rule: str = "fermi"
) -> np.ndarray:
    """Chance that one mutant takes over, given payoffs at every mutant count.

    Args:
        pi_mutant: Mutant payoffs, last axis ``j = 1 .. size - 1`` mutants.
        pi_resident: Resident payoffs at the same counts.
        selection: ``beta`` in the Fermi rule. For ``"moran"`` the weight ``s``
            of the game in the fitness ``1 - s + s * payoff``.
        rule: ``"fermi"`` or ``"moran"``.
    """
    pi_mutant, pi_resident = np.asarray(pi_mutant), np.asarray(pi_resident)
    if rule == "fermi":
        drop = -selection * (pi_mutant - pi_resident)
    elif rule == "moran":
        fit_mutant = 1 - selection + selection * pi_mutant
        fit_resident = 1 - selection + selection * pi_resident
        if (fit_mutant <= 0).any() or (fit_resident <= 0).any():
            raise ValueError("fitness must stay positive; use weaker selection")
        drop = np.log(fit_resident) - np.log(fit_mutant)
    else:
        raise ValueError(f"unknown rule {rule!r}; use 'fermi' or 'moran'")
    # 1 / (1 + sum of exp(steps)), scaled by the largest term against overflow
    steps = np.cumsum(drop, axis=-1, dtype=float)
    top = np.maximum(steps.max(-1, keepdims=True), 0.0)
    steps -= top
    alone = np.exp(-top[..., 0])
    return alone / (alone + np.exp(steps, out=steps).sum(-1))


def rare_mutation_distribution(fixation: np.ndarray) -> np.ndarray:
    """Share of time spent in each uniform population when mutations are rare.

    Args:
        fixation: ``fixation[i][j]`` is the chance that one ``j`` mutant takes
            over a population of ``i``. The diagonal is ignored.
    """
    types = len(fixation)
    flow = np.array(fixation, dtype=float) / (types - 1)
    np.fill_diagonal(flow, 0.0)
    np.fill_diagonal(flow, 1 - flow.sum(1))
    lhs = (np.eye(types) - flow).T
    lhs[-1] = 1.0
    rhs = np.zeros(types)
    rhs[-1] = 1.0
    share = np.linalg.solve(lhs, rhs)
    return np.clip(share, 0, None) / np.clip(share, 0, None).sum()


#: Payoffs by type from the number of group members of each type.
GroupPayoff = Callable[[Sequence[int]], np.ndarray]


def evolve_types(
    group_payoff: GroupPayoff,
    types: int,
    n: int,
    size: int,
    selection: float,
    rule: str = "fermi",
) -> np.ndarray:
    """Rare-mutation distribution for any set of behavioural types.

    ``group_payoff`` receives how many players of each type are in the group and
    returns one payoff per type. Only groups with two types are needed.
    """
    fixation = np.zeros((types, types))
    for resident in range(types):
        for mutant in range(types):
            if mutant == resident:
                continue
            table = np.zeros((2, n + 1))
            for m in range(n + 1):
                counts = [0] * types
                counts[mutant], counts[resident] = m, n - m
                payoffs = group_payoff(counts)
                table[:, m] = payoffs[mutant], payoffs[resident]
            pi_mutant, pi_resident = expected_payoffs(table[0], table[1], size)
            fixation[resident, mutant] = fixation_probability(
                pi_mutant, pi_resident, selection, rule
            )
    return rare_mutation_distribution(fixation)


class RepeatedOutcome(NamedTuple):
    """Long-run behaviour of an evolving population of repeated-game players."""

    share: np.ndarray
    cooperation: float
    self_cooperation: np.ndarray


def evolve_repeated(
    games: Union[Game, Sequence[Game]],
    strategies: np.ndarray,
    size: int = 100,
    beta: float = 1.0,
    error: float = 0.01,
    discount: Optional[float] = None,
    first: Union[float, np.ndarray] = 1.0,
    next_game: Optional[np.ndarray] = None,
    chunk: int = 4096,
) -> RepeatedOutcome:
    """Evolve memory-one strategies under rare mutation, without sampling.

    Args:
        games: Stage game, or several for a stochastic game (see ``next_game``).
        strategies: Response tables, shape ``(strategies, 2, n)``.
        size: Population size.
        beta: Selection strength of the Fermi rule.
        error: Chance that an intended action flips.
        discount: Continuation probability, or ``None`` for long-run averages.
        first: First-round cooperation, one value or one per strategy.
        next_game: See :func:`npdl.social.repeated.play_pairs`.
        chunk: Strategy pairs solved at once.

    Returns:
        Share of time each strategy holds the population, the resulting mean
        cooperation rate, and each strategy's cooperation with itself.
    """
    strategies = np.asarray(strategies, dtype=float)
    count, _, n = strategies.shape
    first = np.broadcast_to(np.asarray(first, dtype=float), (count,))

    def play(a, b, first_a, first_b):
        return play_pairs(games, a, b, error, discount, first_a, first_b, next_game)

    alone = play(strategies, strategies, first, first)
    self_cooperation = alone.cooperation_a[:, n]

    fixation = np.zeros((count, count))
    rows, cols = np.triu_indices(count, 1)
    for at in range(0, len(rows), chunk):
        i, j = rows[at : at + chunk], cols[at : at + chunk]
        pair = play(strategies[i], strategies[j], first[i], first[j])
        pi_i, pi_j = expected_payoffs(pair.payoff_a, pair.payoff_b, size)
        fixation[j, i] = fixation_probability(pi_i, pi_j, beta)
        # The same payoffs seen from j's side, by the number of j players
        fixation[i, j] = fixation_probability(pi_j[:, ::-1], pi_i[:, ::-1], beta)
    share = rare_mutation_distribution(fixation)
    return RepeatedOutcome(share, float(share @ self_cooperation), self_cooperation)


class PopulationChain(NamedTuple):
    """Exact dynamics of a population of cooperators and defectors."""

    gradient: np.ndarray
    distribution: np.ndarray

    @property
    def cooperation(self) -> float:
        """Long-run mean share of cooperators."""
        shares = np.arange(len(self.distribution)) / (len(self.distribution) - 1)
        return float(self.distribution @ shares)


def population_chain(
    game: Game, size: int, beta: float, mutation: float
) -> PopulationChain:
    """Solve the birth-death chain of cooperators in a one-shot game exactly.

    ``gradient[k]`` is the chance of gaining minus losing a cooperator at ``k``
    cooperators without mutation. ``distribution[k]`` is the long-run
    probability of ``k`` cooperators with it.
    """
    if not 0 < mutation <= 1:
        raise ValueError("mutation must lie in (0, 1] for a unique distribution")
    n = game.n
    group_c = np.concatenate([[0.0], game.cooperator])
    group_d = np.concatenate([game.defector, [0.0]])
    pi_c, pi_d = expected_payoffs(group_c, group_d, size)
    k = np.arange(1, size)
    mix = k / size * (size - k) / (size - 1)
    up = mix / (1 + np.exp(-beta * (pi_c - pi_d)))
    down = mix / (1 + np.exp(beta * (pi_c - pi_d)))
    gradient = np.concatenate([[0.0], up - down, [0.0]])

    every = np.arange(size + 1)
    gain = (1 - mutation) * np.concatenate([[0.0], up, [0.0]])
    gain += mutation * (size - every) / size
    lose = (1 - mutation) * np.concatenate([[0.0], down, [0.0]])
    lose += mutation * every / size
    log_weight = np.concatenate([[0.0], np.cumsum(np.log(gain[:-1] / lose[1:]))])
    return PopulationChain(gradient, np.exp(log_weight - logsumexp(log_weight)))
