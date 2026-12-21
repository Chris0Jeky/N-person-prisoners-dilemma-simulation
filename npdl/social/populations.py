"""Evolution in a large population that never stops experimenting.

:mod:`npdl.social.evolution` assumes that mutations are rare, so that at most two
strategies ever meet. That is exact but leaves out large populations in which
many strategies live side by side. For two players that difference is decisive:
with a thousand players and one mutation in a hundred copies, plain imitation
finds the best payoff of almost every dilemma (`"Simple evolution drives direct
reciprocity to maximum payoff in social dilemmas"
<https://arxiv.org/abs/2608.06147>`_).

This module runs the same process for groups of any size. Every generation the
population splits into random groups, each group plays the repeated game with
its members' memory-one strategies, and players copy better ones or mutate.
"""

from typing import NamedTuple

import numpy as np

from npdl.social._jit import njit
from npdl.social.games import Game


class PopulationResult(NamedTuple):
    """Course of one evolving population.

    Attributes:
        cooperation: Mean cooperation rate per window of generations.
        payoff: Mean payoff per window, scaled so that 0 is full defection and 1
            full cooperation.
        strategy: ``strategy[own last move, k]`` is the mean chance of
            cooperating, averaged over players and the second half of the run.
    """

    cooperation: np.ndarray
    payoff: np.ndarray
    strategy: np.ndarray


#: Groups whose outcome is remembered. A power of two.
_REMEMBERED = 1 << 16


@njit(cache=True)
def _stationary(chain, share):
    """Stationary distribution by state reduction, stable for tiny error rates."""
    size = len(share)
    for last in range(size - 1, 0, -1):
        leaving = 0.0
        for j in range(last):
            leaving += chain[last, j]
        for i in range(last):
            enter = chain[i, last] / leaving
            chain[i, last] = enter
            for j in range(last):
                chain[i, j] += enter * chain[last, j]
    share[0] = 1.0
    total = 1.0
    for j in range(1, size):
        share[j] = 0.0
        for i in range(j):
            share[j] += share[i] * chain[i, j]
        total += share[j]
    for j in range(size):
        share[j] /= total


@njit(cache=True)
def _group_play(strategies, pay, earned, helped, chain, share):
    """Long-run payoff and cooperation of each member of one group.

    ``chain`` and ``share`` are work space for the ``2 ** n`` joint moves.
    """
    n = strategies.shape[0]
    states = 1 << n
    for s in range(states):
        total = 0
        for i in range(n):
            total += (s >> i) & 1
        # Joint distribution of n independent moves, built one player at a time
        chain[s, 0] = 1.0
        filled = 1
        for i in range(n):
            own = (s >> i) & 1
            chance = strategies[i, own * n + total - own]
            for m in range(filled):
                chain[s, m + filled] = chain[s, m] * chance
                chain[s, m] *= 1 - chance
            filled *= 2
    _stationary(chain, share)
    for i in range(n):
        earned[i] = 0.0
        helped[i] = 0.0
    for s in range(states):
        total = 0
        for i in range(n):
            total += (s >> i) & 1
        for i in range(n):
            own = (s >> i) & 1
            earned[i] += share[s] * pay[own, total - own]
            helped[i] += share[s] * own


@njit(cache=True)
def _evolve(population, pay, beta, mutation, error, corner, generations, window, rng):
    size, genes = population.shape
    n = genes // 2
    windows = generations // window
    cooperation = np.zeros(windows)
    payoff = np.zeros(windows)
    mean = np.zeros(genes)
    fitness = np.zeros(size)
    group = np.zeros((n, genes))
    order = np.arange(size)
    following = population.copy()
    # Every strategy gets a number when it appears, and copies keep it. Copying
    # makes most groups repeats of earlier ones, so outcomes are remembered by the
    # sorted numbers of the members. A new group replaces the one in its place.
    number = np.arange(size)
    next_number = np.arange(size)
    unused = size
    known = np.full((_REMEMBERED, n), -1)
    known_earned = np.zeros((_REMEMBERED, n))
    known_helped = np.zeros((_REMEMBERED, n))
    who = np.zeros(n, dtype=np.int64)
    chain = np.zeros((1 << n, 1 << n))
    share = np.zeros(1 << n)
    kept = 0
    for t in range(windows * window):
        for i in range(size - 1, 0, -1):
            j = int(rng.random() * (i + 1))
            order[i], order[j] = order[j], order[i]
        for g in range(size // n):
            for i in range(n):
                one = order[g * n + i]
                at = i
                while at > 0 and number[who[at - 1]] > number[one]:
                    who[at] = who[at - 1]
                    at -= 1
                who[at] = one
            place = 0
            for i in range(n):
                place = (place * 1000003 + number[who[i]]) & 0x7FFFFFFFFFFF
            place = (place ^ (place >> 17)) & (_REMEMBERED - 1)
            seen = True
            for i in range(n):
                seen = seen and known[place, i] == number[who[i]]
            if not seen:
                for i in range(n):
                    known[place, i] = number[who[i]]
                    for a in range(genes):
                        group[i, a] = population[who[i], a]
                _group_play(
                    group, pay, known_earned[place], known_helped[place], chain, share
                )
            for i in range(n):
                fitness[who[i]] = known_earned[place, i]
                cooperation[t // window] += known_helped[place, i]
                payoff[t // window] += known_earned[place, i]
        if t >= windows * window // 2:
            kept += 1
            for i in range(size):
                for a in range(genes):
                    mean[a] += population[i, a]
        for i in range(size):
            if rng.random() < mutation:
                for a in range(genes):
                    u = rng.random()
                    if u < corner:
                        following[i, a] = error
                    elif u < 2 * corner:
                        following[i, a] = 1 - error
                    else:
                        following[i, a] = error + (1 - 2 * error) * rng.random()
                next_number[i] = unused
                unused += 1
                continue
            j = int(rng.random() * size)
            luck = rng.random()
            model = i
            if number[j] != number[i] and luck < 1 / (
                1 + np.exp(-beta * (fitness[j] - fitness[i]))
            ):
                model = j
            if next_number[i] != number[model]:
                next_number[i] = number[model]
                for a in range(genes):
                    following[i, a] = population[model, a]
        population, following = following, population
        number, next_number = next_number, number
    cooperation /= window * size
    payoff /= window * size
    return cooperation, payoff, mean / (max(kept, 1) * size)


def evolve_population(
    game: Game,
    size: int = 1000,
    mutation: float = 0.01,
    beta: float = 5.0,
    error: float = 1e-4,
    corner: float = 1 / 3,
    generations: int = 100_000,
    window: int = 1000,
    seed: int = 0,
    start: str = "random",
) -> PopulationResult:
    """Evolve memory-one strategies in a population with standing variety.

    Each generation every player plays the endlessly repeated game once, in a
    random group. Then each player mutates with chance ``mutation`` or compares
    itself with a random other and copies it with the Fermi probability.

    Args:
        game: Stage game.
        size: Players; a multiple of ``game.n``.
        mutation: Chance per player and generation of a new random strategy.
        beta: Selection strength on payoffs scaled as in the result, where full
            defection earns 0 and full cooperation 1.
        error: Strategies answer with probabilities between ``error`` and
            ``1 - error``.
        corner: Chance that an entry of a new strategy is ``error``, and the
            same for ``1 - error``. Otherwise it is uniform.
        generations: Generations to run.
        window: Generations averaged into one point of the result.
        seed: Seed for everything random.
        start: ``"random"`` strategies, or ``"defect"`` for a population in which
            everyone always defects.
    """
    n = game.n
    if size % n:
        raise ValueError(f"size must be a multiple of {n}, got {size}")
    if not 0 < error < 0.5 or not 0 <= corner <= 0.5:
        raise ValueError("error must lie in (0, 0.5) and corner in [0, 0.5]")
    if not 1 <= window <= generations:
        raise ValueError("generations must cover at least one window")
    low, high = game.defector[0], game.cooperator[-1]
    if high <= low:
        raise ValueError("full cooperation must pay more than full defection")
    pay = (game.table - low) / (high - low)
    rng = np.random.default_rng(seed)
    if start not in ("random", "defect"):
        raise ValueError(f"start must be 'random' or 'defect', got {start!r}")
    kind = rng.random((size, 2 * n))
    population = error + (1 - 2 * error) * rng.random((size, 2 * n))
    population[kind < corner] = error
    population[kind > 1 - corner] = 1 - error
    if start == "defect":
        population[:] = error
    cooperation, payoff, mean = _evolve(
        population, pay, beta, mutation, error, corner, generations, window, rng
    )
    return PopulationResult(cooperation, payoff, mean.reshape(2, n))
