"""One vote for the group, plus something small between two people.

In a group vote nobody can single out a free rider. People rarely meet only in the
group, though: they also do each other favours, and those can be withheld from one
person. In experiments that is enough to keep large groups contributing (`Hauser,
Hendriks, Rand & Nowak 2016 <https://pmc.ncbi.nlm.nih.gov/articles/PMC5093714/>`_).

Here every round has two steps. Everyone first makes one contribution to a public
good of ``n`` players. Then, knowing who contributed, everyone decides separately
for each partner whether to help. A dial, ``share``, says how much of what is at
stake lies in those aimed favours: 0 is the pure group vote, 1 pure pairwise play.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from npdl.social._jit import njit
from npdl.social.evolution import fixation_probability, rare_mutation_distribution


@dataclass(frozen=True)
class LinkedGame:
    """A public good with private favours on the side.

    A player who does everything pays 1 per round: ``1 - share`` into the public
    good and ``share`` in favours, split evenly over its partners.

    Args:
        n: Players sharing the public good.
        multiplier: Contributions are multiplied by this and split among all.
        share: Part of the stakes that can be aimed at one person.
        gain: What a favour is worth to its receiver, per unit of cost.
        partners: Members of the group each player exchanges favours with.
    """

    n: int
    multiplier: float
    share: float
    gain: float = 3.0
    partners: int = 2

    def __post_init__(self):
        if not 1 <= self.partners < self.n:
            raise ValueError(f"partners must lie in 1..{self.n - 1}")
        if not 0 <= self.share <= 1:
            raise ValueError(f"share must lie in [0, 1], got {self.share}")

    @property
    def sacrifice(self) -> float:
        """Net cost of contributing: what is paid minus what comes back."""
        return (1 - self.share) * (1 - self.multiplier / self.n)


def needed_share(n: int, multiplier: float, gain: float) -> float:
    """Share of aimed stakes above which free riding stops paying.

    Suppose everyone contributes and helps those who do. Someone who does neither
    saves the sacrifice but loses the surplus of its favours, ``share * (gain -
    1)``. The two are equal at the value returned. It depends on the group size
    only through the part of a contribution that comes back to its giver.
    """
    lost = max(1 - multiplier / n, 0.0)
    return lost / (gain - 1 + lost)


class LinkedOutcome(NamedTuple):
    """Long-run behaviour of an evolving population in a linked game.

    Attributes:
        contributions: Share of rounds in which players contribute.
        favours: Share of possible favours that they do.
        share: Time each type holds the population.
        types: ``types[i]`` is ``(contributes, rule)``. Bit ``4 * own + 2 * c + h``
            of the rule says whether to help a partner after having helped it
            (``own = 1``) or not, if it contributed this round (``c = 1``) or not,
            and helped last round (``h = 1``) or not.
    """

    contributions: float
    favours: float
    share: np.ndarray
    types: np.ndarray


#: Contribute, and exchange favours only with people who just contributed: help
#: them again if the last exchange was mutual, or start over if neither helped.
GUARDIAN = (1, 0b10000100)


def _favours(first, second, error):
    """How often two partners help each other in the long run.

    ``first`` and ``second`` are arrays of types. Returns how often the first
    helps the second, and the second the first.
    """
    pairs = len(first)

    def helps(types, own, others, other_helped):
        contributes = np.where(others[:, 0] == 1, 1 - error, error)
        wish = np.zeros(pairs)
        for c, weight in ((0, 1 - contributes), (1, contributes)):
            bit = 4 * own + 2 * c + other_helped
            wish += weight * ((types[:, 1] >> bit) & 1)
        return wish * (1 - 2 * error) + error

    chain = np.empty((pairs, 4, 4))
    for state in range(4):
        a, b = state >> 1, state & 1
        p = helps(first, a, second, b)
        q = helps(second, b, first, a)
        joint = [(1 - p) * (1 - q), (1 - p) * q, p * (1 - q), p * q]
        chain[:, state] = np.stack(joint, axis=1)
    lhs = np.swapaxes(np.eye(4) - chain, 1, 2).copy()
    lhs[:, -1] = 1
    rhs = np.zeros((pairs, 4, 1))
    rhs[:, -1] = 1
    time = np.linalg.solve(lhs, rhs)[..., 0]
    return time[:, 2] + time[:, 3], time[:, 1] + time[:, 3]


@lru_cache(maxsize=8)
def _meetings(error, linked):
    """Every type, and how often each helps each other type and a guardian.

    None of this depends on the payoffs, so a sweep over games computes it once.
    """
    rules = [
        rule
        for rule in range(256)
        if linked or all((rule >> s) & 1 == (rule >> (s + 2)) & 1 for s in (0, 1, 4, 5))
    ]
    types = np.array([(c, rule) for c in (0, 1) for rule in rules])
    count = len(types)
    gives = np.empty((count, count))
    i, j = np.triu_indices(count)
    gives[i, j], gives[j, i] = _favours(types[i], types[j], error)
    with_guard = _favours(types, np.array([GUARDIAN] * count), error)
    found = (types, gives, *with_guard)
    for table in found:
        table.setflags(write=False)
    return found


#: Resident types whose invasions are computed together
_ROWS = 16


def evolve_linked(
    game: LinkedGame,
    error: float = 0.01,
    size: int = 100,
    beta: float = 5.0,
    linked: bool = True,
    guardians: float = 0.0,
) -> LinkedOutcome:
    """Evolve ways of contributing and helping under rare mutation, exactly.

    A type always or never contributes and has one of the 256 rules that answer
    the last favours between two partners and what the partner contributed.

    Args:
        game: The linked game.
        error: Chance that any single decision flips.
        size: Population size.
        beta: Selection strength of the Fermi rule.
        linked: If false, favours can only answer favours, as when contributions
            stay hidden. That leaves 16 of the 256 rules.
        guardians: Share of the population that always acts as a ``GUARDIAN``
            and never copies anyone. The outcome describes everybody else.
    """
    if not 0 < error < 0.5:
        raise ValueError(f"error must lie in (0, 0.5), got {error}")
    if size < game.n:
        raise ValueError("the population must be able to fill a group")
    fixed = round(guardians * size)
    if not 0 <= fixed <= size - 2:
        raise ValueError("guardians must leave at least two players to evolve")
    types, gives, helped_guard, helped_by_guard = _meetings(error, linked)
    count = len(types)
    # Favours: worth ``gain`` to the receiver, for ``share`` spread over partners
    private = game.share * (game.gain * gives.T - gives)
    rate = np.where(types[:, 0] == 1, 1 - error, error)
    # Other members' contributions, per member
    pool = game.multiplier * (1 - game.share) / game.n * (game.n - 1) * rate
    alone = -game.sacrifice * rate

    # A co-player is a random other member of the population, so expected payoffs
    # only depend on how many of them are mutants. Row i, column j: j invades i
    free = size - fixed
    mutants = np.arange(1, free)
    others = size - 1
    with_guard = game.share * (game.gain * helped_by_guard - helped_guard)
    with_guard += (
        game.multiplier * (1 - game.share) / game.n * (game.n - 1) * (1 - error)
    )
    base = alone + fixed / others * with_guard
    met = pool[None, :] + private  # met[i, j]: what i gets from meeting j
    same = np.diag(met)
    fixation = np.empty((count, count))
    for at in range(0, count, _ROWS):  # few rows at a time, to stay in the cache
        rows = slice(at, at + _ROWS)
        pi_mutant = (
            base[:, None]
            + ((mutants - 1) * same[:, None] + (free - mutants) * met.T[rows, :, None])
            / others
        )
        pi_resident = (
            base[rows, None, None]
            + (
                mutants * met[rows, :, None]
                + (free - mutants - 1) * same[rows, None, None]
            )
            / others
        )
        fixation[rows] = fixation_probability(pi_mutant, pi_resident, beta)
    share = rare_mutation_distribution(fixation)
    # Partners are guardians or players of the resident's own type
    favours = ((free - 1) * np.diag(gives) + fixed * helped_guard) / others
    return LinkedOutcome(float(share @ rate), float(share @ favours), share, types)


@njit(cache=True)
def _learn_linked(
    n, m, back, paid, cost, worth, rate, explore, discount, rounds, skip, rng
):
    # Contributing: own last contribution and how many partners helped
    public = rng.random((n, 2 * (m + 1), 2)) * 0.01
    # Helping: my last favour, the partner's, and whether it contributed now
    private = rng.random((n, m, 8, 2)) * 0.01
    partner = np.empty((n, m), dtype=np.int64)
    back_at = np.empty((n, m), dtype=np.int64)
    for i in range(n):
        for a in range(m):
            # Neighbours on a ring, nearest first: +1, -1, +2, -2, ...
            step = a // 2 + 1
            partner[i, a] = (i + step) % n if a % 2 == 0 else (i - step) % n
            back_at[i, a] = a + 1 if a % 2 == 0 else a - 1
    if m == n - 1:
        for i in range(n):
            for a in range(m):
                partner[i, a] = (i + a + 1) % n
                back_at[i, a] = n - 2 - a
    given = np.zeros((n, m), dtype=np.int64)
    put = np.zeros(n, dtype=np.int64)
    seen = np.zeros(n, dtype=np.int64)
    stage = np.zeros((n, m), dtype=np.int64)
    before = np.zeros((n, m), dtype=np.int64)
    reward = np.zeros((n, m))
    first = True
    contributed = 0
    favoured = 0
    for t in range(rounds):
        total = 0
        for i in range(n):
            s = seen[i]
            greedy = 1 if public[i, s, 1] > public[i, s, 0] else 0
            put[i] = 1 - greedy if rng.random() < explore / 2 else greedy
            total += put[i]
        for i in range(n):
            for a in range(m):
                j, b = partner[i, a], back_at[i, a]
                stage[i, a] = 4 * given[i, a] + 2 * given[j, b] + put[j]
        # The favour of last round is judged by the situation it led to
        if not first:
            for i in range(n):
                for a in range(m):
                    s, g, now = before[i, a], given[i, a], stage[i, a]
                    best = max(private[i, a, now, 0], private[i, a, now, 1])
                    old = private[i, a, s, g]
                    target = reward[i, a] + discount * best
                    private[i, a, s, g] = old + rate * (target - old)
        first = False
        done = 0
        for i in range(n):
            for a in range(m):
                s = stage[i, a]
                before[i, a] = s
                greedy = 1 if private[i, a, s, 1] > private[i, a, s, 0] else 0
                given[i, a] = 1 - greedy if rng.random() < explore / 2 else greedy
                done += given[i, a]
        for i in range(n):
            helped = 0
            helps = 0
            for a in range(m):
                came = given[partner[i, a], back_at[i, a]]
                helped += came
                helps += given[i, a]
                reward[i, a] = (1 - discount) * (worth * came - cost * given[i, a])
            # The whole payoff of the round, favours done included
            earned = back * total - paid * put[i] + worth * helped
            earned -= cost * helps
            after = put[i] * (m + 1) + helped
            best = max(public[i, after, 0], public[i, after, 1])
            target = (1 - discount) * earned + discount * best
            old = public[i, seen[i], put[i]]
            public[i, seen[i], put[i]] = old + rate * (target - old)
            seen[i] = after
        if t >= skip:
            contributed += total
            favoured += done
    counted = rounds - skip
    return contributed / (counted * n), favoured / (counted * n * m)


def learn_linked(
    game: LinkedGame,
    rate: float = 0.1,
    explore: float = 0.1,
    discount: float = 0.9,
    rounds: int = 1_000_000,
    seed: int = 0,
):
    """Let independent Q-learners play a linked game for a long time.

    Each learner has one table for contributing, which sees its own last
    contribution and how many partners helped, and one per partner for helping,
    which sees both last favours and whether the partner has just contributed.
    Partners are ring neighbours, or everyone if ``partners`` is ``n - 1``.

    Returns:
        Share of contributions and of favours, leaving out the first tenth.
    """
    m = game.partners
    if m % 2 and m != game.n - 1:
        raise ValueError("partners must be even, or everyone in the group")
    paid = 1 - game.share
    return _learn_linked(
        game.n,
        m,
        game.multiplier * paid / game.n,
        paid,
        game.share / m,
        game.gain * game.share / m,
        rate,
        explore,
        discount,
        rounds,
        rounds // 10,
        np.random.default_rng(seed),
    )
