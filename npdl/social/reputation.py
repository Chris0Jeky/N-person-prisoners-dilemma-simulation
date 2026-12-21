"""Group games in which people act on each other's reputation.

Everyone is seen as good or bad. A player makes one move for the whole group,
knowing its own standing and how many co-players are good, and everyone judges
that move by a shared *norm*. A norm and a way of acting are stable together if
no other way of acting earns more once the norm is in force.

This is the model of `"Indirect reciprocity beyond pairwise interactions"
<https://arxiv.org/abs/2604.25175>`_, with its counts of stable norms reproduced in the tests. There are ``2 ** (4n)``
norms and ``2 ** (2n)`` ways of acting. :func:`stable_norms` checks every pair for
groups of two and three, and every pair of a simple kind for larger groups.

Actions and norms are integers whose bits are read as follows. With
``s = own * n + good``, where ``own`` is 1 for a good standing and ``good`` counts
the good co-players, bit ``s`` of ``acts`` says whether to cooperate. Bit
``2 * s + move`` of ``norm`` says whether making ``move`` there looks good.
"""

from math import comb
from typing import NamedTuple

import numpy as np

from npdl.social._jit import njit

#: Payoff differences below this are lost in rounding. They belong to alternatives
#: that differ only in situations which practically never come up.
TIE = 1e-11


class StableNorms(NamedTuple):
    """Every pair of norm and actions that no other way of acting can invade.

    Attributes:
        players: Group size.
        fair: Whether judgement errs towards good and bad equally often.
        norm: Norms as integers.
        acts: Ways of acting as integers.
        cooperation: How often members cooperate.
        need: The pair is stable if the multiplier lies above this value,
        limit: and below this one (infinite for most).
    """

    players: int
    fair: bool
    norm: np.ndarray
    acts: np.ndarray
    cooperation: np.ndarray
    need: np.ndarray
    limit: np.ndarray

    def at(self, multiplier: float) -> "StableNorms":
        """The pairs that are stable at one multiplier, each wording once.

        If judgement errs equally often both ways, swapping the words good and
        bad gives a pair that describes the same society. Only one of the two is
        then kept.
        """
        keep = (self.need < multiplier) & (multiplier < self.limit)
        if not self.fair:
            return self._only(np.flatnonzero(keep))
        pairs = list(zip(self.norm[keep].tolist(), self.acts[keep].tolist()))
        present = set(pairs)
        among_good = 2 * self.players - 1

        def rank(pair):
            # Prefer the wording in which a good player among good ones cooperates
            return (pair[1] >> among_good) & 1, pair

        once = np.array(
            [
                (twin := _mirror(self.players, *pair)) not in present
                or rank(pair) >= rank(twin)
                for pair in pairs
            ],
            dtype=bool,
        )
        return self._only(np.flatnonzero(keep)[once])

    def _only(self, rows) -> "StableNorms":
        return StableNorms(self.players, self.fair, *(x[rows] for x in self[2:]))


@njit(cache=True)
def _looks_good(norm, acts, n, slip, blur_good, blur_bad, out):
    """Chance to look good after acting in each situation."""
    keep = 1 - blur_good - blur_bad
    for s in range(2 * n):
        after_defect = (norm >> (2 * s)) & 1
        if (acts >> s) & 1:
            after = (1 - slip) * ((norm >> (2 * s + 1)) & 1) + slip * after_defect
        else:
            after = after_defect
        out[s] = keep * after + blur_good


@njit(cache=True)
def _mix(looks, n, good, ways):
    """Expected judgement of a good and of a bad player among co-players."""
    from_good = 0.0
    from_bad = 0.0
    for k in range(n):
        chance = ways[k] * good**k * (1 - good) ** (n - 1 - k)
        from_good += chance * looks[n + k]
        from_bad += chance * looks[k]
    return from_good, from_bad


@njit(cache=True)
def _standing(looks, n, ways):
    """Highest share of good players at which reputations stand still."""

    # From everyone good, the share falls to the first rest point below
    def drift(good):
        a, b = _mix(looks, n, good, ways)
        return good * a + (1 - good) * b - good

    high = 1.0
    if drift(high) >= 0:
        return high
    # Look more closely near 1, where rare errors put rest points close together
    for i in range(1, 97):
        low = 1 - 10.0 ** (-6 * (1 - i / 96))
        if drift(low) >= 0:
            for _ in range(48):
                middle = 0.5 * (low + high)
                if drift(middle) >= 0:
                    low = middle
                else:
                    high = middle
            return 0.5 * (low + high)
        high = low
    return 0.0


@njit(cache=True)
def _cooperates(acts, n, own, others, odd, ways, slip):
    """Chance to cooperate beside ``n - 2`` equal co-players and one other.

    ``own``, ``others`` and ``odd`` are chances of a good standing.
    """
    total = 0.0
    for k in range(n - 1):
        chance = ways[k] * others**k * (1 - others) ** (n - 2 - k)
        for last in range(2):
            weight = chance * (odd if last else 1 - odd)
            total += weight * own * ((acts >> (n + k + last)) & 1)
            total += weight * (1 - own) * ((acts >> (k + last)) & 1)
    return (1 - slip) * total


@njit(cache=True)
def _need(norm, acts, n, slip, blur_good, blur_bad, all_ways, few_ways, limit, looks):
    """Multiplier above which no mutant does better; ``inf`` if there is none."""
    _looks_good(norm, acts, n, slip, blur_good, blur_bad, looks)
    good = _standing(looks, n, all_ways)
    alone = _cooperates(acts, n, good, good, good, few_ways, slip)
    floor = 1.0
    ceiling = np.inf
    # Defectors first: they rule out most pairs
    for mutant in range(1 << (2 * n)):
        if mutant == acts:
            continue
        _looks_good(norm, mutant, n, slip, blur_good, blur_bad, looks)
        up, down = _mix(looks, n, good, all_ways)
        standing = down / (1 - up + down)
        helped = _cooperates(acts, n, good, good, standing, few_ways, slip)
        helps = _cooperates(mutant, n, standing, good, good, few_ways, slip)
        # Resident r * alone - alone; mutant r * mean cooperation - helps
        slope = alone - ((n - 1) * helped + helps) / n
        gap = alone - helps
        if abs(slope) < TIE and abs(gap) < TIE:
            continue
        if slope > 1e-12:
            floor = max(floor, gap / slope)
        elif slope < -1e-12:
            ceiling = min(ceiling, gap / slope)
        elif gap > 0:
            return alone, np.inf, 0.0
        if floor >= limit or floor >= ceiling:
            return alone, np.inf, 0.0
    return alone, floor, ceiling


@njit(cache=True)
def _search(norms, acts_list, n, slip, blur_good, blur_bad, all_ways, few_ways, found):
    looks = np.zeros(2 * n)
    count = 0
    for norm in norms:
        for acts in acts_list:
            alone, floor, ceiling = _need(
                norm, acts, n, slip, blur_good, blur_bad, all_ways, few_ways, n, looks
            )
            if floor < n:
                if count < len(found):
                    found[count, 0] = norm
                    found[count, 1] = acts
                    found[count, 2] = alone
                    found[count, 3] = floor
                    found[count, 4] = ceiling
                count += 1
    return count


def _mirror(n: int, norm: int, acts: int):
    """The same pair with the words good and bad swapped."""
    other_norm = other_acts = 0
    for own in (0, 1):
        for good in range(n):
            here, there = own * n + good, (1 - own) * n + n - 1 - good
            other_acts |= ((acts >> here) & 1) << there
            for move in (0, 1):
                seen = (norm >> (2 * here + move)) & 1
                other_norm |= (1 - seen) << (2 * there + move)
    return other_norm, other_acts


def _coarse(n: int):
    """Norms and actions that only ask whether *every* co-player is good."""
    situations = [
        (own, [own * n + good for good in range(n) if (good == n - 1) == every])
        for own in (0, 1)
        for every in (False, True)
    ]
    norms, acts = [], []
    for bits in range(256):
        norm = 0
        for i, (_, cells) in enumerate(situations):
            for move in (0, 1):
                if (bits >> (2 * i + move)) & 1:
                    norm |= sum(1 << (2 * s + move) for s in cells)
        norms.append(norm)
    for bits in range(1, 16):
        acts.append(
            sum(
                1 << s
                for i, (_, cells) in enumerate(situations)
                if (bits >> i) & 1
                for s in cells
            )
        )
    return norms, acts


def stable_norms(
    n: int,
    slip: float = 0.02,
    blur_good: float = 0.02,
    blur_bad: float = 0.02,
    coarse: bool = False,
) -> StableNorms:
    """Find every norm that keeps some way of acting stable in a public goods game.

    Players pay 1 to add ``r`` to a pool that all ``n`` share. A pair is stable at
    ``r`` if every other way of acting that differs measurably (see ``TIE``) earns
    less when it is rare. Never
    cooperating is stable under every norm and is left out.

    Args:
        n: Group size. The full search is meant for 2 and 3: it grows as
            ``2 ** (6n)``.
        slip: Chance that a player who means to cooperate fails to.
        blur_good: Chance to look good whatever one did.
        blur_bad: Chance to look bad whatever one did.
        coarse: Only consider norms and actions that ask whether all co-players
            are good, not how many. Mutants may still use the full count. This
            works for groups of up to about eight.
    """
    if n < 2:
        raise ValueError(f"a group needs at least two players, got {n}")
    if n > (8 if coarse else 3):
        raise ValueError(f"the search is too large for n={n}; try coarse=True, n <= 8")
    if min(slip, blur_good, blur_bad) < 0 or slip > 1 or blur_good + blur_bad >= 1:
        raise ValueError("error rates must be chances, and judgement must carry signal")
    if blur_good + blur_bad == 0:
        raise ValueError("some judgement error is needed for unique reputations")
    all_ways = np.array([comb(n - 1, k) for k in range(n)], dtype=float)
    few_ways = np.array([comb(n - 2, k) for k in range(n - 1)], dtype=float)
    norms, acts = (
        _coarse(n) if coarse else (range(1 << (4 * n)), range(1, 1 << (2 * n)))
    )
    found = np.zeros((len(norms) * len(acts), 5))
    count = _search(
        np.array(norms, dtype=np.int64),
        np.array(acts, dtype=np.int64),
        n,
        slip,
        blur_good,
        blur_bad,
        all_ways,
        few_ways,
        found,
    )
    table = found[: min(count, len(found))]
    return StableNorms(
        n,
        blur_good == blur_bad,
        table[:, 0].astype(np.int64),
        table[:, 1].astype(np.int64),
        table[:, 2],
        table[:, 3],
        table[:, 4],
    )
