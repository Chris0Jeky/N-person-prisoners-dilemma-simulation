"""Multiplayer social dilemmas as payoff tables, and what theory says about them.

A symmetric n-player game with two actions is two rows of numbers: what a
cooperator earns and what a defector earns when ``k`` of the other ``n - 1``
players cooperate. Every engine in :mod:`npdl.social` takes that table, so a new
dilemma is a new table and nothing else.
"""

from dataclasses import dataclass, field
from math import comb
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class Equilibrium:
    """A rest point of the replicator dynamics."""

    cooperation: float
    stable: bool


@dataclass(frozen=True)
class Game:
    """A symmetric n-player game with actions cooperate and defect.

    Args:
        name: Label used in results.
        cooperator: ``cooperator[k]`` is a cooperator's payoff when ``k``
            co-players cooperate, for ``k = 0 .. n-1``.
        defector: The same for a defector.
        params: Parameters the table was built from, for provenance.
    """

    name: str
    cooperator: Tuple[float, ...]
    defector: Tuple[float, ...]
    params: Dict[str, float] = field(default_factory=dict, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "cooperator", tuple(map(float, self.cooperator)))
        object.__setattr__(self, "defector", tuple(map(float, self.defector)))
        if len(self.cooperator) != len(self.defector):
            raise ValueError("cooperator and defector rows must have the same length")
        if len(self.cooperator) < 2:
            raise ValueError("a game needs at least two players")
        if not np.isfinite(self.table).all():
            raise ValueError("payoffs must be finite")

    @property
    def n(self) -> int:
        """Number of players."""
        return len(self.cooperator)

    @property
    def table(self) -> np.ndarray:
        """Payoffs as ``table[action][k]`` with action 0 = defect, 1 = cooperate."""
        return np.array([self.defector, self.cooperator])

    def total_payoff(self, cooperators: int) -> float:
        """Sum of all players' payoffs when ``cooperators`` of them cooperate."""
        total = 0.0
        if cooperators > 0:
            total += cooperators * self.cooperator[cooperators - 1]
        if cooperators < self.n:
            total += (self.n - cooperators) * self.defector[cooperators]
        return total

    def temptation(self) -> np.ndarray:
        """Gain from switching to defection, given ``k`` cooperating co-players."""
        return np.array(self.defector) - np.array(self.cooperator)

    def classify(self) -> str:
        """Name the strategic situation.

        ``prisoners_dilemma``: defection always pays more, yet everyone prefers
        full cooperation to full defection. ``coordination``: cooperate if
        enough others do. ``coexistence``: cooperate if few others do.
        ``harmony``: cooperation always pays more. ``no_dilemma``: defection
        dominates and full cooperation is no better. ``mixed``: the temptation
        changes sign more than once.
        """
        gain = -self.temptation()
        if (gain < 0).all():
            better = self.cooperator[-1] > self.defector[0]
            return "prisoners_dilemma" if better else "no_dilemma"
        if (gain >= 0).all():
            return "harmony"
        signs = np.sign(gain[gain != 0])
        changes = int((signs[1:] != signs[:-1]).sum())
        if changes == 0:  # weakly dominated: some ties
            better = self.cooperator[-1] > self.defector[0]
            return "prisoners_dilemma" if better else "no_dilemma"
        if changes == 1:
            return "coordination" if signs[0] < 0 else "coexistence"
        return "mixed"

    def advantage(self, cooperation: float) -> float:
        """Mean payoff of a cooperator minus a defector in an infinite population.

        Groups are formed at random from a population where a share
        ``cooperation`` cooperates.
        """
        x = float(cooperation)
        m = self.n - 1
        return float(
            sum(
                comb(m, k) * x**k * (1 - x) ** (m - k) * -t
                for k, t in enumerate(self.temptation())
            )
        )

    def equilibria(self, resolution: int = 2001) -> List[Equilibrium]:
        """Rest points of the replicator dynamics on [0, 1], in order.

        Interior points are found by sign changes on a grid and refined, so two
        roots closer than the grid spacing would be missed.
        """
        grid = np.linspace(0, 1, resolution)
        values = np.array([self.advantage(x) for x in grid])
        # Rounding can leave a tiny value where the advantage is exactly zero
        for end in (0, -1):
            if abs(values[end]) < 1e-12 * np.abs(values).max():
                values[end] = 0.0
        points = [Equilibrium(0.0, bool((values[0] or values[1]) < 0))]
        for i in range(resolution - 1):
            if i and values[i] == 0:
                points.append(
                    Equilibrium(float(grid[i]), bool(values[i - 1] > 0 > values[i + 1]))
                )
            elif values[i] * values[i + 1] < 0:
                root = brentq(self.advantage, grid[i], grid[i + 1])
                points.append(Equilibrium(float(root), bool(values[i] > 0)))
        points.append(Equilibrium(1.0, bool((values[-1] or values[-2]) > 0)))
        return points


def _others(n: int) -> np.ndarray:
    if n < 2:
        raise ValueError(f"a game needs at least two players, got n={n}")
    return np.arange(n)


def linear_dilemma(n: int, R=3.0, S=0.0, T=5.0, P=1.0) -> Game:
    """The N-person Prisoner's Dilemma of the paper.

    Payoffs move linearly from S to R for cooperators and from P to T for
    defectors. This equals the average over ``n - 1`` two-player games in which
    the player makes the same move against everyone.
    """
    share = _others(n) / (n - 1)
    return Game(
        "linear_dilemma",
        tuple(S + (R - S) * share),
        tuple(P + (T - P) * share),
        {"n": n, "R": R, "S": S, "T": T, "P": P},
    )


def public_goods(n: int, r: float, c: float = 1.0) -> Game:
    """Linear public goods game: contributions are multiplied by r and shared."""
    k = _others(n)
    return Game(
        "public_goods",
        tuple(r * c * (k + 1) / n - c),
        tuple(r * c * k / n),
        {"n": n, "r": r, "c": c},
    )


def nonlinear_public_goods(n: int, r: float, w: float, c: float = 1.0) -> Game:
    """Public goods where each further contribution counts ``w`` times the last.

    ``w > 1`` is synergy, ``w < 1`` discounting, ``w = 1`` the linear game.
    """

    def benefit(j):
        return j if w == 1 else (1 - w**j) / (1 - w)

    k = _others(n)
    return Game(
        "nonlinear_public_goods",
        tuple(r * c / n * benefit(j + 1.0) - c for j in k),
        tuple(r * c / n * benefit(float(j)) for j in k),
        {"n": n, "r": r, "w": w, "c": c},
    )


def collective_risk(
    n: int, threshold: int, risk: float, cost: float = 0.1, endowment: float = 1.0
) -> Game:
    """Collective-risk dilemma: miss the threshold and probably lose everything.

    Players hold ``endowment`` and cooperators give up the fraction ``cost``.
    With fewer than ``threshold`` cooperators, everyone loses what is left with
    probability ``risk`` (Santos & Pacheco 2011).
    """
    if not 0 < threshold <= n:
        raise ValueError(f"threshold must be in 1..{n}, got {threshold}")
    if not 0 <= risk <= 1:
        raise ValueError(f"risk must be a probability, got {risk}")

    def defector(k):
        return endowment * (1.0 if k >= threshold else 1.0 - risk)

    k = _others(n)
    return Game(
        "collective_risk",
        tuple(defector(j + 1) - cost * endowment for j in k),
        tuple(defector(j) for j in k),
        {"n": n, "threshold": threshold, "risk": risk, "cost": cost},
    )


def volunteers_dilemma(n: int, benefit: float = 1.0, cost: float = 0.4) -> Game:
    """One volunteer is enough for everyone; volunteering costs ``cost``."""
    k = _others(n)
    return Game(
        "volunteers_dilemma",
        (benefit - cost,) * n,
        tuple(benefit if j > 0 else 0.0 for j in k),
        {"n": n, "benefit": benefit, "cost": cost},
    )


def snowdrift(n: int, benefit: float = 1.0, cost: float = 0.4) -> Game:
    """Everyone benefits once anyone works, and the workers split the cost."""
    k = _others(n)
    return Game(
        "snowdrift",
        tuple(benefit - cost / (j + 1) for j in k),
        tuple(benefit if j > 0 else 0.0 for j in k),
        {"n": n, "benefit": benefit, "cost": cost},
    )


GAMES: Dict[str, Callable[..., Game]] = {
    "linear_dilemma": linear_dilemma,
    "public_goods": public_goods,
    "nonlinear_public_goods": nonlinear_public_goods,
    "collective_risk": collective_risk,
    "volunteers_dilemma": volunteers_dilemma,
    "snowdrift": snowdrift,
}


def make_game(name: str, **params) -> Game:
    """Build a game from its catalogue name."""
    if name not in GAMES:
        raise ValueError(f"unknown game {name!r}; choose from {sorted(GAMES)}")
    return GAMES[name](**params)


def custom_game(cooperator: Sequence[float], defector: Sequence[float]) -> Game:
    """Build a game from explicit payoff rows."""
    return Game("custom", tuple(cooperator), tuple(defector))
