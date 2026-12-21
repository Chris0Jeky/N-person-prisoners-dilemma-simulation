"""Public goods with ways out and ways to punish.

Four behaviours meet in a public goods game: cooperators, defectors, loners who
stay out for a fixed income, and punishers who contribute and then pay to fine
every defector. Hauert et al. (2007) showed that punishment spreads when staying
out is possible and fails when the game is compulsory. The tests reproduce their
published distributions.
"""

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np

from npdl.social.evolution import evolve_types

BEHAVIOURS = ("cooperator", "defector", "loner", "punisher")


@dataclass(frozen=True)
class PunishmentGame:
    """Optional public goods game with peer punishment.

    Args:
        n: Group size.
        r: Multiplication factor of contributions.
        c: Cost of contributing.
        outside_income: What a loner earns, and a lone participant too.
        fine: What each punisher takes from each defector.
        fee: What it costs the punisher.
        second_order: Share of fine and fee applied to cooperators who do not
            punish, when there is a defector to punish.
    """

    n: int = 5
    r: float = 3.0
    c: float = 1.0
    outside_income: float = 1.0
    fine: float = 1.0
    fee: float = 0.3
    second_order: float = 0.0

    def payoffs(self, counts: Sequence[int]) -> np.ndarray:
        """Payoff of each behaviour in a group with the given head counts."""
        cooperators, defectors, _, punishers = counts
        playing = cooperators + defectors + punishers
        if playing <= 1:
            return np.full(4, float(self.outside_income))
        share = self.r * self.c * (cooperators + punishers) / playing
        blamed = self.second_order if defectors else 0.0
        return np.array(
            [
                share - self.c - blamed * self.fine * punishers,
                share - self.fine * punishers,
                self.outside_income,
                share - self.c - self.fee * (defectors + blamed * cooperators),
            ]
        )


def evolve_institutions(
    game: PunishmentGame,
    behaviours: Sequence[str] = BEHAVIOURS,
    size: int = 100,
    selection: float = 0.249,
    rule: str = "moran",
) -> Dict[str, float]:
    """Share of time each behaviour holds the population under rare mutation.

    Leave ``"loner"`` out for a compulsory game, or ``"punisher"`` for a game
    without punishment.
    """
    unknown = set(behaviours) - set(BEHAVIOURS)
    if unknown:
        raise ValueError(f"unknown behaviours {sorted(unknown)}")
    where = [BEHAVIOURS.index(b) for b in behaviours]

    def payoffs(counts):
        full = [0] * 4
        for slot, count in zip(where, counts):
            full[slot] = count
        return game.payoffs(full)[where]

    share = evolve_types(payoffs, len(where), game.n, size, selection, rule)
    return dict(zip(behaviours, map(float, share)))
