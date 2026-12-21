"""Study: can reciprocity evolve when groups grow and votes cannot be aimed?"""

import pandas as pd

from npdl.social.evolution import evolve_repeated
from npdl.social.games import public_goods
from npdl.social.repeated import pure_strategies, tables
from npdl.studies import style
from npdl.studies.core import Study, crossing, study


def _evolved_cooperation(n, r, beta, error, size):
    result = evolve_repeated(
        public_goods(n, r), tables(pure_strategies(n)), size, beta, error
    )
    best = int(result.share.argmax())
    return {
        "n": n,
        "r": r,
        "per_capita_return": r / n,
        "cooperation": result.cooperation,
        "top_strategy": pure_strategies(n)[best].name,
        "top_share": float(result.share[best]),
    }


def stable_all_or_none(n: int) -> float:
    """Multiplier above which one defection does not pay against All-or-None.

    A deviator earns ``r (n - 1) / n`` once, then sits through a round in which
    everyone defects. Staying costs nothing and earns ``r - 1`` twice, so
    cooperation holds if ``r >= 2n / (n + 1)``.
    """
    return 2 * n / (n + 1)


def _group_size(p, run):
    work = [
        (n, r, p["beta"], p["error"], p["population"])
        for n in p["sizes"]
        for r in p["multipliers"]
        if r < n
    ]
    return pd.DataFrame(run(_evolved_cooperation, work))


def _plot_group_size(table, p):
    figure, (left, right) = style.panels(
        2, "When reciprocity evolves in groups with one move for all", width=5.2
    )
    groups = list(table.groupby("n"))
    for colour, (n, rows) in zip(style.ordered(len(groups)), groups):
        left.plot(rows.r, rows.cooperation, "-", lw=2, color=colour, label=f"{n}")
        left.axvline(stable_all_or_none(n), color=colour, lw=1, ls=":")
        right.plot(
            rows.per_capita_return,
            rows.cooperation,
            "-",
            lw=2,
            color=colour,
            label=f"{n}",
        )
    style.dress(
        left,
        "Cooperation after evolution (exact)\ndotted: 2n / (n + 1)",
        "multiplication factor r",
        "cooperation rate",
        legend="group size",
        share=True,
        where="lower right",
    )
    style.dress(
        right,
        "The same, by what one contribution\nreturns to its giver",
        "return per contribution, r / n",
        "cooperation rate",
        legend="group size",
        share=True,
        where="lower right",
    )
    return figure


def _say_group_size(table, p):
    parts, winners = [], []
    for n, rows in table.groupby("n"):
        parts.append(
            f"{n}: {crossing(rows, 'r'):.2f} (predicted {stable_all_or_none(n):.2f})"
        )
        high = rows[rows.cooperation > 0.9]
        if len(high):
            aon = f"{'1' + '0' * (n - 1)}|{'0' * (n - 1) + '1'}"
            winners.append(f"{n}: {(high.top_strategy == aon).mean():.0%}")
    return [
        f"All {', '.join(str(4**n) for n in p['sizes'])} deterministic memory-one "
        "strategies compete at each group size. Cooperation passes one half at these "
        "multipliers: " + "; ".join(parts) + ".",
        "The prediction asks only whether a single defection pays against "
        "All-or-None players, who cooperate after a unanimous round.",
        "Where cooperation exceeds 90%, All-or-None is the most common strategy in "
        "this share of the settings: " + "; ".join(winners) + ".",
        "The needed return per contribution, r / n, is "
        + ", ".join(
            f"{crossing(rows, 'per_capita_return'):.2f} for groups of {n}"
            for n, rows in table.groupby("n")
        )
        + ". In a one-shot game it would be 1 for every size.",
        "Everyone sees how many cooperated, and errors are rare "
        f"({p['error']:g} per move).",
    ]


study(
    Study(
        name="group-size",
        question="Can reciprocity evolve when groups grow and votes cannot be aimed?",
        method=(
            "Repeated public goods games in which each player makes one move for the "
            "whole group. Every deterministic memory-one strategy competes in a "
            "population under rare mutation. The calculation is exact, so there are "
            "no error bars."
        ),
        compute=_group_size,
        plot=_plot_group_size,
        findings=_say_group_size,
        params={
            "sizes": [2, 3, 4],
            "multipliers": [round(1.05 + 0.05 * i, 2) for i in range(40)],
            "beta": 10.0,
            "error": 0.001,
            "population": 100,
        },
        quick={"sizes": [2, 3], "multipliers": [1.1, 1.3, 1.5, 1.7, 1.9]},
    )
)
