"""Study: does a public good that defection can damage sustain more cooperation?"""

import numpy as np
import pandas as pd

from npdl.social.evolution import evolve_repeated
from npdl.social.games import public_goods
from npdl.social.repeated import pure_strategies, tables
from npdl.studies import style
from npdl.studies.core import Study, crossing, study
from npdl.studies.group_size import stable_all_or_none


def _stochastic(n, good, bad, beta, error, size):
    strategies = tables(pure_strategies(n))
    follow = np.ones((2, n + 1), dtype=int)
    follow[:, n] = 0
    changing = evolve_repeated(
        [public_goods(n, good), public_goods(n, bad)],
        strategies,
        size,
        beta,
        error,
        next_game=follow,
    )
    fixed = evolve_repeated(public_goods(n, good), strategies, size, beta, error)
    base = {"n": n, "good": good, "bad": bad}
    return [
        {
            **base,
            "world": "worsens after defection",
            "cooperation": changing.cooperation,
        },
        {**base, "world": "stays good", "cooperation": fixed.cooperation},
    ]


def _changing_games(p, run):
    work = [
        (p["n"], g, p["bad"], p["beta"], p["error"], p["population"]) for g in p["good"]
    ]
    return pd.DataFrame([row for rows in run(_stochastic, work) for row in rows])


def _changing_threshold(n, bad):
    """Good-state multiplier above which one defection does not pay.

    After a defection, All-or-None players defect once and then restart in the
    bad game, so the deviator also gives up ``good - bad`` in the third round.
    """
    return n * (2 + bad) / (2 * n + 1)


def _plot_changing_games(table, p):
    figure, (axis,) = style.panels(
        1, "Repeated public goods that defection can and cannot damage", width=6.4
    )
    for colour, (world, rows) in zip(
        style.CATEGORICAL, table.groupby("world", sort=False)
    ):
        axis.plot(rows.good, rows.cooperation, "-", lw=2, color=colour, label=world)
    for colour, at in zip(
        style.CATEGORICAL,
        (_changing_threshold(p["n"], p["bad"]), stable_all_or_none(p["n"])),
    ):
        axis.axvline(at, color=colour, lw=1, ls=":")
    style.dress(
        axis,
        f"Groups of {p['n']}; the bad state multiplies by {p['bad']:g} (exact)\n"
        "dotted: predicted thresholds",
        "multiplication factor in the good state",
        "cooperation rate",
        legend="the public good",
        share=True,
        where="upper left",
    )
    return figure


def _say_changing_games(table, p):
    at = {
        world: crossing(rows, "good")
        for world, rows in table.groupby("world", sort=False)
    }
    predicted = _changing_threshold(p["n"], p["bad"]), stable_all_or_none(p["n"])
    wide = table.pivot(index="good", columns="world", values="cooperation")
    gap = (wide["worsens after defection"] - wide["stays good"]).idxmax()
    return [
        "Cooperation passes one half at a multiplier of "
        f"{at['worsens after defection']:.2f} when defection damages the good "
        f"(predicted {predicted[0]:.2f}) and {at['stays good']:.2f} when it does not "
        f"(predicted {predicted[1]:.2f}).",
        f"The gap is widest at {gap:g}: "
        f"{wide.loc[gap, 'worsens after defection']:.0%} against "
        f"{wide.loc[gap, 'stays good']:.0%} cooperation, although the first group's "
        "game is never better than the second's.",
    ]


study(
    Study(
        name="changing-games",
        question="Does a public good that defection can damage sustain more cooperation?",
        method=(
            "The four-player stochastic game of Hilbe et al. (2018): after a round "
            "with any defection the next round is played with a lower multiplier. All "
            "256 deterministic memory-one strategies compete. Exact."
        ),
        compute=_changing_games,
        plot=_plot_changing_games,
        findings=_say_changing_games,
        params={
            "n": 4,
            "good": [round(1.25 + 0.025 * i, 3) for i in range(24)],
            "bad": 1.2,
            "beta": 100.0,
            "error": 0.001,
            "population": 100,
        },
        quick={"n": 3, "good": [1.25, 1.4, 1.6]},
    )
)
