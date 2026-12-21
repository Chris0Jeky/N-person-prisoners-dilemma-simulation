"""Study: does a shared threat make groups cooperate, and does size matter?"""

import numpy as np
import pandas as pd

from npdl.social.evolution import population_chain
from npdl.social.games import collective_risk
from npdl.studies import style
from npdl.studies.core import Study, study


def _risk(n, threshold, risk, p):
    game = collective_risk(n, threshold, risk, p["cost"])
    chain = population_chain(game, p["population"], p["beta"], p["mutation"])
    from npdl.social.evolution import hypergeometric

    size = p["population"]
    reach = np.array(
        [hypergeometric(size, k, n)[threshold:].sum() for k in range(size + 1)]
    )
    return {
        "n": n,
        "threshold": threshold,
        "risk": risk,
        "cooperation": chain.cooperation,
        "groups_succeeding": float(chain.distribution @ reach),
    }


def _collective_risk(p, run):
    work = [
        (n, max(1, round(p["threshold_share"] * n)), r, p)
        for n in p["sizes"]
        for r in p["risks"]
    ]
    return pd.DataFrame(run(_risk, work))


def _plot_collective_risk(table, p):
    figure, (left, right) = style.panels(
        2, "Contributing against a shared risk, by group size", width=5.2
    )
    groups = list(table.groupby("n"))
    for colour, (n, rows) in zip(style.ordered(len(groups)), groups):
        left.plot(rows.risk, rows.cooperation, lw=2, color=colour, label=str(n))
        right.plot(rows.risk, rows.groups_succeeding, lw=2, color=colour, label=str(n))
    style.dress(
        left,
        "Who contributes (exact)",
        "chance of losing everything",
        "cooperation rate",
        legend="group size",
        share=True,
        where="upper left",
    )
    style.dress(
        right,
        "Which groups reach the target (exact)",
        "chance of losing everything",
        "share of groups",
        legend="group size",
        share=True,
        where="upper left",
    )
    return figure


def _say_collective_risk(table, p):
    top = table[table.risk == table.risk.max()].set_index("n")
    small, large = top.index[0], top.index[-1]
    zero = table[table.risk == table.risk.min()].cooperation.max()
    return [
        f"When missing the target is certain ruin, {top.groups_succeeding[small]:.0%} of "
        f"groups of {small} reach it and {top.groups_succeeding[large]:.0%} of groups of "
        f"{large}. The target is {p['threshold_share']:.0%} of the group in every case.",
        f"Without risk cooperation stays at or below {zero:.1%}, kept up by mutation alone.",
    ]


study(
    Study(
        name="collective-risk",
        question="Does a shared threat make groups cooperate, and does size matter?",
        method=(
            "The one-shot collective-risk dilemma of Santos & Pacheco (2011): below a "
            "target number of contributors, everyone loses everything with some "
            "probability. The full birth-death chain with mutation is solved exactly."
        ),
        compute=_collective_risk,
        plot=_plot_collective_risk,
        findings=_say_collective_risk,
        params={
            "sizes": [2, 4, 6, 10, 20, 40],
            "threshold_share": 0.5,
            "risks": [round(0.05 * i, 2) for i in range(21)],
            "cost": 0.1,
            "population": 100,
            "beta": 5.0,
            "mutation": 0.01,
        },
        quick={"sizes": [2, 6], "risks": [0.0, 0.5, 1.0], "population": 40},
    )
)
