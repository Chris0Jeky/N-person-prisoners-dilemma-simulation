"""Study: do the same meetings help more as pairs or as larger groups?"""

import pandas as pd

from npdl.social.games import public_goods
from npdl.social.networks import random_groups, simulate_groups
from npdl.studies import style
from npdl.studies.core import Study, crossing, mean_and_error, study


def _structured(group, meetings, share, players, sweeps, noise, seed):
    each = meetings // (group - 1)
    structure = random_groups(players, group, each, seed)
    # Divide by the number of groups so every player's stakes are the same
    r = share * group
    game = public_goods(group, r, c=1.0 / each)
    history = simulate_groups(structure, {group: game}, noise, sweeps, 0.5, seed)
    return {
        "group": group,
        "groups_per_player": each,
        "per_capita_return": share,
        "seed": seed,
        "cooperation": history[-sweeps // 4 :].mean(),
    }


def _group_structure(p, run):
    work = [
        (g, p["meetings"], s, p["players"], p["sweeps"], p["noise"], p["seed"] + i)
        for g in p["groups"]
        for s in p["returns"]
        for i in range(p["runs"])
    ]
    return pd.DataFrame(run(_structured, work))


def _structure_summary(table):
    keys = ["group", "groups_per_player", "per_capita_return"]
    return pd.DataFrame(
        [
            {**dict(zip(keys, key)), **mean_and_error(part.cooperation)}
            for key, part in table.groupby(keys)
        ]
    )


def _plot_group_structure(table, p):
    figure, (axis,) = style.panels(
        1, "The same meetings, arranged in smaller or larger groups", width=6.4
    )
    groups = list(_structure_summary(table).groupby("group"))
    for colour, (g, rows) in zip(style.ordered(len(groups)), groups):
        each = int(rows.groups_per_player.iloc[0])
        axis.errorbar(
            rows.per_capita_return,
            rows["mean"],
            rows.ci95,
            fmt="o-",
            ms=5,
            lw=2,
            color=colour,
            label=f"{g} players, {each} groups each",
        )
    style.dress(
        axis,
        f"Everyone meets {p['meetings']} others per round (mean, 95% CI)",
        "return per contribution, r / n",
        "cooperation rate",
        legend="groups of",
        share=True,
        where="upper left",
    )
    return figure


def _say_group_structure(table, p):
    summary = _structure_summary(table).rename(columns={"mean": "cooperation"})
    at = {
        int(g): crossing(rows, "per_capita_return")
        for g, rows in summary.groupby("group")
    }
    share = "; ".join(f"{g}: {x:.2f}" for g, x in at.items())
    total = "; ".join(f"{g}: {g * x:.1f}" for g, x in at.items())
    return [
        "Return per contribution (r / n) at which half the population cooperates, by "
        f"group size: {share}. In a well-mixed population it is 1 for every size.",
        "The multiplier r at the same points moves the other way, because larger "
        f"groups divide it among more people: {total}.",
        f"Each point averages {p['runs']} random structures of {p['players']} players.",
    ]


study(
    Study(
        name="group-structure",
        question="Do the same meetings help more as pairs or as larger groups?",
        method=(
            "Random regular hypergraphs in which every player has the same number of "
            "co-player meetings and the same total stake, arranged as many small "
            "groups or few large ones. Strategies spread by imitation. Simulated."
        ),
        compute=_group_structure,
        plot=_plot_group_structure,
        findings=_say_group_structure,
        params={
            "groups": [2, 3, 4, 5, 7],
            "meetings": 12,
            "returns": [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05],
            "players": 2100,
            "sweeps": 3000,
            "noise": 0.1,
            "runs": 10,
            "seed": 1,
        },
        quick={
            "groups": [2, 4],
            "returns": [0.6, 1.1],
            "players": 120,
            "sweeps": 100,
            "runs": 2,
        },
    )
)
