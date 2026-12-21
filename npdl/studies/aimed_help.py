"""Study: can private favours hold up a vote that nobody can aim?"""

import numpy as np
import pandas as pd

from npdl.social.linked import LinkedGame, evolve_linked, learn_linked, needed_share
from npdl.studies import style
from npdl.studies.catalogue import _crossing
from npdl.studies.core import Study, mean_and_error, study


def _evolve(part, n, multiplier, gain, share, linked, guardians, error, size, beta):
    game = LinkedGame(n, multiplier, share, gain)
    found = evolve_linked(game, error, size, beta, linked, guardians)
    return {
        "part": part,
        "n": n,
        "share": share,
        "linked": linked,
        "guardians": guardians,
        "contributions": found.contributions,
        "favours": found.favours,
        "needed": needed_share(n, multiplier, gain),
    }


def _learn(n, multiplier, gain, share, explore, rounds, replicates, seed):
    game = LinkedGame(n, multiplier, share, gain)
    runs = [
        learn_linked(game, explore=explore, rounds=rounds, seed=seed + i)
        for i in range(replicates)
    ]
    error = mean_and_error([r[0] for r in runs])
    return {
        "part": "learners",
        "n": n,
        "share": share,
        "linked": True,
        "contributions": error["mean"],
        "ci95": error["ci95"],
        "favours": float(np.mean([r[1] for r in runs])),
    }


def _compute(p, run):
    base = (p["multiplier"], p["gain"])
    tail = (p["error"], p["population"], p["beta"])
    work = [
        ("share", n, *base, s, linked, 0.0, *tail)
        for n in p["sizes"]
        for s in p["shares"]
        for linked in (True, False)
    ]
    work += [
        ("guardians", n, *base, s, True, g, *tail)
        for n in p["sizes"]
        for s in p["guarded_shares"]
        for g in p["guardians"]
    ]
    rows = run(_evolve, work)
    rows += run(
        _learn,
        [
            (n, *base, s, p["explore"], p["rounds"], p["replicates"], p["seed"])
            for n in p["learner_sizes"]
            for s in p["shares"]
        ],
    )
    return pd.DataFrame(rows)


def _plot(table, p):
    figure, (left, middle, right) = style.panels(
        3, "Friends help each other, but nobody polices the group unless some insist"
    )
    share = table[(table.part == "share") & table.linked.astype(bool)]
    groups = list(share.groupby("n"))
    shades = style.ordered(len(groups))
    for colour, (n, rows) in zip(shades, groups):
        left.plot(
            rows.share, rows.contributions, "o-", ms=4, lw=2, color=colour, label=f"{n}"
        )
    rows = groups[0][1]
    left.plot(rows.share, rows.favours, "s--", ms=4, lw=1.5, color=style.ORANGE)
    left.text(
        rows.share.iloc[-1],
        rows.favours.iloc[-1] - 0.07,
        "favours",
        color=style.MUTED,
        fontsize=8.5,
        ha="right",
        va="top",
    )
    style.dress(
        left,
        "Evolved contributions when favours can\nanswer them (exact)",
        "share of the stakes in private favours",
        "share of players contributing",
        legend="group size",
        share=True,
        where="center left",
    )

    guarded = table[table.part == "guardians"]
    n = p["sizes"][len(p["sizes"]) // 2]
    lines = list(guarded[guarded.n == n].groupby("share"))
    for colour, (s, rows) in zip(style.ordered(len(lines)), lines):
        middle.plot(
            rows.guardians,
            rows.contributions,
            "o-",
            ms=4,
            lw=2,
            color=colour,
            label=f"{s:.0%}",
        )
    style.dress(
        middle,
        f"With guardians who only help contributors\n(groups of {n}, exact)",
        "guardians in the population",
        "contributions of everybody else",
        legend="stakes in favours",
        share=True,
        where="upper left",
    )

    learners = list(table[table.part == "learners"].groupby("n"))
    for colour, (n, rows) in zip(style.ordered(len(learners)), learners):
        right.errorbar(
            rows.share,
            rows.contributions,
            rows.ci95,
            fmt="o-",
            ms=4,
            lw=2,
            color=colour,
            label=f"{n}, contributions",
        )
        right.plot(
            rows.share,
            rows.favours,
            "s--",
            ms=4,
            lw=1.5,
            color=colour,
            label=f"{n}, favours",
        )
    right.axhline(p["explore"] / 2, color=style.MUTED, lw=1, ls=":")
    style.dress(
        right,
        "Q-learners in the same game\n(mean, 95% CI)",
        "share of the stakes in private favours",
        "share of decisions",
        legend="group size",
        share=True,
        where="upper left",
    )
    return figure


def _say(table, p):
    share = table[table.part == "share"]
    linked = share[share.linked.astype(bool)]
    hidden = share[~share.linked.astype(bool)]
    small = linked[linked.share > 0]
    n = p["sizes"][-1]
    needed = linked[linked.n == n].needed.iloc[0]
    out = [
        "A free rider who loses all its favours would be worse off once "
        f"{needed:.0%} of the stakes are private (groups of {n}). Yet even beyond that, "
        f"evolved contributions never exceed {small.contributions.max():.0%}, at any "
        f"share up to {small.share.max():.0%} and any group size tried.",
        "The favours themselves do well: they are done "
        f"{linked[linked.share >= 0.2].favours.min():.0%} to "
        f"{linked[linked.share >= 0.2].favours.max():.0%} of the time once a fifth of "
        "the stakes is private. Friends keep helping each other and overlook what the "
        "other does to the group, because refusing a friend costs the one who refuses.",
        "If contributions stay hidden, so that favours can only answer favours, players "
        f"contribute at most {hidden[hidden.share > 0].contributions.max():.1%} of the "
        "time, which is their error rate.",
    ]
    guarded = table[table.part == "guardians"]
    parts = []
    for (s, n), rows in guarded.groupby(["share", "n"]):
        half = _crossing(
            rows.rename(columns={"contributions": "cooperation"}), "guardians"
        )
        top = rows.guardians.max()
        need = f"{half:.0%}" if half == half else f"more than {top:.0%}"
        parts.append(f"{need} with {n} players and {s:.0%} private")
    out.append(
        "Some people may insist: guardians always contribute and only help people who "
        "do. For everybody else to contribute half the time, guardians must make up "
        f"{'; '.join(parts)}."
    )
    learners = table[table.part == "learners"]
    for n, rows in learners.groupby("n"):
        text = ", ".join(
            f"{r.contributions:.1%} at {r.share:.0%}" for r in rows.itertuples()
        )
        out.append(
            f"Q-learners in groups of {n} contribute {text} private (their exploration "
            f"alone gives {p['explore'] / 2:.0%})."
        )
    return out


study(
    Study(
        name="aimed-help",
        question="Can private favours hold up a vote that nobody can aim?",
        method=(
            "Every round each player contributes or not to a public good of the whole "
            "group, then decides for each partner separately whether to do it a favour, "
            "knowing who contributed. A share of the stakes moves from the public good "
            "to the favours. All 512 ways of contributing and answering a partner "
            "compete under rare mutation (exact), with and without a fixed number of "
            "guardians, and Q-learners play the same game (simulated). Inspired by the "
            "experiments of Hauser et al. 2016 (PMC5093714)."
        ),
        compute=_compute,
        plot=_plot,
        findings=_say,
        params={
            "sizes": [5, 20, 80],
            "multiplier": 1.5,
            "gain": 3.0,
            "shares": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
            "guarded_shares": [0.3, 0.5, 0.7],
            "guardians": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
            "error": 0.01,
            "population": 100,
            "beta": 5.0,
            "learner_sizes": [5, 20],
            "explore": 0.1,
            "rounds": 2_000_000,
            "replicates": 4,
            "seed": 1,
        },
        quick={
            "sizes": [5],
            "shares": [0.0, 0.5],
            "guarded_shares": [0.5],
            "guardians": [0.0, 0.6],
            "population": 20,
            "learner_sizes": [5],
            "rounds": 5000,
            "replicates": 2,
        },
    )
)
