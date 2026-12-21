"""Study: can reputation replace aim when everyone gets the same move?"""

import numpy as np
import pandas as pd

from npdl.social.reputation import stable_norms
from npdl.studies import style
from npdl.studies.core import Study, study
from npdl.studies.group_size import stable_all_or_none


def _norms(n, noise, coarse, multipliers):
    found = stable_norms(n, noise, noise, noise, coarse=coarse)
    mostly = found.need[found.cooperation > 0.5]
    rows = []
    for r in multipliers:
        stable = found.at(r)
        rows.append(
            {
                "part": "norms",
                "n": n,
                "noise": noise,
                "coarse": coarse,
                "multiplier": r,
                "best": float(stable.cooperation.max(initial=0.0)),
                "need": float(mostly.min(initial=np.inf)),
            }
        )
    return rows


def _counts(n, noise, multipliers):
    found = stable_norms(n, noise, noise, noise)
    return [
        {
            "part": "count",
            "n": n,
            "noise": noise,
            "multiplier": r,
            "stable": len(found.at(r).norm),
            "searched": (1 << (6 * n - 1)),
        }
        for r in multipliers
    ]


def _compute(p, run):
    shown = tuple(p["shown_multipliers"])
    work = [(n, e, True, shown) for n in p["sizes"] for e in p["noises"]]
    work += [(n, e, False, shown) for n in p["full_sizes"] for e in p["noises"]]
    parts = run(_norms, work)
    parts += run(_counts, [(3, p["count_noise"], tuple(p["multipliers"]))])
    return pd.DataFrame([row for part in parts for row in part])


def _split(table):
    """Rows of the simple and of the complete search."""
    norms = table[table.part == "norms"]
    simple = norms.coarse.astype(bool)
    return norms[simple], norms[~simple]


def _plot(table, p):
    figure, (left, middle, right) = style.panels(
        3,
        "Reputation lets one shared vote hold the Hill, while judgement stays reliable",
    )
    simple, _ = _split(table)
    r = p["shown_multipliers"][-1]
    groups = list(simple[simple.multiplier == r].groupby("n"))
    for colour, (n, rows) in zip(style.ordered(len(groups)), groups):
        left.plot(
            rows.noise, rows.best, "o-", ms=4, lw=2, color=colour, label=f"{int(n)}"
        )
    left.set_xscale("log")
    style.dress(
        left,
        f"Cooperation under the best stable norm,\nmultiplier {r:g} (exact)",
        "rate of each kind of error",
        "cooperation rate",
        legend="group size",
        share=True,
        where="lower left",
    )

    sizes = sorted(simple.n.unique())
    shown = [e for e in p["shown_noises"] if e in set(simple.noise)]
    middle.plot(
        sizes,
        [stable_all_or_none(int(n)) for n in sizes],
        "o--",
        ms=4,
        lw=2,
        color=style.ORANGE,
        label="last round, errors rare",
    )
    for colour, e in zip(style.ordered(len(shown)), shown):
        rows = simple[(simple.noise == e) & (simple.multiplier == r)]
        rows = rows[rows.need < rows.n]
        middle.plot(
            rows.n,
            rows.need,
            "o-",
            ms=4,
            lw=2,
            color=colour,
            label=f"reputation, {e:.0%} errors",
        )
    middle.set_ylim(0.9, 3)
    middle.set_xticks(sizes, [f"{int(n)}" for n in sizes])
    style.dress(
        middle,
        "Multiplier needed to cooperate\nmore than half the time",
        "group size",
        "multiplication factor r",
        legend="people remember",
        where="upper left",
    )

    counts = table[table.part == "count"]
    right.plot(counts.multiplier, counts.stable, "o-", ms=5, lw=2, color=style.BLUE)
    for r in counts.itertuples():
        right.annotate(
            f"{int(r.stable)}",
            (r.multiplier, r.stable),
            textcoords="offset points",
            xytext=(6, -10),
            fontsize=8.5,
            color=style.MUTED,
        )
    right.set_ylim(0, None)
    style.dress(
        right,
        f"Stable norms in groups of 3\n({p['count_noise']:.0%} errors, exact)",
        "multiplication factor r",
        "pairs of norm and behaviour",
    )
    return figure


def _say(table, p):
    simple, full = _split(table)
    out = []
    for r in p["shown_multipliers"]:
        for e in p["shown_noises"]:
            rows = simple[(simple.noise == e) & (simple.multiplier == r)]
            parts = ", ".join(
                f"{x.best:.0%} with {int(x.n)}" for x in rows.itertuples()
            )
            out.append(
                f"At a multiplier of {r:g}, with {e:.0%} of moves and judgements going "
                f"wrong, the best stable norm gives cooperation of {parts} players."
            )
    r = p["shown_multipliers"][0]
    for e in p["shown_noises"]:
        rows = simple[(simple.noise == e) & (simple.multiplier == r)]
        parts = ", ".join(
            (
                f"{x.need:.3f} with {int(x.n)}"
                if x.need < x.n
                else f"never with {int(x.n)}"
            )
            for x in rows.itertuples()
        )
        out.append(
            f"With {e:.0%} errors, cooperation in more than half of all moves becomes "
            f"stable at a multiplier of {parts} players."
        )
    out.append(
        "Remembering only the last round (All-or-None) needs "
        + ", ".join(
            f"{stable_all_or_none(int(n)):.2f} with {int(n)}"
            for n in sorted(set(simple.n))
        )
        + " players even when errors are rare."
    )
    pairs = full.merge(
        simple, on=["n", "noise", "multiplier"], suffixes=("", "_simple")
    )
    lost = pairs.best - pairs.best_simple
    out.append(
        "Asking only whether everyone else is good gives as much cooperation as counting "
        f"how many are in {int((lost < 0.005).sum())} of {len(pairs)} cases with groups of "
        f"up to {int(pairs.n.max())}. The most it loses is {lost.max():.0%}."
    )
    counts = table[table.part == "count"]
    out.append(
        f"In groups of 3 with {p['count_noise']:.0%} errors the number of stable pairs is "
        + ", ".join(f"{int(r.stable)} at {r.multiplier:g}" for r in counts.itertuples())
        + f", out of {int(counts.searched.iloc[0]):,}."
    )
    return out


study(
    Study(
        name="group-reputation",
        question="Can reputation replace aim when everyone gets the same move?",
        method=(
            "A public goods game in which players are seen as good or bad, make one "
            "move for the whole group and are judged by a shared norm. Every norm and "
            "every way of acting is checked against every rare alternative, after "
            "arXiv 2604.25175. For groups of 4 and more, norms and residents may only "
            "ask whether all co-players are good, while mutants may count them. All "
            "results are exact for an endless population that agrees on who is good."
        ),
        compute=_compute,
        plot=_plot,
        findings=_say,
        params={
            "sizes": [2, 3, 4, 5, 6, 7],
            "full_sizes": [2, 3],
            "noises": [0.001, 0.003, 0.01, 0.02, 0.05, 0.1, 0.15],
            "shown_noises": [0.01, 0.05, 0.1],
            "shown_multipliers": [1.1, 1.5],
            "count_noise": 0.02,
            "multipliers": [1.02, 1.1, 1.3, 1.5, 1.75, 2.0],
        },
        quick={
            "sizes": [2, 3, 4],
            "full_sizes": [2],
            "noises": [0.01, 0.05],
            "shown_noises": [0.01, 0.05],
            "multipliers": [1.1, 2.0],
        },
    )
)
