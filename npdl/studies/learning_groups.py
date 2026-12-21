"""Study: when do learners in a group settle on cooperation?"""

import numpy as np
import pandas as pd

from npdl.social.games import linear_dilemma, public_goods
from npdl.social.learning import learn_together, stability_margin
from npdl.social.repeated import all_d, all_or_none
from npdl.studies import style
from npdl.studies.catalogue import _crossing
from npdl.studies.core import Study, mean_and_error, study

STARTS = {"cooperating": all_or_none, "defecting": all_d}


def predicted_multiplier(n: int, explore: float, discount: float) -> float:
    """Multiplier above which All-or-None is the harder habit to leave."""
    from scipy.optimize import brentq

    def lead(r):
        game = public_goods(n, r)
        return stability_margin(
            game, all_or_none(n), explore, discount
        ) - stability_margin(game, all_d(n), explore, discount)

    low, high = 1 + 1e-6, n - 1e-6
    return float(brentq(lead, low, high)) if lead(low) < 0 < lead(high) else np.nan


def _learn(part, n, x, rate, explore, discount, rounds, replicates, seed):
    if part == "paper":
        game = linear_dilemma(n, R=x)
    else:
        game = public_goods(n, x)
    by_start = {}
    habits = []
    for name, habit in STARTS.items():
        runs = [
            learn_together(game, rate, explore, discount, rounds, seed + i, habit(n))
            for i in range(replicates)
        ]
        by_start[name] = [r.cooperation for r in runs]
        habits += [r.all_or_none for r in runs]
    # One observation per seed: the mean of its two starts
    values = np.mean(list(by_start.values()), axis=0)
    return {
        "part": part,
        "n": n,
        "x": x,
        "rate": rate,
        "explore": explore,
        "discount": discount,
        **mean_and_error(values),
        "all_or_none": float(np.mean(habits)),
        "start_gap": float(
            np.mean(by_start["cooperating"]) - np.mean(by_start["defecting"])
        ),
    }


def _compute(p, run):
    base = (p["rate"], p["explore"], p["discount"])
    settings = [base]
    settings += [(v, *base[1:]) for v in p["other_rates"]]
    settings += [(base[0], v, base[2]) for v in p["other_explore"]]
    settings += [(*base[:2], v) for v in p["other_discounts"]]
    work = []
    for i, setting in enumerate(settings):
        for n in p["sizes"]:
            for share in np.linspace(0.05, 0.95, p["points"]):
                x = float(1 + share * (n - 1))
                part = "base" if i == 0 else "other"
                work.append((part, n, x, *setting))
    work += [
        ("paper", n, float(R), *base) for n in p["paper_sizes"] for R in p["rewards"]
    ]
    tail = (p["replicates"], p["seed"])
    rounds = {"base": p["rounds"], "paper": p["rounds"], "other": p["other_rounds"]}
    table = pd.DataFrame(run(_learn, [(*w, rounds[w[0]], *tail) for w in work]))
    table["predicted"] = [
        (
            np.nan
            if r.part == "paper"
            else predicted_multiplier(r.n, r.explore, r.discount)
        )
        for r in table.itertuples()
    ]
    return table


def thresholds(table: pd.DataFrame) -> pd.DataFrame:
    """Predicted and simulated multiplier at which cooperation reaches one half."""
    rows = []
    goods = table[table.part != "paper"].rename(columns={"mean": "cooperation"})
    keys = ["n", "rate", "explore", "discount"]
    for key, part in goods.groupby(keys, sort=False):
        rows.append(
            {
                **dict(zip(keys, key)),
                "predicted": part.predicted.iloc[0],
                "simulated": _crossing(part.sort_values("x"), "x"),
            }
        )
    return pd.DataFrame(rows)


def _plot(table, p):
    figure, (left, middle, right) = style.panels(
        3,
        "Learners can climb the Hill alone, but larger groups need far better payoffs",
    )
    base = table[table.part == "base"]
    groups = list(base.groupby("n"))
    colours = dict(zip([n for n, _ in groups], style.ordered(len(groups))))
    for n, rows in groups:
        left.errorbar(
            rows.x,
            rows["mean"],
            rows.ci95,
            fmt="o-",
            ms=4,
            lw=2,
            color=colours[n],
            label=f"{n}",
        )
        left.axvline(rows.predicted.iloc[0], color=colours[n], lw=1, ls=":")
    style.dress(
        left,
        "Q-learners in a public goods game\n(dotted: predicted switch)",
        "multiplication factor r",
        "cooperation rate",
        legend="group size",
        share=True,
        where="upper left",
    )

    found = thresholds(table).dropna()
    for n, rows in found.groupby("n"):
        middle.plot(
            rows.predicted, rows.simulated, "o", ms=6, color=colours[n], label=f"{n}"
        )
    ends = [1.2, max(found.predicted.max(), found.simulated.max()) + 0.2]
    middle.plot(ends, ends, color=style.MUTED, lw=1, ls=":")
    style.dress(
        middle,
        "Switch to cooperation across learning\nsettings (dotted: perfect prediction)",
        "predicted r",
        "simulated r",
        legend="group size",
        where="upper left",
    )

    paper = list(table[table.part == "paper"].groupby("n"))
    for colour, (n, rows) in zip(style.ordered(len(paper)), paper):
        label = "2 (pairwise vote)" if n == 2 else f"{n} (one vote)"
        right.errorbar(
            rows.x,
            rows["mean"],
            rows.ci95,
            fmt="o-",
            ms=4,
            lw=2,
            color=colour,
            label=label,
        )
    right.axvline(3, color=style.MUTED, lw=1, ls=":")
    right.text(3.03, 0.93, "the paper", color=style.MUTED, fontsize=8.5)
    style.dress(
        right,
        "The paper's dilemma with a larger\nreward R (T = 5, P = 1, S = 0)",
        "reward for mutual cooperation, R",
        "cooperation rate",
        legend="players per game",
        share=True,
        where="center left",
    )
    return figure


def _say(table, p):
    found = thresholds(table)
    base = found[
        (found.rate == p["rate"])
        & (found.explore == p["explore"])
        & (found.discount == p["discount"])
    ]
    pairs = ", ".join(
        f"{r.simulated:.2f} for {int(r.n)} (predicted {r.predicted:.2f})"
        for r in base.dropna().itertuples()
    )
    out = [
        "Q-learners cooperate at least half the time once the multiplier passes "
        f"{pairs}. The prediction is where All-or-None becomes harder to unlearn "
        "than always defecting."
    ]
    known = found.dropna()
    error = known.simulated - known.predicted
    by_size = ", ".join(
        f"{error[known.n == n].mean():+.2f} for {int(n)}" for n in sorted(set(known.n))
    )
    out.append(
        f"Over {len(known)} combinations of group size, learning rate, exploration and "
        f"discount, the simulated switch minus the predicted one averages {by_size} "
        "players."
    )
    rows = table[(table.part == "base") & (table["mean"] > 0.5)]
    share = ", ".join(
        f"{part.all_or_none.max():.0%} for {int(n)}" for n, part in rows.groupby("n")
    )
    out.append(
        "When they cooperate, all of them follow All-or-None for at most this share of "
        f"rounds: {share} players. Larger groups cooperate through mixed habits "
        "instead."
    )
    paper = table[table.part == "paper"].rename(columns={"mean": "cooperation"})
    at = {n: rows.set_index("x").cooperation for n, rows in paper.groupby("n")}
    now = ", ".join(f"{v[3.0]:.1%} with {n}" for n, v in at.items() if 3.0 in v.index)
    need = []
    for n, rows in paper.groupby("n"):
        x = _crossing(rows, "x")
        top = rows.x.max()
        need.append(f"{x:.2f} with {n}" if x == x else f"more than {top:g} with {n}")
    out.append(
        f"With the paper's payoffs learners alone cooperate {now} players per game. "
        "To cooperate half the time they need a reward for mutual cooperation of "
        f"{', '.join(need)}, where the temptation is 5."
    )
    gap = table.start_gap.abs()
    out.append(
        "Runs that start from cooperative values and runs that start from defecting "
        f"ones end within {gap.quantile(0.9):.3f} of each other in 90% of settings. The "
        f"largest gap is {gap.max():.3f}, so close to a switch some runs still "
        "remember their start."
    )
    return out


study(
    Study(
        name="learning-groups",
        question="When do learners in a group settle on cooperation by themselves?",
        method=(
            "Groups of independent Q-learners play a public goods game, seeing their own "
            "last move and how many others cooperated. A published two-player argument "
            "(arXiv 2607.13607) is extended to groups: the habit whose two choices "
            "differ most in value, in its weakest situation, is the hardest to "
            "unlearn. The prediction is exact; cooperation is simulated, half of the "
            "runs starting from cooperative and half from defecting values."
        ),
        compute=_compute,
        plot=_plot,
        findings=_say,
        params={
            "sizes": [2, 3, 4, 5],
            "points": 13,
            "rate": 0.1,
            "explore": 0.1,
            "discount": 0.9,
            "other_rates": [0.15, 0.2],
            "other_explore": [0.15, 0.2],
            "other_discounts": [0.6, 0.97],
            "paper_sizes": [2, 4, 7],
            "rewards": [
                2.6,
                2.8,
                3.0,
                3.2,
                3.4,
                3.6,
                3.8,
                4.0,
                4.2,
                4.4,
                4.6,
                4.8,
                4.95,
            ],
            "rounds": 30_000_000,
            "other_rounds": 10_000_000,
            "replicates": 3,
            "seed": 1,
        },
        quick={
            "sizes": [2, 3],
            "points": 5,
            "other_rates": [],
            "other_explore": [],
            "other_discounts": [0.6],
            "paper_sizes": [2, 4],
            "rewards": [3.0, 4.9],
            "rounds": 20_000,
            "other_rounds": 20_000,
            "replicates": 2,
        },
    )
)
