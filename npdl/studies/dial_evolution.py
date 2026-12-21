"""Study: can evolution hold the Hill when several people share a vote?"""

import numpy as np
import pandas as pd

from npdl.social.evolution import evolve_repeated
from npdl.social.games import custom_game, linear_dilemma
from npdl.social.populations import evolve_population
from npdl.social.repeated import pure_strategies, tables
from npdl.social.votes import Voter, expected_cooperation, make_mutual_layout
from npdl.studies import style
from npdl.studies.core import Study, study


def _circles(agents, explore):
    """Tit-for-Tat beside one defector, with and without mutual blocks."""
    mutual = make_mutual_layout(agents)
    shared = int((mutual.block[0] == 0).sum())
    voters = [Voter("tft", explore=explore)] * (agents - 1)
    voters += [Voter("defect", explore=explore)]

    def tft(vote_size, layout=None):
        found = expected_cooperation(voters, vote_size, layout=layout)
        return float(found[:-1].mean())

    return {
        "part": "circles",
        "agents": agents,
        "vote_size": shared,
        "explore": explore,
        "pairwise": tft(1),
        "mutual": tft(shared, mutual),
        "overlapping": tft(shared),
        "one_vote": tft(agents - 1),
    }


def _rare(vote_size, error, population, beta):
    n = vote_size + 1
    # Payoffs scaled as in evolve_population, so beta means the same in both
    pay = linear_dilemma(n)
    low, high = pay.defector[0], pay.cooperator[-1]
    game = custom_game(
        *((np.array([pay.cooperator, pay.defector]) - low) / (high - low))
    )
    result = evolve_repeated(game, tables(pure_strategies(n)), population, beta, error)
    return {
        "part": "rare",
        "vote_size": vote_size,
        "error": error,
        "mean": result.cooperation,
    }


def _large(part, vote_size, error, mutation, size, beta, generations, start, seed):
    n = vote_size + 1
    size -= size % n
    window = generations // 20
    result = evolve_population(
        linear_dilemma(n),
        size,
        mutation,
        beta,
        error,
        generations=generations,
        window=window,
        seed=seed,
        start=start,
    )
    return {
        "part": part,
        "vote_size": vote_size,
        "error": error,
        "mutation": mutation,
        "size": size,
        "start": start,
        "seed": seed,
        "mean": float(result.cooperation[10:].mean()),
        "third_quarter": float(result.cooperation[10:15].mean()),
        "last_quarter": float(result.cooperation[15:].mean()),
        "after_all_cooperate": float(result.strategy[1, -1]),
        "after_one_defects": float(result.strategy[1, -2]) if n > 2 else np.nan,
        "after_all_defect": float(result.strategy[0, 0]),
    }


def _compute(p, run):
    rows = run(_circles, [(a, e) for a in p["agents"] for e in p["explore"]])
    rows += run(
        _rare,
        [
            (v, e, p["rare_population"], p["beta"])
            for v in p["vote_sizes"]
            for e in p["errors"]
        ],
    )
    settings = [("noise", e, p["mutation"], p["population"]) for e in p["errors"]]
    settings += [
        ("mutation", p["base_error"], m, p["population"]) for m in p["mutations"]
    ]
    settings += [("size", p["base_error"], p["mutation"], s) for s in p["populations"]]
    work = [
        (
            part,
            v,
            error,
            mutation,
            size,
            p["beta"],
            p["generations"],
            ("defect", "random")[i % 2],
            p["seed"] + i,
        )
        for part, error, mutation, size in settings
        for v in p["vote_sizes"]
        for i in range(p["replicates"])
    ]
    return pd.DataFrame(rows + run(_large, work))


def _runs(axis, rows, by, colour, label, spread):
    """Draw every run as a dot, set a little apart, and their mean as a line."""
    means = rows.groupby(by)["mean"].mean()
    axis.plot(means.index, means, "-", lw=2, color=colour, label=label)
    axis.plot(rows[by] * spread, rows["mean"], "o", ms=4, alpha=0.6, color=colour)


def _name(vote_size):
    return "1 (pairwise vote)" if vote_size == 1 else f"{vote_size}"


def _plot(table, p):
    figure, (left, middle, right) = style.panels(
        3,
        "Evolution holds the Hill reliably with pairwise votes, by luck with shared ones",
    )
    circles = table[(table.part == "circles")]
    agents = int(circles.agents.iloc[len(circles) // 2])
    rows = circles[circles.agents == agents]
    size = int(rows.vote_size.iloc[0])
    lines = {
        "pairwise": "a vote for each",
        "mutual": f"{size} per vote, closed circles",
        "overlapping": f"{size} per vote, open circles",
        "one_vote": "one vote for all",
    }
    for colour, (column, label) in zip(style.CATEGORICAL, lines.items()):
        left.plot(
            rows.explore, rows[column], "o-", ms=4, lw=2, color=colour, label=label
        )
    style.dress(
        left,
        f"{agents - 1} TFT agents and 1 defector (exact)",
        "exploration rate",
        "cooperation of TFT agents",
        legend="votes",
        where="lower right",
    )
    left.set_ylim(0, 0.55)

    noise = table[table.part == "noise"]
    rare = table[table.part == "rare"]
    sizes = sorted(noise.vote_size.unique())
    colours = dict(zip(sizes, style.ordered(len(sizes))))
    for v in sizes:
        _runs(
            middle,
            noise[noise.vote_size == v],
            "error",
            colours[v],
            _name(int(v)),
            1.12 ** (v - 2),
        )
        exact = rare[rare.vote_size == v]
        middle.plot(exact.error, exact["mean"], color=colours[v], lw=1.2, ls=":")
    middle.set_xscale("log")
    style.dress(
        middle,
        f"Evolution, {p['population']} players, one dot per run\n(dotted: rare mutation, exact)",
        "chance that a move goes wrong",
        "cooperation rate",
        legend="co-players per vote",
        share=True,
        where="upper right",
    )

    variety = pd.concat(
        [
            table[table.part == "mutation"],
            noise[noise.error == p["base_error"]],
        ]
    )
    for v in sizes:
        _runs(
            right,
            variety[variety.vote_size == v],
            "mutation",
            colours[v],
            _name(int(v)),
            1.08 ** (v - 2),
        )
    right.set_xscale("log")
    style.dress(
        right,
        f"The same by mutation rate, same colours\n({p['base_error']:.0%} of moves go wrong)",
        "chance to try a new strategy",
        "cooperation rate",
        share=True,
    )
    return figure


def _say(table, p):
    circles = table[table.part == "circles"]
    explore = p["explore"][len(p["explore"]) // 2]
    out = []
    parts = [
        f"{r.mutual:.1%} against {r.overlapping:.1%} for {int(r.agents)} agents with "
        f"{int(r.vote_size)} per vote"
        for r in circles[circles.explore == explore].itertuples()
    ]
    out.append(
        "It matters whether the people who share my vote also share theirs. With "
        f"{explore:.0%} exploration Tit-for-Tat agents beside one defector cooperate "
        f"{'; '.join(parts)} (closed circles against open ones). A closed circle keeps "
        "a defection inside it."
    )
    noise = table[table.part == "noise"]
    calm = noise[noise.error <= p["base_error"]]
    high = {
        "pairwise votes": calm[calm.vote_size == 1]["mean"] > 0.8,
        "shared votes": calm[calm.vote_size > 1]["mean"] > 0.8,
    }
    out.append(
        f"With at most {p['base_error']:.0%} of moves going wrong, "
        + " and ".join(
            f"{int(x.sum())} of {len(x)} runs with {name}" for name, x in high.items()
        )
        + " end above 80% cooperation. The other runs with shared votes settle lower, "
        "often near one half, and can stay there for the whole run."
    )
    for v, rows in noise.groupby("vote_size"):
        who = "Pairwise votes" if v == 1 else f"{int(v)} co-players per vote"
        parts = ", ".join(
            f"{x.mean():.0%} at {e:g} ({x.min():.0%} to {x.max():.0%})"
            for e, x in rows.groupby("error")["mean"]
        )
        out.append(
            f"{who}: mean cooperation (lowest to highest run) is {parts}, by the chance "
            "that a move goes wrong."
        )
    rare = table[table.part == "rare"]
    out.append(
        "If mutations are rare, so that only two strategies ever meet, cooperation "
        f"stays between {rare['mean'].min():.0%} and {rare['mean'].max():.0%} in every "
        f"case, pairwise votes included. That model has {p['rare_population']} players "
        "and only all-or-nothing rules, so variety is not the only difference."
    )
    for part, by, form in (
        ("mutation", "mutation", "{:g}"),
        ("size", "size", "{:g} players"),
    ):
        for v, rows in table[table.part == part].groupby("vote_size"):
            parts = ", ".join(
                f"{x.mean():.0%} at {form.format(k)} ({x.min():.0%} to {x.max():.0%})"
                for k, x in rows.groupby(by)["mean"]
            )
            out.append(f"By {by}, with {int(v)} per vote: {parts}.")
    grown = noise[(noise["mean"] > 0.8)]
    if len(grown):
        big = grown[grown.vote_size > 1]
        shown = big if len(big) else grown
        out.append(
            "Where shared votes hold the Hill, players almost always cooperate after a "
            f"unanimous round ({shown.after_all_cooperate.mean():.0%}) and rarely after "
            f"a single defection ({shown.after_one_defects.mean():.0%})."
        )
    drift = (noise.last_quarter - noise.third_quarter).abs()
    out.append(
        f"Half of the runs start from pure defection and half from random strategies. "
        f"Between the third and the last quarter single runs still move by "
        f"{drift.median():.3f} (median) and at most {drift.max():.2f}. Populations stay in "
        "one habit for a long time and then switch, so a mean over runs is a rough guide "
        "for shared votes."
    )
    return out


study(
    Study(
        name="dial-evolution",
        question="Can evolution hold the Hill when several people share a vote?",
        method=(
            "With the paper's payoffs. First, whether my circle also groups me: blocks "
            "from finite projective planes, in which any two agents share exactly one "
            "block, against blocks that overlap at random (exact). Closed blocks of k "
            "co-players are separate repeated games of k + 1, so evolution along the "
            "dial can be studied there: exactly when mutations are rare, and by "
            "simulating a large population that keeps trying new memory-one "
            "strategies, the process of arXiv 2608.06147 extended from pairs to "
            "groups."
        ),
        compute=_compute,
        plot=_plot,
        findings=_say,
        params={
            "agents": [7, 13, 21],
            "explore": [0.02, 0.05, 0.1, 0.2, 0.3],
            "vote_sizes": [1, 2, 3],
            "errors": [0.0001, 0.001, 0.003, 0.01, 0.03, 0.1],
            "base_error": 0.01,
            "mutation": 0.01,
            "mutations": [0.001, 0.003, 0.03],
            "population": 1200,
            "populations": [240],
            "rare_population": 100,
            "beta": 5.0,
            "generations": 60_000,
            "replicates": 6,
            "seed": 1,
        },
        quick={
            "agents": [7, 13],
            "explore": [0.05, 0.1],
            "vote_sizes": [1, 2],
            "errors": [0.0001, 0.01],
            "mutations": [0.05],
            "population": 60,
            "populations": [30],
            "generations": 200,
            "replicates": 2,
        },
    )
)
