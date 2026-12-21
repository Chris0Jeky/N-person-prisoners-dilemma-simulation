"""Study: how much of the Collaborative Hill survives when votes are shared?"""

import numpy as np
import pandas as pd

from npdl.social.votes import Voter, expected_cooperation, make_layout, simulate_votes
from npdl.studies import style
from npdl.studies.core import Study, mean_and_error, study


def _tft_votes(agents, vote_size, explore, replicates, rounds, seed):
    voters = [Voter("tft", explore=explore)] * (agents - 1) + [Voter("defect")]
    exact = expected_cooperation(voters, vote_size)[:-1].mean()
    sample = simulate_votes(voters, vote_size, rounds, replicates, seed, rounds // 2)
    shuffled = [
        expected_cooperation(
            voters,
            vote_size,
            layout=make_layout(agents, vote_size, np.random.default_rng(seed + i)),
        )[:-1].mean()
        for i in range(5)
    ]
    return {
        "part": "noisy",
        "agents": agents,
        "vote_size": vote_size,
        "explore": explore,
        "exact": exact,
        "exact_random_blocks": float(np.mean(shuffled)),
        **mean_and_error(sample.cooperation[-1, :, :-1].mean(1)),
    }


def _collapse(agents, vote_size, rounds):
    voters = [Voter("tft")] * (agents - 1) + [Voter("defect")]
    path = expected_cooperation(voters, vote_size, rounds=rounds)[:, :-1].mean(1)
    return [
        {
            "part": "collapse",
            "agents": agents,
            "vote_size": vote_size,
            "round": t + 1,
            "exact": value,
        }
        for t, value in enumerate(path)
    ]


def _learning_votes(agents, learners, vote_size, replicates, rounds, seed):
    voters = [Voter("q_learning", explore=0.1)] * learners
    voters += [Voter("tft", explore=0.1)] * (agents - learners)
    sample = simulate_votes(voters, vote_size, rounds, replicates, seed, rounds // 10)
    late = sample.cooperation[-1, :, :learners].mean(1)
    return {
        "part": "learning",
        "agents": agents,
        "learners": learners,
        "vote_size": vote_size,
        **mean_and_error(late),
    }


def _vote_dial(p, run):
    if p["agents"] < 3:
        raise ValueError("vote-dial needs at least 3 agents to share a vote")
    sizes = [s for s in range(1, p["agents"]) if (p["agents"] - 1) % s == 0]
    noisy = run(
        _tft_votes,
        [
            (p["agents"], s, e, p["replicates"], p["rounds"], p["seed"])
            for e in p["explore"]
            for s in sizes
        ],
    )
    collapse = run(_collapse, [(p["agents"], s, p["collapse_rounds"]) for s in sizes])
    few = p["learning_agents"]
    learning = run(
        _learning_votes,
        [
            (few, k, s, p["learning_replicates"], p["learning_rounds"], p["seed"])
            for k in (few, few // 2)
            for s in range(1, few)
            if (few - 1) % s == 0
        ],
    )
    return pd.DataFrame(noisy + [r for rows in collapse for r in rows] + learning)


def _plot_vote_dial(table, p):
    figure, (left, middle, right) = style.panels(
        3, "From the Collaborative Hill to the Tragic Valley, one shared vote at a time"
    )
    noisy = table[table.part == "noisy"]
    for colour, (explore, rows) in zip(
        style.ordered(len(p["explore"])), noisy.groupby("explore")
    ):
        left.plot(
            rows.vote_size, rows.exact, color=colour, lw=2, label=f"{explore:.0%}"
        )
        left.errorbar(
            rows.vote_size, rows["mean"], rows.ci95, fmt="o", ms=5, color=colour
        )
    style.dress(
        left,
        f"{p['agents'] - 1} TFT agents and 1 defector\n(line exact, dots simulated)",
        "co-players sharing one vote",
        "cooperation of TFT agents",
        legend="exploration",
    )
    left.set_ylim(0, 1.0)
    left.set_xscale("log")
    ticks = sorted(noisy.vote_size.unique())
    left.set_xticks(ticks, [str(int(t)) for t in ticks])
    left.minorticks_off()

    collapse = table[table.part == "collapse"]
    groups = list(collapse.groupby("vote_size"))
    for colour, (size, rows) in zip(style.ordered(len(groups)), groups):
        middle.plot(rows["round"], rows.exact, color=colour, lw=2, label=f"{int(size)}")
    style.dress(
        middle,
        "The same group without noise (exact)",
        "round",
        "cooperation of TFT agents",
        legend="co-players per vote",
        share=True,
    )

    learning = table[table.part == "learning"]
    names = {p["learning_agents"]: "all learners"}
    for colour, (count, rows) in zip(
        style.CATEGORICAL, learning.groupby("learners", sort=False)
    ):
        rest = p["learning_agents"] - int(count)
        right.errorbar(
            rows.vote_size,
            rows["mean"],
            rows.ci95,
            fmt="o-",
            ms=6,
            lw=2,
            color=colour,
            label=names.get(int(count), f"{int(count)} learners, {rest} TFT"),
        )
    right.axhline(0.05, color=style.MUTED, lw=1, ls=":")
    right.text(1, 0.01, "exploration floor", color=style.MUTED, fontsize=8.5)
    style.dress(
        right,
        f"Q-learners in groups of {p['learning_agents']} (mean, 95% CI)",
        "co-players sharing one vote",
        "late cooperation of learners",
        legend="group",
    )
    right.set_ylim(0, 1.0)
    right.set_xticks(sorted(learning.vote_size.unique()))
    return figure


def _say_vote_dial(table, p):
    noisy = table[(table.part == "noisy")]
    middle = p["explore"][len(p["explore"]) // 2]
    rows = noisy[noisy.explore == middle].set_index("vote_size").exact
    top, second, bottom = rows.iloc[0], rows.iloc[1], rows.iloc[-1]
    lost = (top - second) / (top - bottom)
    out = [
        f"With {middle:.0%} exploration, TFT agents cooperate {top:.1%} of the time under "
        f"pairwise voting and {bottom:.1%} under neighbourhood voting. Letting just "
        f"two co-players share a vote gives {second:.1%}, which is {lost:.0%} of the "
        "whole drop."
    ]
    worst = (noisy["mean"] - noisy.exact).abs().max()
    layouts = (noisy.exact_random_blocks - noisy.exact).abs().max()
    out.append(
        f"Simulation and exact theory differ by at most {worst:.4f} over "
        f"{len(noisy)} settings. Random instead of regular blocks move the exact "
        f"value by at most {layouts:.4f}."
    )
    collapse = table[table.part == "collapse"]
    half = {
        int(s): rows[rows.exact < 0.5]["round"].min()
        for s, rows in collapse.groupby("vote_size")
    }
    times = ", ".join(f"{s}: round {int(t)}" for s, t in half.items() if t == t)
    out.append(
        "Without noise, only pairwise voting keeps the hill. For every other vote "
        f"size cooperation decays to zero; it first drops below one half at {times} "
        "(co-players per vote: round)."
    )
    learning = table[table.part == "learning"]
    for count, rows in learning.groupby("learners", sort=False):
        text = ", ".join(
            f"{r.mean_:.3f} ± {r.ci95:.3f} at {int(r.vote_size)}"
            for r in rows.rename(columns={"mean": "mean_"}).itertuples()
        )
        rest = p["learning_agents"] - int(count)
        who = f"{int(count)} Q-learners" + (f" with {rest} TFT agents" if rest else "")
        out.append(f"{who}: late cooperation {text} co-players per vote.")
    return out


study(
    Study(
        name="vote-dial",
        question="How much of the Collaborative Hill survives when votes are shared?",
        method=(
            "The paper's two voting models are the ends of a dial: one co-player per "
            "vote (pairwise) or all of them (neighbourhood). Payoffs are the same at "
            "every setting. TFT results are exact and checked by simulation; "
            "Q-learning results are simulated."
        ),
        compute=_vote_dial,
        plot=_plot_vote_dial,
        findings=_say_vote_dial,
        params={
            "agents": 13,
            "explore": [0.02, 0.1, 0.3],
            "replicates": 200,
            "rounds": 2000,
            "collapse_rounds": 120,
            "learning_agents": 7,
            "learning_replicates": 100,
            "learning_rounds": 20000,
            "seed": 1,
        },
        quick={
            "agents": 7,
            "replicates": 40,
            "rounds": 400,
            "learning_replicates": 10,
            "learning_rounds": 1000,
        },
    )
)
