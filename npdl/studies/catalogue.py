"""The studies that ship with the simulator."""

from itertools import product
from typing import Any, Dict, List

import networkx as nx
import numpy as np
import pandas as pd

from npdl.social.evolution import evolve_repeated, population_chain
from npdl.social.games import collective_risk, public_goods
from npdl.social.institutions import BEHAVIOURS, PunishmentGame, evolve_institutions
from npdl.social.networks import critical_ratio, random_groups, simulate_groups
from npdl.social.repeated import pure_strategies, tables
from npdl.social.votes import Voter, expected_cooperation, make_layout, simulate_votes
from npdl.studies import style
from npdl.studies.core import Study, mean_and_error, study

# --------------------------------------------------------------------------
# vote-dial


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

# --------------------------------------------------------------------------
# group-size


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


def _crossing(rows, x, level=0.5):
    """First x at which cooperation passes ``level``, interpolated."""
    xs, ys = rows[x].to_numpy(), rows.cooperation.to_numpy()
    above = np.flatnonzero(ys >= level)
    if not len(above):
        return float("nan")
    i = above[0]
    if i == 0:
        return float(xs[0])
    return float(np.interp(level, [ys[i - 1], ys[i]], [xs[i - 1], xs[i]]))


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
            f"{n}: {_crossing(rows, 'r'):.2f} (predicted {stable_all_or_none(n):.2f})"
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
            f"{_crossing(rows, 'per_capita_return'):.2f} for groups of {n}"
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

# --------------------------------------------------------------------------
# changing-games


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
        world: _crossing(rows, "good")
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

# --------------------------------------------------------------------------
# exit-and-punishment


def _institution(n, r, fine, exit_allowed, size, beta):
    behaviours = [b for b in BEHAVIOURS if exit_allowed or b != "loner"]
    game = PunishmentGame(n=n, r=r, fine=fine)
    shares = evolve_institutions(game, behaviours, size, beta, "fermi")
    return {
        "n": n,
        "fine": fine,
        "exit": exit_allowed,
        **{b: shares.get(b, 0.0) for b in BEHAVIOURS},
    }


def _exit_and_punishment(p, run):
    grid = [(n, p["fines"][-1]) for n in p["sizes"]]
    grid += [(p["sizes"][0], fine) for fine in p["fines"][:-1]]
    work = [
        (n, p["r"], fine, e, p["population"], p["beta"])
        for e in (True, False)
        for n, fine in grid
    ]
    table = pd.DataFrame(run(_institution, work))
    table["contributing"] = table.cooperator + table.punisher
    return table


def _plot_exit_and_punishment(table, p):
    figure, (left, right) = style.panels(
        2, "Costly punishment with and without the right to leave", width=5.2
    )
    top, small = p["fines"][-1], p["sizes"][0]
    rows = table[table.exit & (table.fine == top)]
    for colour, name in zip(
        style.CATEGORICAL, ("punisher", "cooperator", "loner", "defector")
    ):
        left.plot(rows.n, rows[name], "o-", lw=2, ms=5, color=colour, label=name)
    style.dress(
        left,
        f"Voluntary game, fine {top:g} (exact)",
        "group size",
        "share of time",
        legend="everyone is a",
        share=True,
        where="center right",
    )
    for colour, exit_allowed in zip(style.CATEGORICAL, (True, False)):
        rows = table[(table.exit == exit_allowed) & (table.n == small)].sort_values(
            "fine"
        )
        name = "voluntary" if exit_allowed else "compulsory"
        right.plot(
            rows.fine, rows.contributing, "o-", ms=5, lw=2, color=colour, label=name
        )
    style.dress(
        right,
        f"Groups of {small} (exact)",
        "fine each punisher takes from each defector",
        "share of time everyone contributes",
        legend="game",
        share=True,
        where="center right",
    )
    return figure


def _say_exit_and_punishment(table, p):
    top, small, large = p["fines"][-1], p["sizes"][0], p["sizes"][-1]
    full = table[table.fine == top]
    free = full[full.exit].set_index("n")
    bound = full[~full.exit]
    by_fine = table[table.exit & (table.n == small)].set_index("fine")
    return [
        f"With a fine of {top:g} and the right to leave, everyone is a punisher "
        f"{free.punisher[small]:.0%} of the time in groups of {small} and "
        f"{free.punisher[large]:.0%} in groups of {large}.",
        "Without exit, contributors hold the population at most "
        f"{table[~table.exit].contributing.max():.1%} of the time at any size or fine, "
        f"and defectors at least {bound.defector.min():.1%} at the highest fine.",
        f"In groups of {small} with exit, everyone contributes "
        f"{by_fine.contributing[min(p['fines'])]:.0%} of the time at a fine of "
        f"{min(p['fines']):g} and {by_fine.contributing[top]:.0%} at {top:g}.",
        "Mutations are rare here, so at most two behaviours meet at a time.",
    ]


study(
    Study(
        name="exit-and-punishment",
        question="Does the right to leave help costly punishment take hold?",
        method=(
            "Cooperators, defectors, loners and punishers in the model of Hauert et "
            "al. (2007), extended over group sizes and fines, with imitation by the "
            "Fermi rule. Exact under rare mutation; the tests reproduce the published "
            "distributions of the original model."
        ),
        compute=_exit_and_punishment,
        plot=_plot_exit_and_punishment,
        findings=_say_exit_and_punishment,
        params={
            "sizes": [5, 6, 8, 10, 12, 15, 20],
            "r": 3.0,
            "fines": [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0],
            "population": 100,
            "beta": 1.0,
        },
        quick={"sizes": [5, 8], "fines": [0.0, 1.0]},
    )
)

# --------------------------------------------------------------------------
# collective-risk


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

# --------------------------------------------------------------------------
# networks

_FAMILIES = {
    "random regular": lambda n, k, s: nx.random_regular_graph(k, n, seed=s),
    "small world": lambda n, k, s: nx.connected_watts_strogatz_graph(n, k, 0.1, seed=s),
    "random": lambda n, k, s: nx.gnm_random_graph(n, n * k // 2, seed=s),
    "scale-free": lambda n, k, s: nx.barabasi_albert_graph(n, k // 2, seed=s),
}


def _threshold(family, agents, degree, seed):
    for attempt in range(1000):
        graph = _FAMILIES[family](agents, degree, seed + 10_000 * attempt)
        if nx.is_connected(graph):
            break
    degrees = np.array([d for _, d in graph.degree()], dtype=float)
    return {
        "family": family,
        "degree": degree,
        "seed": seed,
        "mean_degree": degrees.mean(),
        "unevenness": (degrees**2).mean() / degrees.mean() ** 2,
        "critical_ratio": critical_ratio(graph),
        "even_ratio": (agents - 2) / (agents / degrees.mean() - 2),
    }


def _networks(p, run):
    work = [
        (f, p["agents"], k, p["seed"] + i)
        for f in _FAMILIES
        for k in p["degrees"]
        for i in range(p["graphs"])
    ]
    return pd.DataFrame(run(_threshold, work))


def _network_summary(table):
    rows = []
    for (family, degree), part in table.groupby(["family", "degree"], sort=False):
        rows.append(
            {"family": family, "degree": degree, **mean_and_error(part.critical_ratio)}
        )
    return pd.DataFrame(rows)


def _plot_networks(table, p):
    figure, (left, right) = style.panels(
        2, "The benefit cooperation needs, by network", width=5.2
    )
    summary = _network_summary(table)
    top = max(p["degrees"])
    left.plot([0, top], [0, top], color=style.MUTED, lw=1, ls=":")
    left.text(
        top, top * 0.82, "b/c = degree", color=style.MUTED, fontsize=8.5, ha="right"
    )
    for colour, family in zip(style.CATEGORICAL, _FAMILIES):
        rows = summary[summary.family == family]
        left.errorbar(
            rows.degree,
            rows["mean"],
            rows.ci95,
            fmt="o-",
            ms=5,
            lw=2,
            color=colour,
            label=family,
        )
        points = table[table.family == family]
        right.scatter(
            points.unevenness,
            100 * (points.critical_ratio / points.even_ratio - 1),
            s=22,
            color=colour,
            edgecolor="white",
            linewidth=0.5,
            label=family,
        )
    style.dress(
        left,
        f"{p['agents']} agents, mean and 95% CI over graphs",
        "mean degree",
        "benefit / cost needed",
        legend="network",
        where="upper left",
    )
    style.dress(
        right,
        "Each dot is one graph, compared with an even\nnetwork of the same mean degree (exact)",
        "unevenness of links, <k²> / <k>²",
        "extra benefit / cost needed (%)",
        legend="network",
        where="upper left",
    )
    return figure


def _say_networks(table, p):
    summary = _network_summary(table)
    k = p["degrees"][len(p["degrees"]) // 2]
    at = summary[summary.degree == k].set_index("family")
    text = ", ".join(
        f"{f} {at.loc[f, 'mean']:.2f} ± {at.loc[f, 'ci95']:.2f}" for f in _FAMILIES
    )
    extra = table.critical_ratio / table.even_ratio - 1
    low, high = min(p["degrees"]), max(p["degrees"])
    needed = table.groupby("degree").critical_ratio.mean()
    return [
        f"At mean degree {k}, cooperation needs a benefit-to-cost ratio of: {text}.",
        f"Going from {low} to {high} links per agent raises the needed ratio from "
        f"{needed[low]:.1f} to {needed[high]:.1f}. Spreading the same number of links "
        f"unevenly raises it by at most {extra.max():.1%} in any graph.",
        "This is weak selection with payoffs averaged over neighbours. Networks where "
        "hubs collect the sum of many games can behave differently.",
    ]


study(
    Study(
        name="networks",
        question="Which networks make cooperation cheapest to sustain?",
        method=(
            "The exact benefit-to-cost threshold of Allen et al. (2017) for the "
            "simulator's network families. Each value is exact for its graph; the "
            "intervals show how much random graphs of a family differ."
        ),
        compute=_networks,
        plot=_plot_networks,
        findings=_say_networks,
        params={"agents": 100, "degrees": [4, 6, 8, 10], "graphs": 20, "seed": 1},
        quick={"agents": 30, "degrees": [4, 6], "graphs": 4},
    )
)

# --------------------------------------------------------------------------
# group-structure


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
        int(g): _crossing(rows, "per_capita_return")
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
