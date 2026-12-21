"""Study: which networks make cooperation cheapest to sustain?"""

import networkx as nx
import numpy as np
import pandas as pd

from npdl.social.networks import critical_ratio
from npdl.studies import style
from npdl.studies.core import Study, mean_and_error, study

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
