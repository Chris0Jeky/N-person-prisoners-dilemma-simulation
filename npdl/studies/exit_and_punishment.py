"""Study: does the right to leave help costly punishment take hold?"""

import pandas as pd

from npdl.social.institutions import BEHAVIOURS, PunishmentGame, evolve_institutions
from npdl.studies import style
from npdl.studies.core import Study, study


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
