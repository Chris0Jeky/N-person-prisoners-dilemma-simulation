"""What a study is, and how one is run."""

import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from npdl.experiments import create_run

#: Runs a function over argument tuples, in order, possibly in parallel.
Mapper = Callable[[Callable[..., Any], Iterable[Sequence[Any]]], List[Any]]


@dataclass(frozen=True)
class Study:
    """One question with everything needed to answer it.

    Args:
        name: Command-line name.
        question: The question, in one sentence.
        method: How it is answered and what is exact or sampled.
        compute: ``compute(params, map)`` returns the tidy result table. Send
            independent pieces of work through ``map`` so they can run in
            parallel.
        plot: ``plot(table, params)`` returns a Matplotlib figure.
        findings: ``findings(table, params)`` returns sentences whose numbers
            come from the table.
        params: Parameters of the full study.
        quick: Overrides for a fast version used in tests and for a first look.
    """

    name: str
    question: str
    method: str
    compute: Callable[[Dict[str, Any], Mapper], pd.DataFrame]
    plot: Callable[[pd.DataFrame, Dict[str, Any]], Any]
    findings: Callable[[pd.DataFrame, Dict[str, Any]], List[str]]
    params: Dict[str, Any] = field(default_factory=dict)
    quick: Dict[str, Any] = field(default_factory=dict)


STUDIES: Dict[str, Study] = {}


def study(new: Study) -> Study:
    """Register a study so the command line can find it."""
    if new.name in STUDIES:
        raise ValueError(f"study {new.name!r} is already registered")
    unknown = set(new.quick) - set(new.params)
    if unknown:
        raise ValueError(f"quick overrides unknown parameters {sorted(unknown)}")
    STUDIES[new.name] = new
    return new


def _call(job):
    function, args = job
    return function(*args)


def _serial_map(function, argument_tuples):
    return [function(*args) for args in argument_tuples]


def resolve_params(
    chosen: Study, quick: bool = False, overrides: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Merge defaults, quick settings and overrides, refusing unknown names."""
    params = {**chosen.params, **(chosen.quick if quick else {})}
    unknown = set(overrides or {}) - set(params)
    if unknown:
        raise ValueError(
            f"{chosen.name} has no parameter {sorted(unknown)}; it has {sorted(params)}"
        )
    params.update(overrides or {})
    return params


def run_study(
    name: str,
    out: str = "results/studies",
    quick: bool = False,
    jobs: int = 1,
    overrides: Optional[Dict[str, Any]] = None,
    run_name: Optional[str] = None,
) -> Path:
    """Run a study and write its table, figure and summary.

    Results depend on the parameters only, never on ``jobs``. The directory also
    gets the resolved parameters and a manifest of file hashes from
    :mod:`npdl.experiments`.

    Returns:
        The directory with ``results.csv``, ``figure.png`` and ``summary.md``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if name not in STUDIES:
        raise ValueError(f"unknown study {name!r}; choose from {sorted(STUDIES)}")
    if jobs < 1:
        raise ValueError(f"jobs must be at least 1, got {jobs}")
    chosen = STUDIES[name]
    params = resolve_params(chosen, quick, overrides)
    seed = int(params.get("seed", 0))
    command = ["run.py", "study", "run", name]
    run = create_run(out, name, params, seed, argv=command, run_name=run_name)

    if jobs == 1:
        table = chosen.compute(params, _serial_map)
    else:
        # One numerical thread per worker: the workers already use every core
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        spawn = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=jobs, mp_context=spawn) as pool:

            def parallel_map(function, argument_tuples):
                work = [(function, tuple(args)) for args in argument_tuples]
                return list(pool.map(_call, work))

            table = chosen.compute(params, parallel_map)

    folder = Path(run.run_dir)
    table.to_csv(folder / "results.csv", index=False, float_format="%.8g")
    figure = chosen.plot(table, params)
    figure.savefig(folder / "figure.png", dpi=160)
    plt.close(figure)
    lines = [f"# {chosen.question}", "", chosen.method, "", "![Figure](figure.png)", ""]
    lines += ["## What the runs show", ""]
    lines += [f"- {finding}" for finding in chosen.findings(table, params)]
    lines += ["", "## Parameters", "", "```json"]
    lines += [json.dumps(params, indent=2), "```", ""]
    (folder / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    run.finalize()
    return folder


def mean_and_error(values: Sequence[float]) -> Dict[str, float]:
    """Mean of independent runs with the half-width of its 95% t interval."""
    from scipy import stats

    data = np.asarray(values, dtype=float)
    if len(data) < 2:
        return {"mean": float(data.mean()), "ci95": float("nan"), "runs": len(data)}
    half = stats.t.ppf(0.975, len(data) - 1) * data.std(ddof=1) / np.sqrt(len(data))
    return {"mean": float(data.mean()), "ci95": float(half), "runs": len(data)}
