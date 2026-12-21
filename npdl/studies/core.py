"""What a study is, and how one is run."""

import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Union,
)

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


def _serial_map(function, argument_tuples):
    return [function(*args) for args in argument_tuples]


def _call(job):
    function, args = job
    return function(*args)


@contextmanager
def workers(jobs: int) -> Iterator[Mapper]:
    """Provide a map over ``jobs`` processes, or over this one if ``jobs`` is 1.

    Starting a process costs seconds of imports and compiled code, so several
    studies should share one map.
    """
    if jobs < 1:
        raise ValueError(f"jobs must be at least 1, got {jobs}")
    if jobs == 1:
        yield _serial_map
        return
    # One numerical thread per worker: the workers already use every core
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=jobs, mp_context=spawn) as pool:

        def parallel_map(function, argument_tuples):
            work = [(function, tuple(args)) for args in argument_tuples]
            return list(pool.map(_call, work))

        yield parallel_map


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


def _find(name: str) -> Study:
    if name not in STUDIES:
        raise ValueError(f"unknown study {name!r}; choose from {sorted(STUDIES)}")
    return STUDIES[name]


def run_studies(
    names: Sequence[str],
    out: str = "results/studies",
    quick: bool = False,
    jobs: int = 1,
    overrides: Optional[Dict[str, Any]] = None,
) -> Iterator[Path]:
    """Run studies one after the other on the same workers.

    Results depend on the parameters only, never on ``jobs``. Each study gets a
    directory with ``results.csv``, ``figure.png`` and ``summary.md``, the resolved
    parameters and a manifest of file hashes from :mod:`npdl.experiments`.

    Yields:
        The directory of each study as soon as it is finished.
    """
    # Check everything first: a typo should not surface an hour into a run
    chosen = [_find(name) for name in names]
    settings = [resolve_params(one, quick, overrides) for one in chosen]
    with workers(jobs) as run:
        for one, params in zip(chosen, settings):
            yield _run(one, params, out, run)


def run_study(
    name: str,
    out: str = "results/studies",
    quick: bool = False,
    jobs: int = 1,
    overrides: Optional[Dict[str, Any]] = None,
    run_name: Optional[str] = None,
) -> Path:
    """Run one study, in a directory called ``run_name`` if that is given."""
    params = resolve_params(_find(name), quick, overrides)
    with workers(jobs) as run:
        return _run(STUDIES[name], params, out, run, run_name)


def _run(chosen, params, out, run, run_name=None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seed = int(params.get("seed", 0))
    command = ["run.py", "study", "run", chosen.name]
    record = create_run(out, chosen.name, params, seed, argv=command, run_name=run_name)
    table = chosen.compute(params, run)

    folder = Path(record.run_dir)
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
    record.finalize()
    return folder


def check_study(
    folder: Union[str, Path], run: Mapper = _serial_map, tolerance: float = 1e-6
) -> List[str]:
    """Compute a finished study again and compare its table with the saved one.

    Args:
        folder: Directory written by :func:`run_study`, for example one in
            ``docs/studies``. Its own parameters are used.
        run: Where to compute; see :func:`workers`.
        tolerance: Largest accepted relative or absolute difference of a number.

    Returns:
        One line per column that differs. An empty list means it reproduces.
    """
    folder = Path(folder)
    info = json.loads((folder / "run_info.json").read_text(encoding="utf-8"))
    config = json.loads((folder / info["config_file"]).read_text(encoding="utf-8"))
    chosen = _find(info["experiment"])
    params = resolve_params(chosen, overrides=config)
    saved = pd.read_csv(folder / "results.csv")
    buffer = StringIO()
    chosen.compute(params, run).to_csv(buffer, index=False, float_format="%.8g")
    buffer.seek(0)
    now = pd.read_csv(buffer)
    if list(saved) != list(now) or len(saved) != len(now):
        return [f"the table has another shape: {saved.shape} saved, {now.shape} now"]
    problems = []
    for column in saved:
        old, new = saved[column], now[column]
        if old.dtype.kind in "if" and new.dtype.kind in "if":
            same = np.isclose(old, new, tolerance, tolerance, equal_nan=True)
            size = f", by up to {(old - new).abs().max():.3g}"
        else:
            same, size = (old == new) | (old.isna() & new.isna()), ""
        if not same.all():
            problems.append(f"{column}: {(~same).sum()} of {len(same)} differ{size}")
    return problems


def mean_and_error(values: Sequence[float]) -> Dict[str, float]:
    """Mean of independent runs with the half-width of its 95% t interval."""
    from scipy import stats

    data = np.asarray(values, dtype=float)
    if len(data) < 2:
        return {"mean": float(data.mean()), "ci95": float("nan"), "runs": len(data)}
    half = stats.t.ppf(0.975, len(data) - 1) * data.std(ddof=1) / np.sqrt(len(data))
    return {"mean": float(data.mean()), "ci95": float(half), "runs": len(data)}


def crossing(rows, x, level=0.5):
    """First x at which cooperation passes ``level``, interpolated."""
    xs, ys = rows[x].to_numpy(), rows.cooperation.to_numpy()
    above = np.flatnonzero(ys >= level)
    if not len(above):
        return float("nan")
    i = above[0]
    if i == 0:
        return float(xs[0])
    return float(np.interp(level, [ys[i - 1], ys[i]], [xs[i - 1], xs[i]]))
