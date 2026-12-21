"""Play a scenario many times and reduce the runs to numbers.

The scenario generators and the parameter sweep all do this. They differ in what they
measure, so they pass a function ``measure(environment, rounds)`` that returns a
dictionary of numbers.
"""

import logging
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Callable, Dict, Iterable, List, NamedTuple, Sequence, Tuple

import numpy as np

from npdl.simulation.runner import save_results
from npdl.simulation.scenarios import play_scenario

Metrics = Dict[str, float]
Measure = Callable[[Any, List[Dict[str, Any]]], Metrics]

_SILENT = logging.getLogger("npdl.simulation.silent")
_SILENT.setLevel(logging.ERROR)


class Evaluation(NamedTuple):
    """Metrics of every run that worked, and what went wrong in the others."""

    runs: List[Metrics]
    errors: List[str]

    def averages(self, spread: bool = False) -> Metrics:
        """Mean of each metric over the runs, leaving out missing values.

        With ``spread`` each ``avg_`` value is followed by the standard deviation as
        ``std_``.
        """
        out: Metrics = {}
        for name in sorted({name for run in self.runs for name in run}):
            values = [run[name] for run in self.runs if name in run]
            values = [value for value in values if not np.isnan(value)]
            out[f"avg_{name}"] = float(np.mean(values)) if values else np.nan
            if spread:
                out[f"std_{name}"] = float(np.std(values)) if values else np.nan
        return out


def evaluate_scenario(
    scenario: Dict[str, Any], seeds: Iterable[int], measure: Measure
) -> Evaluation:
    """Play a scenario once per seed. A run that fails does not stop the others."""
    runs, errors = [], []
    quiet = {**scenario, "logging_interval": scenario["num_rounds"] + 1}
    for seed in seeds:
        try:
            world, rounds, _ = play_scenario(quiet, seed, _SILENT)
            runs.append(measure(world, rounds))
        except Exception as error:  # reported by the caller, with the scenario's name
            errors.append(f"seed {seed}: {error}")
    return Evaluation(runs, errors)


def evaluate_scenarios(
    work: Sequence[Tuple[Dict[str, Any], Sequence[int], Measure]], jobs: int = 1
) -> List[Evaluation]:
    """Evaluate many scenarios, on ``jobs`` processes. The results do not depend on it."""
    if jobs < 1:
        raise ValueError(f"jobs must be at least 1, got {jobs}")
    if jobs == 1 or len(work) < 2:
        return [evaluate_scenario(*one) for one in work]
    with ProcessPoolExecutor(max_workers=min(jobs, len(work))) as pool:
        return list(pool.map(evaluate_scenario, *zip(*work)))


def play_and_save(
    scenario: Dict[str, Any], seeds: Iterable[int], results_dir: str
) -> List[str]:
    """Play a scenario once per seed and save each run. Returns what went wrong."""
    errors = []
    for number, seed in enumerate(seeds):
        try:
            world, rounds, _ = play_scenario(scenario, seed, _SILENT)
            save_results(
                scenario["scenario_name"],
                number,
                world.agents,
                rounds,
                results_dir=results_dir,
                logger=_SILENT,
                env=world,
            )
        except Exception as error:
            errors.append(f"run {number}: {error}")
    return errors
