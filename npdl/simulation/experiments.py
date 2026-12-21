"""Legacy batch entry point for N-person IPD simulations.

Kept so ``python main.py`` and ``from main import setup_experiment`` still work.
The implementation lives in :mod:`npdl.simulation.runner`; this module only
parses the old command line and re-exports the runner's functions. The canonical
CLI is ``python run.py simulate`` (see :mod:`npdl.cli`).
"""

import argparse
import os
import sys

from npdl.simulation.runner import (
    load_scenarios,
    print_comparative_summary,
    run_simulation,
    save_results,
    setup_experiment,
)

__all__ = [
    "load_scenarios",
    "main",
    "print_comparative_summary",
    "save_results",
    "setup_experiment",
]


def main():
    """Parse arguments and run the N-person experiments."""
    parser = argparse.ArgumentParser(description="Run N-person IPD experiments")
    parser.add_argument(
        "--enhanced",
        action="store_true",
        help="Use enhanced_scenarios.json instead of scenarios.json",
    )
    parser.add_argument(
        "--scenario_file",
        type=str,
        default="scenarios/scenarios.json",
        help="Path to the JSON file containing scenario definitions.",
    )
    parser.add_argument(
        "--num_runs",
        type=int,
        default=10,  # New argument for number of runs
        help="Number of runs (seeds) per scenario.",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="results",
        help="Directory to save experiment results.",
    )
    parser.add_argument(
        "--log_dir", type=str, default="logs", help="Directory to save log files."
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Run analysis on results after experiments complete.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run in interactive mode (play against AI agents).",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Enable verbose logging."
    )
    args = parser.parse_args()

    # Run in interactive mode if requested
    if args.interactive:
        try:
            from npdl.interactive.game import main as interactive_main

            interactive_main()
            return
        except ImportError:
            print("Error: interactive_game module not found.")
            return

    # The old CLI always read scenario files from scenarios/
    code = run_simulation(
        enhanced=args.enhanced,
        scenario_file=os.path.join("scenarios", os.path.basename(args.scenario_file)),
        results_dir=args.results_dir,
        log_dir=args.log_dir,
        analyze=args.analyze,
        verbose=args.verbose,
        num_runs=args.num_runs,
    )
    if code:
        sys.exit(code)


if __name__ == "__main__":
    main()
