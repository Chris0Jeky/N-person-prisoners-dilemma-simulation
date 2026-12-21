"""
Command-line interface for N-Person Prisoner's Dilemma simulation.

This module provides a command-line interface for running simulations
and launching the visualization dashboard.
"""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path


def check_dependencies(package_names):
    """Check if required dependencies are installed."""
    missing = []
    for package in package_names:
        if importlib.util.find_spec(package) is None:
            missing.append(package)
    return missing


def run_visualization():
    """Run the visualization dashboard."""
    # Check visualization dependencies
    required_packages = ["dash", "dash_bootstrap_components", "plotly", "flask"]
    missing = check_dependencies(required_packages)

    if missing:
        print(f"Missing required dependencies for visualization: {', '.join(missing)}")
        print("Please install them using: pip install " + " ".join(missing))
        return 1

    # Import the dashboard module
    try:
        from npdl.visualization.dashboard import run_dashboard

        print("Starting visualization dashboard...")
        print("Open your browser at http://127.0.0.1:8050/")
        run_dashboard(debug=True)
    except Exception as e:
        print(f"Error starting visualization dashboard: {e}")
        return 1

    return 0


def run_simulation(args):
    """Run simulation with the specified arguments."""
    try:
        from npdl.simulation import run_simulation as sim_runner

        print("Starting simulation...")
        # Convert args to parameters for the simulation runner
        sim_config = {
            "enhanced": args.enhanced,
            "scenario_file": (
                args.scenario_file
                if not args.enhanced
                else "scenarios/enhanced_scenarios.json"
            ),
            "results_dir": args.results_dir,
            "log_dir": args.log_dir,
            "analyze": args.analyze,
            "verbose": args.verbose,
            "num_runs": args.num_runs,
            "jobs": args.jobs,
        }

        # Run the simulation with the given configuration
        return sim_runner(**sim_config)
    except ImportError:
        # Fall back to main.py if the simulation module is not found
        try:
            from main import main as orig_main

            print("Using legacy simulation runner from main.py")
            # Convert args back to a format expected by the original main function
            sys.argv = ["main.py"]

            if args.enhanced:
                sys.argv.append("--enhanced")

            if args.scenario_file and not args.enhanced:
                sys.argv.extend(["--scenario_file", args.scenario_file])

            if args.results_dir:
                sys.argv.extend(["--results_dir", args.results_dir])

            if args.log_dir:
                sys.argv.extend(["--log_dir", args.log_dir])

            if args.analyze:
                sys.argv.append("--analyze")

            if args.verbose:
                sys.argv.append("--verbose")

            # Run the original main function
            orig_main()
            return 0
        except ImportError as e:
            print(f"Error: Could not import simulation module: {e}")
            print("Make sure the npdl package is properly installed.")
            return 1


def run_interactive():
    """Run the interactive gameplay mode."""
    try:
        from npdl.interactive.game import main as interactive_main

        print("Starting interactive game mode...")
        # Run the interactive game
        interactive_main()
        return 0
    except ImportError as e:
        print(f"Error: Could not import interactive game module: {e}")
        print("Make sure the npdl package is properly installed.")
        return 1


def _study_overrides(items):
    """Turn ``name=value`` strings, values in JSON, into a dictionary."""
    overrides = {}
    for item in items or []:
        key, separator, value = item.partition("=")
        if not separator:
            raise ValueError(f"--set needs name=value, got {item!r}")
        try:
            overrides[key] = json.loads(value)
        except json.JSONDecodeError:
            raise ValueError(
                f"--set {key}: {value!r} is not a number, list or quoted string"
            ) from None
    return overrides


def run_study_command(args):
    """List, run or check studies."""
    from npdl.studies import STUDIES, check_study, run_studies
    from npdl.studies.core import workers

    if args.study_command == "list":
        for name, entry in STUDIES.items():
            print(f"{name:20} {entry.question}")
        return 0

    names = list(STUDIES) if "all" in args.name else args.name
    start = time.perf_counter()

    def seconds():
        nonlocal start
        begin, start = start, time.perf_counter()
        return f"{start - begin:.0f} s"

    try:
        if args.study_command == "check":
            missing = [n for n in names if not (Path(args.saved) / n).is_dir()]
            if missing:
                raise ValueError(f"nothing saved in {args.saved} for {missing}")
            failed = False
            with workers(args.jobs) as run:
                for name in names:
                    problems = check_study(Path(args.saved) / name, run)
                    failed = failed or bool(problems)
                    print(
                        f"{name:20} {'DIFFERS' if problems else 'same'} ({seconds()})"
                    )
                    for problem in problems:
                        print(f"  {problem}")
            return 1 if failed else 0

        overrides = _study_overrides(args.set)
        if len(names) > 1 and overrides:
            raise ValueError("--set applies to one study at a time")
        for folder in run_studies(names, args.out, args.quick, args.jobs, overrides):
            summary = (folder / "summary.md").read_text(encoding="utf-8")
            print(summary.split("## Param")[0])
            print(f"Saved in {folder} ({seconds()})\n", flush=True)
    except ValueError as error:
        print(error)
        return 2
    return 0


def main():
    """Main entry point for the command-line interface."""
    parser = argparse.ArgumentParser(
        description="N-Person Prisoner's Dilemma Simulation"
    )

    # Create subparsers for different commands
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Simulation command
    sim_parser = subparsers.add_parser("simulate", help="Run a simulation")
    sim_parser.add_argument(
        "--enhanced",
        action="store_true",
        help="Use enhanced scenarios from enhanced_scenarios.json",
    )
    sim_parser.add_argument(
        "--scenario_file",
        type=str,
        default="scenarios/scenarios.json",
        help="Path to the JSON file containing scenario definitions.",
    )
    sim_parser.add_argument(
        "--num_runs",
        type=int,
        default=10,
        help="Number of runs (seeds) per scenario.",
    )
    sim_parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Worker processes. Results are identical whatever the number.",
    )
    sim_parser.add_argument(
        "--results_dir",
        type=str,
        default="results",
        help="Directory to save experiment results.",
    )
    sim_parser.add_argument(
        "--log_dir", type=str, default="logs", help="Directory to save log files."
    )
    sim_parser.add_argument(
        "--analyze",
        action="store_true",
        help="Run analysis on results after experiments complete.",
    )
    sim_parser.add_argument(
        "--verbose", action="store_true", help="Enable verbose logging."
    )

    # Study command
    study_parser = subparsers.add_parser(
        "study", help="Run a named study on npdl.social"
    )
    study_commands = study_parser.add_subparsers(dest="study_command", required=True)
    study_commands.add_parser("list", help="List the studies and their questions")
    study_run = study_commands.add_parser("run", help="Run studies")
    study_run.add_argument("name", nargs="+", help="Study names, or 'all'")
    study_run.add_argument(
        "--quick", action="store_true", help="Small version that finishes in seconds"
    )
    study_run.add_argument("--jobs", type=int, default=1, help="Worker processes")
    study_run.add_argument("--out", default="results/studies", help="Output directory")
    study_run.add_argument(
        "--set",
        action="append",
        metavar="NAME=VALUE",
        help="Override a parameter; VALUE is JSON, e.g. --set agents=25",
    )

    study_check = study_commands.add_parser(
        "check", help="Compute saved studies again and compare the numbers"
    )
    study_check.add_argument("name", nargs="+", help="Study names, or 'all'")
    study_check.add_argument("--jobs", type=int, default=1, help="Worker processes")
    study_check.add_argument(
        "--saved", default="docs/studies", help="Directory with one folder per study"
    )

    # Visualization command
    vis_parser = subparsers.add_parser("visualize", help="Run visualization dashboard")

    # Interactive command
    int_parser = subparsers.add_parser("interactive", help="Run interactive game")

    # Parse arguments
    args = parser.parse_args()

    # If no command is specified, print help and exit
    if args.command is None:
        parser.print_help()
        return 0

    # Run the specified command
    if args.command == "simulate":
        return run_simulation(args)
    elif args.command == "study":
        return run_study_command(args)
    elif args.command == "visualize":
        return run_visualization()
    elif args.command == "interactive":
        return run_interactive()
    else:
        parser.print_help()
        return 0


if __name__ == "__main__":
    sys.exit(main())
