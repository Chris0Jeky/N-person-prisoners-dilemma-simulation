# N-Person Prisoner's Dilemma Learning (NPDL)

What makes a group cooperate? This simulator studies the N-person iterated
Prisoner's Dilemma and related social dilemmas with classic strategies, learning
agents, evolving populations and networks.

It began with one finding. When agents can treat every other agent separately,
cooperation holds (the *Collaborative Hill*). When each agent has a single vote
per round, it collapses (the *Tragic Valley*).

![Cooperation as votes are shared](docs/studies/vote-dial/figure.png)

> Chris Tcaci and Chris Huyck. *Navigating the N-Person Prisoners' Dilemma: From
> the Tragic Valley to the Collaborative Hill.* In: Artificial Intelligence XLII
> (SGAI-AI 2025), LNCS 16301, pp. 259–269. Springer.
> [doi:10.1007/978-3-032-11402-0_19](https://link.springer.com/chapter/10.1007/978-3-032-11402-0_19)

The figure continues that work: it lets 1, 2, 3 or more co-players share a vote
and shows how fast the Hill is lost. [docs/studies](docs/studies/README.md) has
this and more studies with their data.

## Quick start

```bash
python -m pip install .            # add ".[fast]" to compile the simulations

python run.py study list                      # the questions you can ask
python run.py study run vote-dial --quick     # an answer in seconds
python run.py study run all --jobs 4          # all of them, under half an hour

python run.py simulate --num_runs 5 --jobs 4  # agent-by-agent scenarios
python run.py visualize                       # dashboard at http://127.0.0.1:8050/
python run.py interactive                     # play against the agents
```

From Python:

```python
from npdl.social.votes import Voter, expected_cooperation

group = [Voter("tft", explore=0.1)] * 12 + [Voter("defect")]
expected_cooperation(group, vote_size=1)[0]   # 0.46: one vote per co-player
expected_cooperation(group, vote_size=2)[0]   # 0.37: two share a vote
expected_cooperation(group, vote_size=12)[0]  # 0.29: one vote for everyone
```

## What you can ask

| Question | Use |
|---|---|
| How do these particular agents play, round by round? | `run.py simulate` and [scenarios/](scenarios/) |
| What kind of dilemma is this, and where does it settle? | `npdl.social.games` |
| Which strategies survive when groups play repeatedly? | `npdl.social.evolution`, `npdl.social.repeated` |
| What if several co-players share a vote? | `npdl.social.votes` |
| What evolves in a large, varied population? | `npdl.social.populations` |
| When do learners settle on cooperation by themselves? | `npdl.social.learning` |
| Can reputation keep a group cooperating? | `npdl.social.reputation` |
| Can private favours hold up a group vote? | `npdl.social.linked` |
| Do punishment and the right to leave help? | `npdl.social.institutions` |
| Does this network favour cooperation? | `npdl.social.networks` |
| How does my own agent, or a language model, play? | `npdl.social.policies` |

[docs/SOCIAL_DILEMMAS.md](docs/SOCIAL_DILEMMAS.md) introduces the methods and the
published results they are checked against. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
explains how the parts fit and where to add your own.

## Project layout

```
run.py                  # command line: simulate, study, visualize, interactive
npdl/
├── core/               # reference engine: agents, environment, payoffs
├── social/             # games, exact repeated play, evolution, votes, networks
├── studies/            # named studies: parameters, table, figure, findings
├── simulation/         # scenario runner (set up, run, save)
├── experiments/        # seeds, config hashes, manifests, schema checks
├── analysis/           # sweep and cooperation-pattern analysis
├── visualization/      # dashboard and plots
└── interactive/        # playable game
scenarios/              # scenario files + schema
configs/                # sweep configs + schema
scripts/                # scenario generation, demos, analysis, benchmarks
tests/                  # test suite + golden fixtures
docs/                   # guides, architecture, study results
paper/                  # paper sources and data
3-Person_Tragic_vs_Reciprocity/, code_for_website/   # code behind the paper
archive/                # superseded code, read-only (see MANIFEST.md)
```

## Running simulations

`python run.py simulate` reads a scenario file (default
`scenarios/scenarios.json`) and writes per-run results plus logs. Scenario
files are validated against [scenarios/schema.json](scenarios/schema.json)
before anything runs, so bad parameters fail fast. Useful options are
`--scenario_file`, `--enhanced`, `--num_runs`, `--jobs`, `--results_dir`,
`--log_dir`, `--analyze` and `--verbose`. `main.py` is a deprecated shim.

```bash
python -c "from npdl.experiments import validate_scenario_file; validate_scenario_file('scenarios/scenarios.json'); print('valid')"
```

If a scenario or run fails during setup or simulation, the CLI logs the error
and continues with the remaining scenarios/runs. It exits nonzero if any failed,
even when other runs successfully saved results.

Minimal scenario (neighborhood mode):

```json
{
  "scenario_name": "Example_Neighborhood",
  "interaction_mode": "neighborhood",
  "num_agents": 30,
  "num_rounds": 500,
  "network_type": "small_world",
  "network_params": {"k": 4, "beta": 0.3},
  "agent_strategies": { "q_learning": 15, "tit_for_tat": 15 },
  "payoff_type": "linear",
  "payoff_params": {"R": 3, "S": 0, "T": 5, "P": 1},
  "state_type": "proportion_discretized"
}
```

For pairwise play set `"interaction_mode": "pairwise"` (see
[scenarios/pairwise_scenarios.json](scenarios/pairwise_scenarios.json)). Agents
then make one move against everyone. Add `"pairwise_mode": "individual"` for a
separate move per opponent, the pairwise voting of the paper. Every strategy can play
it, and learners then learn about each opponent apart.
`scenarios/true_pairwise_scenarios.json` compares the two: the same mix of
Tit-for-Tat, cooperators and defectors ends at 25% cooperation with one move for all
and 62% with a move for each (see
[docs/implementation/PAIRWISE_MODE.md](docs/implementation/PAIRWISE_MODE.md)).

On sparse networks payoffs scale with the number of neighbours by default. Set
`"payoff_normalization": "neighborhood"` to compare networks of different density,
and `"keep_connected": true` to stop rewiring from splitting one.

Learning agents need time. In our four-player checks with default settings, a
Q-learner that ends at 5% cooperation after 3,000 rounds still cooperates 95% of
the time at round 300. Short scenarios show learning in progress.

## Experiment registry

Every registry-backed run records its seed, config hash (sha256 of the
resolved config), command line, and a `manifest.json` of artifact hashes,
so a re-run with the same seed reproduces the manifest:

```python
from npdl.experiments import create_run, verify_manifest

run = create_run("results", "my_experiment", config, seed=7)
...  # write artifacts under run.run_dir
run.finalize()
assert verify_manifest(run.run_dir) == []
```

`npdl.experiments.validate` (`validate_scenario_file`,
`validate_config_file`) checks scenario/config files against the
checked-in schemas. Sweep configs live in [configs/](configs/) and are
consumed by `scripts/runners/run_parameter_sweep.py --config <file>
--seed <n>` (run with `PYTHONPATH=.` from the repo root).

## Scenario generation and sweeps

```bash
PYTHONPATH=. python scripts/runners/run_scenario_generator.py --num_generate 50 --eval_runs 3 --save_runs 10 --top_n 5
PYTHONPATH=. python scripts/runners/run_sweep_analysis.py --num_generate 30 --top_n 5
PYTHONPATH=. python scripts/runners/run_evolutionary_generator.py --pop_size 20 --generations 5 --eval_runs 3
PYTHONPATH=. python scripts/runners/run_parameter_sweep.py --config configs/multi_sweep_config.json --seed 7
```

The generator samples random scenarios, scores them by "interestingness"
(cooperation dynamics, cross-strategy variance, volatility), and runs full
simulations of the winners; the evolutionary variant improves a population
of scenarios over generations. See
[docs/SCENARIO_GENERATION.md](docs/SCENARIO_GENERATION.md) for the full
guide, including the parameter pools and scoring weights.

## Visualization and interactive play

```bash
python run.py visualize      # Dash dashboard at http://127.0.0.1:8050/
python run.py interactive    # play against AI strategies yourself
```

The dashboard shows cooperation rates over time, strategy comparisons,
network structure, and payoffs. See [docs/DASHBOARD.md](docs/DASHBOARD.md)
for launch instructions, data layout, and tests.

## Demos

```bash
PYTHONPATH=. python scripts/demos/demonstrate_tft_ecosystem.py
PYTHONPATH=. python scripts/demos/demonstrate_true_pairwise.py
PYTHONPATH=. python scripts/demos/compare_rl_strategies.py
```

The TFT demo shows the ecosystem-aware Tit-for-Tat: instead of copying one
opponent's last move, TFT cooperates when the cooperation proportion among
its connected neighbors meets a configurable threshold (default 0.5), with
a probabilistic `ProportionalTitForTat` variant.

## Agent strategies

Classical (`npdl/core/agents.py`): Always Cooperate, Always Defect,
Tit for Tat (ecosystem-aware), Proportional Tit for Tat, Generous TFT,
Suspicious TFT, Tit for Two Tats, Pavlov, Random. Learning:
Q-Learning, Adaptive Q-Learning, LRA-Q, Hysteretic Q, Wolf-PHC, UCB1.
Tournament variants live in `npdl/core/tournament_agents.py` with modular
pieces in `npdl/core/modular_strategies.py` /
`npdl/core/modular_agents.py`.

Networks: fully connected, small world (Watts-Strogatz), scale-free
(Barabasi-Albert), random (Erdos-Renyi), regular. Interaction modes:
`neighborhood` (play neighbors only, default) and `pairwise` (one move vs
everyone).

## Tests

Use a fresh virtual environment (Python 3.13 matches CI). From the project root:

```bash
python3.13 -m venv .venv  # Linux/macOS; Windows commands are linked below
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest tests/ -q
```

The `dev` extra includes pytest 8.4/9.x, coverage tooling, and all runtime
dependencies, including the visualization stack, so visualization tests run too.
See [CONTRIBUTING.md](CONTRIBUTING.md) for the dependency strategy and Windows commands.

To check the published golden fixtures without updating them:

```bash
python tests/fixtures/w0_golden/generate.py --check
# payoff_matrices.json: IDENTICAL
# strategy_moves.json: IDENTICAL
# e2e_small_run.json: IDENTICAL
```

The golden fixtures pin payoff matrices, scripted strategy moves, and one
small end-to-end run; `--check` regenerates and byte-compares. Test notes
live in [tests/README.md](tests/README.md) and
[tests/TEST_PLAN.md](tests/TEST_PLAN.md). Docs links are checked by
`scripts/analysis/check_doc_links.py` (run with `PYTHONPATH=.`).

## Documentation

Start at [docs/README.md](docs/README.md):

- [docs/SCENARIO_GENERATION.md](docs/SCENARIO_GENERATION.md) — scenario
  generation and sweep analysis
- [docs/implementation/PAIRWISE_MODE.md](docs/implementation/PAIRWISE_MODE.md)
  — pairwise / true-pairwise interaction modes
- [docs/N_PERSON_RL_ANALYSIS.md](docs/N_PERSON_RL_ANALYSIS.md),
  [docs/N_PERSON_RL_COMPARISON_PLAN.md](docs/N_PERSON_RL_COMPARISON_PLAN.md),
  [docs/N_PERSON_RL_IMPLEMENTATION_SUMMARY.md](docs/N_PERSON_RL_IMPLEMENTATION_SUMMARY.md)
  — N-person RL analysis track
- [docs/studies/README.md](docs/studies/README.md) — study results and limits
- [docs/SOCIAL_DILEMMAS.md](docs/SOCIAL_DILEMMAS.md) — games, repeated play,
  evolution, votes, institutions and networks in `npdl.social`
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — how the parts fit together
- [docs/DASHBOARD.md](docs/DASHBOARD.md) — canonical Dash dashboard
  (launch, data layout, tests)
- [archive/MANIFEST.md](archive/MANIFEST.md) — what was archived, what
  superseded it, how to run the archived copies
- [CHANGELOG.md](CHANGELOG.md) — release history (1.0.0 covers the W0–W10
  overhaul, PRs #43–#53)
- [docs/MIGRATION.md](docs/MIGRATION.md) — old → new mapping for every
  moved entry point and path

## License

This project is available under the MIT License.
