# Architecture

The code has two engines, a layer of studies on top, and one way to record runs.

| Layer | Where | Role |
|---|---|---|
| Games | `npdl/social/games.py` | A dilemma is a table of payoffs. Every calculation in `npdl.social` takes one. |
| Reference engine | `npdl/core/` | One population, agent by agent, with every strategy and learner of the original project. |
| Calculations | `npdl/social/` | Exact solutions and batched simulation for one kind of question per module. |
| Scenario runs | `npdl/simulation/` | Reads scenario files, plays them, scores them and saves them. |
| Studies | `npdl/studies/` | One module per question: parameters, table, figure, findings. |
| Provenance | `npdl/experiments/` | Seeds, resolved parameters and file hashes for any run. |
| Command line | `npdl/cli.py`, `run.py` | `simulate`, `study`, `visualize`, `interactive`. |

Inside `npdl/core/`, `strategies.py` holds the fixed rules, `learners.py` the
Q-learning family, `registry.py` the list of all of them with their settings, and
`agents.py` and `environment.py` the players and the rounds, and `graphs.py` who can
meet whom.

Inside `npdl/simulation/`, `scenarios.py` turns a scenario into a game that is ready to
play, for one move per round or one per opponent. `runner.py` plays it and saves every
move. `evaluate.py` plays many scenarios, in parallel if asked, and averages what
happened: the scenario generators and the parameter sweep all go through it.

## Which engine should I use?

- **A specific line-up of agents, round by round:** `npdl.core` with a scenario
  file. It has the most strategies and saves every move.
- **What happens in the long run, or which strategy wins:** `npdl.social`. It is
  exact for memory-one strategies and proportional Tit-for-Tat.
- **Your own agent, for example a language model:** `npdl.social.policies`.

## Where new things go

| To add | Do this |
|---|---|
| A dilemma | A function that returns a `Game`, listed in `GAMES`. No engine changes. |
| A memory-one strategy | A function that returns a `MemoryOne` table. |
| A strategy with state or learning | A `Strategy` subclass and one `register_strategy(name, class, settings)` call, in `npdl/core/registry.py` or your own code. Scenario files, logs and saved results then know it. |
| A network | A function that returns a graph, listed in `NETWORKS` in `npdl/core/graphs.py`. |
| A search over scenarios | A script that builds scenarios and calls `evaluate_scenarios`. |
| An institution | A payoff function by head count, passed to `evolve_types`. |
| A study | A module in `npdl/studies/` with one `Study(...)` entry; see [studies](studies/README.md). |

## Rules that keep results trustworthy

- Every calculation is checked against a closed form, a published value or a
  second implementation. The tests name the source.
- Randomness comes from one seeded generator per call. Worker count never changes
  a result.
- `python run.py study check all` computes the published studies again and compares
  every number.
- `tests/fixtures/` pins the reference engine byte for byte, and
  `tests/test_reference_engine_equivalence.py` compares its fast path with the
  original loop.
- The paper's data and code (`paper/`, `3-Person_Tragic_vs_Reciprocity/`,
  `code_for_website/main_runs/`) do not change.
