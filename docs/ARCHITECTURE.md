# Architecture

The code has two engines, a layer of studies on top, and one way to record runs.

| Layer | Where | Role |
|---|---|---|
| Games | `npdl/social/games.py` | A dilemma is a table of payoffs. Every calculation in `npdl.social` takes one. |
| Reference engine | `npdl/core/` | One population, agent by agent, with every strategy and learner of the original project. |
| Calculations | `npdl/social/` | Exact solutions and batched simulation for one kind of question per module. |
| Studies | `npdl/studies/` | One module per question: parameters, table, figure, findings. |
| Provenance | `npdl/experiments/` | Seeds, resolved parameters and file hashes for any run. |
| Command line | `npdl/cli.py`, `run.py` | `simulate`, `study`, `visualize`, `interactive`. |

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
| A strategy with state or learning | A `Strategy` subclass in `npdl/core/agents.py`, listed in `create_strategy`. |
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
