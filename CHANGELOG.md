# Changelog

## Unreleased

## [2.0.0] - 2026-12-27

Some runs give different numbers than 1.0.0 did with the same scenario file and
seed, which is why the major number changed. The `v1.0.0` tag keeps the old
behaviour, and no published result file is changed. Check these first if you
compare with older output:

- Learners in `neighborhood` mode: 16 of the 53 shipped scenarios with learners
  end clearly elsewhere; two of them fall from 93% to 55% and from 89% to 52%
  cooperation.
- Learners in `pairwise` mode, which were taught from another agent's action and
  reward.
- `n_person_*` learners, which did not learn at all before.
- Your own scenario files that set a learner setting under `agent_params` as well
  as for the whole scenario (the per-strategy value now wins), or that set
  `max_possible_payoff` (now read). No shipped scenario changes.
- Pairwise scenarios with their own `payoff_params`, which used to be dropped. Of
  the shipped ones this changes `Pairwise_Altered_Payoffs`.
- The scenario generators, which pick and rank other scenarios for the same seed.
- `Legacy3RoundQLearner` with a history longer than 3.

Individual pairwise games crashed from a scenario file in 1.0.0; they run now and
play the scenario's `num_rounds`. A misspelt strategy setting is now an error
(except for the `true_pairwise_*` strategies), so a scenario file that ran before
can be refused. The entries below say what changed and how to get the old numbers
where a setting for that exists.

- **Results change for `Legacy3RoundQLearner` with `history_length` above 3.** It
  built its state from the oldest three remembered rounds instead of the latest
  three. The default of 3 is unaffected, no shipped scenario uses this learner,
  and the reference code beside the paper is left as it was.
- **Results change for learning agents in `pairwise` mode.** Every pairwise
  learner was taught from the last agent's action and reward instead of its own,
  because the update loop reused `agent_id` from the loop before it. Learners now
  use their own. In a four-player game against two unconditional cooperators the
  old rule stays at 95% cooperation after 20,000 rounds; the corrected one finds
  the dominant action and falls to its exploration floor of 5%, but needs more
  than 300 rounds to do so. Set `"pairwise_credit": "last_agent"` in a scenario to
  reproduce older output. Neighbourhood mode, `true_pairwise`, the tournament
  agents and the code behind the paper's figures never used this loop.
- **Results change for `n_person_*` agents.** The three group learners never learned:
  the engine only trained strategies on a list that left them out, so their moves came
  from their starting values. They now learn in both modes. No shipped scenario uses
  them.
- **Results change for learning agents in `neighborhood` mode (#73).** They judged the
  next situation from the round before last, so they never learned how a move changes
  what follows. 16 of 53 shipped scenarios with learners end clearly elsewhere; one of
  the two largest drops is a tuned LRA-Q learner beside Tit-for-Tat, from 89% to
  52% cooperation. `"neighborhood_update": "before_memory"` reproduces older output. See
  `docs/MIGRATION.md` for the list. The paper's own code never had this problem.
- Also from #73, with no effect on shipped scenarios: generous Tit-for-Tat uses its
  own generosity in individual pairwise games instead of a fixed 10%; a group
  learner updated before its first move keeps its learning rate; and a small-world
  network joins two agents, and refuses `k` below 2 for more, instead of leaving
  everyone alone.
- Studies run several times faster with the same published tables. Evolution in a
  large population remembers the outcome of groups it has already solved, since copying
  makes most groups repeats (`dial-evolution`: about 40 minutes before, 4 now, on four
  cores). `simulate_votes` runs compiled when Numba is installed and falls back to the
  array version, which the tests compare with it.
- `python run.py study check NAME...` computes published studies again and compares
  every number with the saved table. `study run` accepts several names and starts its
  worker processes only once.
- Every study has its own module; `npdl.studies.catalogue` is gone.
- All strategies of the reference engine and their settings are listed once, in
  `npdl/core/registry.py`; `register_strategy` adds your own to scenario files.
  `npdl/core/agents.py` is split into rules, learners and the agent, and every name can
  still be imported from it. This split changes no move, payoff or Q-value of
  the 66 shipped scenarios.
- **Settings now reach the strategies they were written for.** A learner setting under
  `agent_params` wins over the one for the whole scenario instead of being ignored. The
  `n_person_*` learners read `learning_rate`, `epsilon` and the like from the scenario,
  and their Q-values are saved. `max_possible_payoff` is read. A misspelt setting is an
  error, except for the `true_pairwise_*` strategies. No shipped scenario changes.
- **`"pairwise_mode": "individual"` works in scenario files.** It crashed for every
  scenario, and `scenarios/true_pairwise_scenarios.json` was refused. Each agent now
  makes a separate move towards every opponent, with any registered strategy, and
  the scenario's rounds and payoffs are used. Before, learners in this mode never
  learned, and strategies it did not know always cooperated.
- `npdl/simulation/scenarios.py` reads scenarios and sets them up; the runner only runs
  and saves them.
- `npdl/core/graphs.py` builds the networks, one function per type listed in `NETWORKS`.
  The same seed gives the same network as before.
- The scenario generators and the parameter sweep share one way to play and measure a
  scenario, `npdl/simulation/evaluate.py`, and take `--jobs`. They no longer import the
  deprecated `main.py`.
- **The scenario generators rank scenarios differently.** Network clustering counts for
  5% of the score but was always 0, because of a missing import behind a bare
  `except`. A seed can therefore select other scenarios than before. The evolutionary
  generator also no longer saves one scenario twice when it won several generations.
- New package `npdl.social`: a catalogue of multiplayer dilemmas with their
  equilibria, exact solutions of repeated n-player games between memory-one
  strategies (stochastic games included), evolution in finite populations, and
  exit and punishment institutions. The tests reproduce published results of
  Hauert et al. 2007, Santos & Pacheco 2011, Pinheiro et al. 2014, Hilbe et al.
  2015 and Hilbe et al. 2018. See `docs/SOCIAL_DILEMMAS.md`.
- `npdl.social.votes` turns the paper's pairwise / neighbourhood contrast into a
  dial: how many co-players share one vote. Exact for proportional Tit-for-Tat,
  simulated for Q-learners. `npdl.social.networks` adds exact cooperation
  thresholds for any network and fast group games on networks and hypergraphs.
  `npdl.social.policies` lets any external agent play.
- Fixed in `npdl.social`, before its first release: agents limited to a few rounds of
  memory saw too little history in the first rounds; games that play can never reach
  or can never leave again gave wrong long-run averages; rest points next to 0 or 1
  were missed; `random_groups` failed for some seeds; and `vote-dial` could not draw
  more than six vote sizes. No published study result was affected.
- New scenario options, off by default. `"payoff_normalization": "neighborhood"`
  pays by the cooperating share of an agent's own neighbours, so networks of
  different density can be compared (#68). `"keep_connected": true` stops rewiring
  from splitting the network (#67).
- Fixed: the scenario generator draws all candidates before evaluating them and
  records the seed it was given (#66). For the same seed, every candidate after
  the first differs from 1.0.0.
- `npdl.social.learning` predicts and simulates when independent Q-learners in a group
  settle on cooperation, extending a two-player analysis to any group size. The
  `learning-groups` study uses it.
- `npdl.social.reputation` finds every norm that keeps a group cooperating when people
  act on each other's standing. It reproduces the published counts for groups of three
  and extends the search to seven. The `group-reputation` study uses it.
- `npdl.social.linked` puts private favours beside a group vote, with a dial for how much
  of the stakes can be aimed at one person. The `aimed-help` study uses it.
- `npdl.social.populations` evolves memory-one strategies in large populations with
  standing variety, for groups of any size, and `votes.make_mutual_layout` builds closed
  voting circles. The `dial-evolution` study uses both.
- `run.py study list` and `run.py study run NAME` run named studies built on
  `npdl.social`. Their tables, figures and findings are in `docs/studies/`.
- The README leads with the research question, cites the published paper and no
  longer claims that `simulate` runs `true_pairwise_scenarios.json`.
- The second framework (`npd_simulator/`), `simple_models/`, `utilities/` and stray
  root files moved to `archive/`. The live tree is `npdl/`, `scripts/`, `tests/`,
  the paper and its two reference code folders. See `archive/MANIFEST.md`.
- The reference engine is faster with byte-identical results: a pairwise round
  counts cooperators instead of visiting every pair of agents, and saving looks
  strategies up once. `scripts/benchmarks/reference_engine.py` measures it.
- `run.py simulate` gained `--num_runs` and `--jobs`. Runs are seeded one by one,
  so output files are the same for any number of worker processes.
- `npdl.simulation.experiments` no longer carries a second copy of the runner; it
  re-exports `npdl.simulation.runner`.
- Fixed: pairwise scenarios now use their own `payoff_params`. The runner used to
  drop them and play R, S, T, P = 3, 0, 5, 1. Of the shipped scenarios this only
  changes `Pairwise_Altered_Payoffs`.
- Validation schemas now ship inside the wheel as package data (`npdl/experiments/schemas/`) (#57).

## [1.0.0] - 2026-09-27

First stable release: the repository is now one canonical package (`npdl/`),
one CLI (`run.py`), one experiment system with seeded runs and artifact
manifests, consolidated docs, a green test suite with automated gates, and
legacy variants archived with provenance. Every change below was reviewed by
an independent QA agent before merge (verdicts in
`.agents/ORCHESTRATION_LOG.md`). For old → new paths see
[docs/MIGRATION.md](docs/MIGRATION.md); for archived code see
[archive/MANIFEST.md](archive/MANIFEST.md). The pre-overhaul state is tagged
`pre-overhaul-baseline` (at `21c3174`).

Commit references: `main` was later replaced by a linear replay of the
per-unit commits (W12), so the PR merge commits are not ancestors of `main`.
Each SHA cited below is the commit on `main` whose tree is identical to that
PR's merge result. The original merge commits are preserved on the
`backup/pre-w12-main` branch.

### W0 — Baseline and safety (PR #43, `242db0d6`)

- Tagged the pre-overhaul snapshot (`pre-overhaul-baseline`).
- Recorded the failing-tests baseline (36 failed, 440 passed, 1 error plus a
  collection error; see `.agents/W0_BASELINE.md`).
- Added golden fixtures (`tests/fixtures/w0_golden/`) that regenerate
  byte-identically; every later unit re-verified them (`--check` 3/3
  IDENTICAL). No production code changes.

### W1 — Packaging and repo skeleton (PR #44, `fdaa553b`)

- Added `pyproject.toml` (project metadata, black/isort/mypy config, pytest
  settings mirroring `pytest.ini`, which stays canonical) and
  `requirements.lock` (pins captured from the W0 environment; absent packages
  keep `requirements.txt` floors and are marked not installed).
- Declared the canonical layout: new `experiments/` and `archive/` dirs with
  READMEs. Tightened ignore rules; committed caches turned out to be a
  verified no-op (none were tracked).
- Migration: install still works from `requirements.txt`; the lock is the
  reproducible path (`pip install -r requirements.lock`).

### W2 — Entry-point unification (PR #45, `e1e61bd0`)

- Moved root `main.py` runner logic verbatim into
  `npdl/simulation/experiments.py` (`load_scenarios`, `setup_experiment`,
  `save_results`, `print_comparative_summary`, `main`); `main.py` is now a
  thin shim emitting `DeprecationWarning` and re-exporting those names.
- Removed `run_npd_simulator.py`: it imported a package path that does not
  exist at root (`ModuleNotFoundError`, reproduced) and served only the
  legacy tree.
- Added CLI smoke tests (`tests/test_cli_smoke.py`, 14 tests): `run.py`
  `simulate`/`visualize`/`interactive --help`, dispatch wiring, shim
  warn-and-delegate.
- Migration: run `python run.py simulate` (or import from
  `npdl.simulation.experiments`) instead of `python main.py`; see
  [docs/MIGRATION.md](docs/MIGRATION.md).

### W3 — Agent/environment consolidation (PR #46, `a4099135`)

- Ported the versioned v9 agent implementations exactly into `npdl/core/`:
  `tournament_agents.py` (`StaticAgent` family, `PairwiseAdaptiveQLearner`,
  `HystereticQLearner`, `NeighborhoodAdaptiveQLearner`, `LegacyQLearner`,
  `Legacy3RoundQLearner`), `modular_strategies.py`, `modular_agents.py`
  (plus the 10 `create_*` factories), with an additive-only
  `npdl.core/__init__.py` export. No existing `npdl/core` behavior changed.
- Two older-snapshot behaviors preserved opt-in and tested:
  `StaticAgent(error_decay_rate=0.9995)` (v7 TFT-E error decay) and
  `optimistic_init=0.1`. v5/v8 agent files verified code-identical to v9;
  v1/v6/v7, `simple_models/`, and environment conventions recorded as
  covered or superseded (see the PR for the full accounting).
- Added 98 golden-equivalence tests (`tests/test_tournament_agents.py`,
  `tests/test_modular_agents.py`) comparing old vs new on identical seeded
  inputs. Suite delta was exactly the new green tests; zero new failures.

### W4 — Archive pass (PR #47, `c1405d73`)

- Moved superseded families into `archive/` with `git mv`
  (history-preserving, all R100 renames, one commit per family, 182 files):
  `final_experimentations/v1..v8` (116), `legacy/` (30),
  `legacy_cleaned/` (13), and six `code_for_website/` subdirs (23).
- Added `archive/MANIFEST.md` (origin path, what superseded it, how to run
  each archived copy) and updated `archive/README.md`; repointed the
  test-only v7 loader at the archived copy (1 line, no behavior change).
- Deliberately kept runnable: `v9` and `code_for_website/main_runs/` (which
  also carries live user modifications); result dumps and `npd_simulator/`
  left for W5. Verified no live import resolves into `archive/`.
- Migration: every moved path is mapped in [docs/MIGRATION.md](docs/MIGRATION.md).

### W5 — Experiment system (PR #48, `976e6221`)

- New `npdl/experiments/` run registry: `create_run()` records seed, config
  hash (sha256 of canonical JSON), and command line;
  `ExperimentRun.finalize()` writes a `manifest.json` of artifact hashes;
  `verify_manifest()` re-checks it. Deterministic run-dir names
  (`{experiment}_seed{seed}_{hash8}`).
- Migrated all four `scripts/runners/*` onto the registry (each gains
  `--seed`, default 0; re-running with the same seed reproduces manifest
  hashes; thin diffs, no algorithm changes).
- Added `scenarios/schema.json` + `configs/schema.json` with a
  dependency-free validator (`validate_scenario_file`,
  `validate_config_file`) and `tests/test_config_schemas.py` (existing
  files pass, invalid cases fail).
- Uncommitted result dumps (`parameter_sweep_results/`, `evolution_analysis/`;
  `demo_results/` had nothing committed), extended `.gitignore`, and kept one
  golden fixture (`tests/fixtures/w5_golden/strategy_stats.csv`, pinned by
  `tests/test_w5_golden_fixture.py`). 40 new tests, all green.
- Migration: regenerate old dumps with the seeded runners; old committed
  dumps survive in history before this PR's merge.

### W6 — Test suite green (PR #49, `00680d80`)

- Fixed the full W0 baseline (36 failures + 1 error + 2 collection layers),
  one commit per area: `conftest` pytest-9 fixture params, plotly skip guard,
  TFT ecosystem/pairwise setups, logging utilities, advanced strategies
  (incl. a textbook Wolf-PHC implementation), CLI viz wiring, refactored-path
  mapping. Code was fixed where tests encoded documented behavior; test
  changes were limited to setup bugs, stale contracts, the planned layout
  move, and provably unpassable bars (each justified in its commit message).
- Result: stock `pytest tests/ -q` → **628 passed, 1 skipped**, golden
  3/3 IDENTICAL.

### W7 — Docs and paper (PR #50, `702de29e`)

- Rewrote the root README around the canonical layout (every command/path
  verified by execution).
- Fixed all dead links (5 found, incl. `docs/README.md` → nonexistent
  `testing/`) and added `scripts/analysis/check_doc_links.py` with
  `tests/test_doc_links.py` (repo-wide scan clean). Docs-only plus
  `.gitignore`; zero `.py` behavior changes.
- Folded `COMPREHENSIVE_NPD_DOCUMENTATION.md` and `DEEP_RESEARCH_DIGEST.md`
  from root into `docs/` via `git mv` (history preserved, no stubs).
- Renamed `Paper Resources/` → `paper/`, untracked LaTeX build outputs and
  `*~` backups, extended `.gitignore`, added `paper/README.md` rebuild
  notes (`prisoners.pdf` stays tracked as the distributable).
- Suite: 641 passed, 1 skipped. Migration: see
  [docs/MIGRATION.md](docs/MIGRATION.md) for every moved doc path.

### W8 — Dashboards (PR #51, `58d4278a`)

- `npdl/visualization/dashboard.py` is the canonical dashboard; documented in
  `docs/DASHBOARD.md` (launch, data layout, tests).
- Archived (not converted) the static pages: `web-dashboard/`,
  `docs/web-dashboard/`, `docs/WEB_DASHBOARD_PLAN.md`, and root
  `npd_cooperation_dashboard.html` → `archive/web-dashboard/` with manifest
  rows. Rationale: the JS bundle reimplemented the canonical charts, invented
  data via `Math.random()` when files were absent, and no canonical JSON
  export format existed for a thin consumer.
- Added a dashboard figure smoke test (no browser; documented skip without
  the Dash stack). Suite: 641 passed, 2 skipped; links clean.

### W9 — CI gates (PR #52, `f71983c1`)

- New workflows on every PR and push to `main`: `tests.yml` (stock suite on
  Python 3.13 from `requirements.lock` with `requirements.txt` fallback,
  plus a coverage job uploading XML as a build artifact), `lint.yml`
  (`black --check`, `isort --check-only`, `mypy` per `pyproject.toml`),
  `docs.yml` (the W7 link checker, stdlib-only). Existing Qodana workflow
  untouched. Each gate was proven to fail red and pass green.
- Format-only pass (black/isort over `npdl/ tests/ scripts/ run.py main.py`);
  suite and golden re-verified identical afterwards.
- CI exposed and fixed three latent full-stack issues: declared the missing
  `scipy` dependency, pinned the golden CSV's line endings via
  `.gitattributes`, and excluded `visualization/dashboard.py` from mypy
  (Dash-4 stub error). Pre-existing mypy errors in 7 files and one
  isort-dirty file owned outside the lane are documented exclusions with
  tracked follow-ups (see the PR).
- Final CI state: 668 passed (full viz stack installed), coverage 73% with
  artifact, lint/docs-links/Qodana green.

### Chore — Remove Claude review gate (PR #53, `a199de8f`)

- Removed `.github/workflows/claude-code-review.yml`: the bot account is out
  of credits, so the check failed on every PR without reviewing anything.
  The `@claude`-mention workflow (`claude.yml`) is untouched. The PR itself
  proved the gate's absence with all other gates green.

### W10 — Retroactive QA sweep (no PR, read-only)

- Three independent sweep lenses (correctness, quality, surface) re-verified
  every merged unit: behavior equivalence via golden outputs, test honesty,
  style, docs accuracy, no stray artifacts. All PASS, zero findings, no fix
  PRs required. Verdicts recorded in `.agents/ORCHESTRATION_LOG.md`.

## [0.1.0] - 2026-09-26

Pre-release packaging baseline (W1, PR #44): `pyproject.toml` declared the
project as `npdl` version 0.1.0. Everything before 1.0.0 above is the
W0–W10 overhaul history; earlier project history lives in git before the
`pre-overhaul-baseline` tag.
