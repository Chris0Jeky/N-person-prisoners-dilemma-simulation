# Three-person study: Tragic Valley and Reciprocity Hill

The code and pictures behind the paper's three-agent study. This folder is a
reference: it is kept runnable and unchanged so the published figures can be
traced, and new work goes in `npdl/`.

| Path | What it is |
|---|---|
| `final_experimentations/v9/` | Final version of the agents, demos and scaling runs. `npdl/core/tournament_agents.py`, `modular_agents.py` and `modular_strategies.py` are exact ports, and the tests compare them on seeded inputs. |
| `code_for_website/static_figure_generator/` | Standalone script for the static-policy figures. |
| `pictures/` | Rendered figures. |

The paper's sources and plotted data are in [`paper/`](../paper/README.md).

The `npd_simulator/` framework, its runners, visualisers and guides moved to
`archive/3-Person_Tragic_vs_Reciprocity/`. The
[archive manifest](../archive/MANIFEST.md) says why and how to run them.
