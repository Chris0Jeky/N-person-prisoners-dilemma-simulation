"""Named, reproducible studies built on :mod:`npdl.social`.

A study asks one question. It has parameters, produces one tidy table, draws one
figure and states findings computed from that table. ``python run.py study list``
shows them all. Each lives in a module of its own and registers itself on import.
"""

from npdl.studies.core import (
    STUDIES,
    Study,
    check_study,
    run_studies,
    run_study,
    study,
)

# The order here is the order in which ``study list`` shows them
from npdl.studies import vote_dial  # isort: skip  # noqa: F401
from npdl.studies import group_size  # isort: skip  # noqa: F401
from npdl.studies import changing_games  # isort: skip  # noqa: F401
from npdl.studies import exit_and_punishment  # isort: skip  # noqa: F401
from npdl.studies import collective_risk  # isort: skip  # noqa: F401
from npdl.studies import networks  # isort: skip  # noqa: F401
from npdl.studies import group_structure  # isort: skip  # noqa: F401
from npdl.studies import aimed_help  # isort: skip  # noqa: F401
from npdl.studies import dial_evolution  # isort: skip  # noqa: F401
from npdl.studies import group_reputation  # isort: skip  # noqa: F401
from npdl.studies import learning_groups  # isort: skip  # noqa: F401

__all__ = ["STUDIES", "Study", "check_study", "run_studies", "run_study", "study"]
