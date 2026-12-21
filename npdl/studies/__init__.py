"""Named, reproducible studies built on :mod:`npdl.social`.

A study asks one question. It has parameters, produces one tidy table, draws one
figure and states findings computed from that table. ``python run.py study list``
shows them all.
"""

from npdl.studies.core import STUDIES, Study, run_study, study

# Importing the catalogue registers the studies
from npdl.studies import catalogue  # isort: skip  # noqa: F401
from npdl.studies import aimed_help  # isort: skip  # noqa: F401
from npdl.studies import dial_evolution  # isort: skip  # noqa: F401
from npdl.studies import group_reputation  # isort: skip  # noqa: F401
from npdl.studies import learning_groups  # isort: skip  # noqa: F401

__all__ = ["STUDIES", "Study", "run_study", "study"]
