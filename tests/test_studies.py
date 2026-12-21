"""Every study runs, is reproducible and leaves a complete folder."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from npdl.cli import main
from npdl.experiments import verify_manifest
from npdl.social.votes import Voter, expected_cooperation
from npdl.studies import STUDIES, Study, check_study, run_study, study
from npdl.studies.changing_games import _changing_threshold
from npdl.studies.core import mean_and_error
from npdl.studies.group_size import stable_all_or_none


@pytest.mark.parametrize("name", sorted(STUDIES))
def test_quick_study_leaves_a_complete_folder(name, tmp_path):
    folder = run_study(name, out=str(tmp_path), quick=True)
    table = pd.read_csv(folder / "results.csv")
    assert len(table) > 0
    assert (folder / "figure.png").stat().st_size > 10_000
    summary = (folder / "summary.md").read_text()
    assert "What the runs show" in summary
    assert not re.search(r"\bnan\b", summary)
    assert verify_manifest(str(folder)) == []


def test_results_do_not_depend_on_the_number_of_workers(tmp_path):
    tables = [
        (
            run_study("vote-dial", str(tmp_path / str(jobs)), quick=True, jobs=jobs)
            / "results.csv"
        ).read_bytes()
        for jobs in (1, 2)
    ]
    assert tables[0] == tables[1]


def test_parameters_can_be_overridden_but_not_invented(tmp_path):
    folder = run_study("networks", str(tmp_path), True, overrides={"graphs": 2})
    config = json.loads((folder / "resolved_config.json").read_text())
    assert config["graphs"] == 2 and config["agents"] == 30
    with pytest.raises(ValueError, match="no parameter"):
        run_study("networks", str(tmp_path), overrides={"grahps": 2})
    with pytest.raises(ValueError, match="unknown study"):
        run_study("nothing", str(tmp_path))


def test_registering_twice_or_with_bad_quick_settings_fails():
    first = STUDIES["networks"]
    with pytest.raises(ValueError, match="already registered"):
        study(first)
    broken = Study("x", "?", "", None, None, None, params={"a": 1}, quick={"b": 1})
    with pytest.raises(ValueError, match="unknown parameters"):
        study(broken)


def test_only_pairwise_voting_survives_a_defector_without_noise():
    """The vote-dial summary says so; check the infinite-horizon limit."""
    voters = [Voter("tft")] * 12 + [Voter("defect")]
    limits = [expected_cooperation(voters, s)[0] for s in (1, 2, 3, 4, 6, 12)]
    assert limits[0] == pytest.approx(11 / 12)
    np.testing.assert_allclose(limits[1:], 0, atol=1e-6)


def test_threshold_predictions():
    """Both are the point where one defection against All-or-None breaks even."""
    n, bad = 4, 1.2
    r = stable_all_or_none(n)
    assert r * (n - 1) / n == pytest.approx(2 * (r - 1))
    g = _changing_threshold(n, bad)
    assert g * (n - 1) / n + (bad - 1) == pytest.approx(3 * (g - 1))


def test_mean_and_error_is_a_t_interval():
    out = mean_and_error([1.0, 2.0, 3.0])
    assert out["mean"] == 2 and out["ci95"] == pytest.approx(2.4841, abs=1e-3)


PUBLISHED = Path(__file__).resolve().parents[1] / "docs" / "studies"


@pytest.mark.parametrize("name", ["collective-risk", "exit-and-punishment"])
def test_published_tables_reproduce(name):
    """The two quickest in full; ``run.py study check all`` does the rest."""
    assert check_study(PUBLISHED / name) == []


def test_check_reports_what_differs(tmp_path):
    folder = run_study("networks", str(tmp_path), quick=True)
    assert check_study(folder) == []
    table = pd.read_csv(folder / "results.csv")
    column = table.select_dtypes("number").columns[-1]
    table.loc[0, column] += 0.25
    table.to_csv(folder / "results.csv", index=False)
    (problem,) = check_study(folder)
    assert problem.startswith(f"{column}: 1 of") and problem.endswith("0.25")
    table.iloc[1:].to_csv(folder / "results.csv", index=False)
    assert "another shape" in check_study(folder)[0]


def test_every_study_is_published():
    published = {p.name for p in PUBLISHED.iterdir() if p.is_dir()}
    assert published == set(STUDIES)


def _cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["run.py", *args])
    return main()


def test_command_line(monkeypatch, tmp_path, capsys):
    assert _cli(monkeypatch, "study", "list") == 0
    assert "vote-dial" in capsys.readouterr().out
    out = str(tmp_path)
    run = ("study", "run", "networks", "--quick", "--out", out)
    assert _cli(monkeypatch, *run, "--set", "graphs=2") == 0
    assert "Saved in" in capsys.readouterr().out
    assert _cli(monkeypatch, *run, "--set", "graphs") == 2
    assert _cli(monkeypatch, *run, "--set", "wrong=1") == 2
    assert _cli(monkeypatch, "study", "run", "nothing", "--out", out) == 2
    two = ("networks", "collective-risk", "--quick", "--jobs", "2")
    assert _cli(monkeypatch, "study", "run", *two, "--out", str(tmp_path / "x")) == 0
    assert capsys.readouterr().out.count("Saved in") == 2
    assert _cli(monkeypatch, "study", "run", *two, "--out", out, "--set", "a=1") == 2
    assert _cli(monkeypatch, "study", "check", "exit-and-punishment") == 0
    assert "same" in capsys.readouterr().out
    assert _cli(monkeypatch, "study", "check", "networks", "--saved", out) == 2


def test_vote_dial_plots_more_than_six_vote_sizes(tmp_path):
    folder = run_study("vote-dial", str(tmp_path), quick=True, overrides={"agents": 25})
    assert (folder / "figure.png").exists() and verify_manifest(str(folder)) == []
    with pytest.raises(ValueError, match="at least 3"):
        run_study("vote-dial", str(tmp_path), quick=True, overrides={"agents": 2})
