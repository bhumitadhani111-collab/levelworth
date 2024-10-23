import dataclasses
import json

import pandas as pd
import pytest
from typer.testing import CliRunner

from levelworth import analysis
from levelworth.cli import app, em_note
from tests.conftest import ROOT, clean

runner = CliRunner()
CONFIG = str(ROOT / "config" / "broadband.yaml")
MARKET = str(ROOT / "config" / "market.yaml")


def run(*args):
    result = runner.invoke(app, [str(a) for a in args])
    return result, clean(result.output)


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    path = tmp_path_factory.mktemp("survey")
    result, text = run(
        "design", "--data", path, "--config", CONFIG, "--iterations", 800, "--seed", 1
    )
    assert result.exit_code == 0, text
    result, text = run("simulate-responses", "--data", path, "--config", CONFIG, "--n", 160)
    assert result.exit_code == 0, text
    return path


def test_help_lists_every_command():
    result, text = run("--help")
    assert result.exit_code == 0
    for name in (
        "design",
        "simulate-responses",
        "fit",
        "screen",
        "classes",
        "wtp",
        "market",
        "report",
    ):
        assert name in text


def test_design_writes_a_csv_and_reports_d_error(tmp_path):
    result, text = run(
        "design", "--data", tmp_path, "--config", CONFIG, "--iterations", 200, "--blocks", 2
    )
    assert result.exit_code == 0
    assert "searched / random mean" in text
    assert "attribute level total per block" in text
    assert "speed 300 Mbps 24 12-12" in text
    frame = pd.read_csv(tmp_path / "design.csv")
    assert len(frame) == 2 * 12 * 3
    assert set(frame.columns) == {
        "block",
        "task",
        "alt",
        "speed",
        "price",
        "contract",
        "router",
        "installation",
    }


def test_simulate_writes_respondents_choices_and_truth(workdir):
    assert len(pd.read_csv(workdir / "respondents.csv")) == 160
    assert len(pd.read_csv(workdir / "choices.csv")) == 160 * 12
    truth = json.loads((workdir / "truth.json").read_text())
    assert [c["name"] for c in truth["classes"]] == ["speed seekers", "value seekers"]


def test_fit_prints_every_parameter(workdir):
    result, text = run("fit", "--data", workdir, "--config", CONFIG)
    assert result.exit_code == 0, text
    assert "pooled MNL: 160 respondents, 1920 tasks" in text
    assert "speed[1 Gbps]" in text and "cluster SE" in text


def test_pipeline_screen_classes_wtp_market_report(workdir, tmp_path):
    result, text = run("screen", "--data", workdir, "--config", CONFIG, "--sims", 200)
    assert result.exit_code == 0, text
    assert "planted inattentive flagged:" in text
    result, text = run("classes", "--data", workdir, "--config", CONFIG, "--max", 2, "--starts", 2)
    assert result.exit_code == 0, text
    assert "BIC" in text and "class shares:" in text
    result, text = run("wtp", "--data", workdir, "--config", CONFIG, "--boot", 8)
    assert result.exit_code == 0, text
    assert "SE (delta)" in text
    result, text = run(
        "market", "--data", workdir, "--config", CONFIG, "--plans", MARKET,
        "--price-scan", "Gigabit", "--grid", "50:70:10",
    )  # fmt: skip
    assert result.exit_code == 0, text
    assert "IIA check" in text and "revenue-maximising price" in text
    out = tmp_path / "out"
    result, text = run(
        "report", "--data", workdir, "--config", CONFIG, "--plans", MARKET, "--out", out,
        "--boot", 8,
    )  # fmt: skip
    assert result.exit_code == 0, text
    report = (out / "report.md").read_text()
    for heading in ("Part-worths by class", "Willingness to pay", "Model selection", "Screening"):
        assert heading in report
    assert (out / "partworths.png").read_bytes()[:4] == b"\x89PNG"


def test_missing_data_is_a_clear_error(tmp_path):
    result, text = run("fit", "--data", tmp_path, "--config", CONFIG)
    assert result.exit_code == 2
    assert "run the earlier steps first" in text


def test_market_rejects_a_bad_grid(workdir):
    result, text = run(
        "market", "--data", workdir, "--config", CONFIG, "--plans", MARKET,
        "--price-scan", "Gigabit", "--grid", "9:1:1",
    )  # fmt: skip
    assert result.exit_code == 2
    assert "STOP >= START" in text


def test_market_rejects_an_unknown_model_before_fitting_anything(tmp_path):
    result, text = run("market", "--data", tmp_path, "--config", CONFIG, "--model", "nested")
    assert result.exit_code == 2
    assert "--model must be 'pooled' or 'classes'" in text
    assert not list(tmp_path.iterdir())


def test_design_clears_files_derived_from_the_previous_design(workdir, tmp_path):
    for name in analysis.FROM_DESIGN:
        (tmp_path / name).write_text("stale")
    result, text = run("design", "--data", tmp_path, "--config", CONFIG, "--iterations", 50)
    assert result.exit_code == 0, text
    assert [p.name for p in tmp_path.iterdir()] == ["design.csv"]


def test_em_note_checks_the_trace(class_fits):
    fit = class_fits[1]
    assert em_note(fit) == f"EM log-likelihood never decreased over {fit.iterations} iterations"
    bad = dataclasses.replace(fit, trace=[-10.0, -9.0, -9.5])
    assert em_note(bad).startswith("EM log-likelihood fell by up to 0.5")
