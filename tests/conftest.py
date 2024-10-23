"""Shared, session-scoped fixtures: the design, the seeded survey and the fitted models."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from levelworth.attributes import load_spec
from levelworth.design import build_design
from levelworth.latentclass import best_by_bic, select_classes
from levelworth.mnl import estimate
from levelworth.panel import build_panel
from levelworth.screen import screen
from levelworth.simulate import simulate_survey

ROOT = Path(__file__).resolve().parents[1]
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def clean(text: str) -> str:
    """Strip ANSI codes and collapse whitespace for CLI assertions."""
    return re.sub(r"\s+", " ", ANSI.sub("", text)).strip()


@pytest.fixture(scope="session")
def spec():
    return load_spec(ROOT / "config" / "broadband.yaml")


@pytest.fixture(scope="session")
def design_report(spec):
    return build_design(spec, n_tasks=12, n_blocks=10, n_alts=3, seed=1)


@pytest.fixture(scope="session")
def survey(spec, design_report):
    return simulate_survey(spec, design_report.levels, seed=2)


@pytest.fixture(scope="session")
def panel(spec, design_report, survey):
    return build_panel(spec, design_report.levels, survey.respondents, survey.choices)


@pytest.fixture(scope="session")
def pooled(panel):
    return estimate(panel)


@pytest.fixture(scope="session")
def screened(spec, panel):
    return screen(panel, spec.price_index)


@pytest.fixture(scope="session")
def class_fits(spec, screened):
    return select_classes(screened.clean_panel, spec.price_index, max_classes=4)


@pytest.fixture(scope="session")
def best_fit(class_fits):
    return best_by_bic(class_fits)


@pytest.fixture(scope="session")
def truth_betas(spec):
    from levelworth.simulate import true_classes

    return np.array([c.beta for c in true_classes(spec)])
