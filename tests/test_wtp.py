import numpy as np
import pytest

from levelworth.latentclass import class_covariances
from levelworth.mnl import estimate
from levelworth.wtp import (
    delta_method_se,
    wtp_levels,
    wtp_table,
    wtp_values,
)


@pytest.fixture(scope="module")
def table(spec, screened, best_fit):
    pooled = estimate(screened.clean_panel)
    return wtp_table(spec, screened.clean_panel, pooled, best_fit, n_boot=200, seed=5)


def row(table, group_prefix, level):
    return next(r for r in table if r.group.startswith(group_prefix) and r.level == level)


def test_wtp_for_one_gbps_in_each_class(table):
    speed = row(table, "class 1", "1 Gbps")
    value = row(table, "class 2", "1 Gbps")
    assert speed.estimate == pytest.approx(34.2857, rel=0.25)
    assert value.estimate == pytest.approx(5.5556, abs=2.5)


def test_delta_method_and_bootstrap_errors_agree(table):
    for group in ("pooled", "class 1", "class 2"):
        r = row(table, group, "1 Gbps")
        assert r.se_delta == pytest.approx(r.se_boot, rel=0.20), group


def test_confidence_interval_is_symmetric_around_the_estimate(table):
    r = row(table, "class 1", "2 Gbps")
    assert (r.ci_low + r.ci_high) / 2 == pytest.approx(r.estimate)
    assert r.ci_high - r.ci_low == pytest.approx(2 * 1.959964 * r.se_delta)


def test_wtp_formula_on_a_hand_example(spec):
    beta = np.zeros(spec.n_params)
    beta[spec.param_index("speed[1 Gbps]")] = 1.2
    beta[spec.price_index] = -0.35
    values = dict(zip([lvl for _, lvl, _ in wtp_levels(spec)], wtp_values(spec, beta), strict=True))
    assert values["1 Gbps"] == pytest.approx(34.2857, abs=1e-3)
    assert values["2 Gbps"] == 0.0


def test_delta_method_gradient_matches_finite_differences(spec):
    rng = np.random.default_rng(0)
    beta = rng.normal(size=spec.n_params)
    beta[spec.price_index] = -0.7
    a = rng.normal(size=(spec.n_params, spec.n_params))
    cov = a @ a.T / 50
    analytic = delta_method_se(spec, beta, cov)
    h = 1e-6
    for i, (_, _, col) in enumerate(wtp_levels(spec)):
        grad = np.zeros(spec.n_params)
        for j in (col, spec.price_index):
            step = np.zeros(spec.n_params)
            step[j] = h
            grad[j] = (wtp_values(spec, beta + step)[i] - wtp_values(spec, beta - step)[i]) / (
                2 * h
            )
        assert analytic[i] == pytest.approx(np.sqrt(grad @ cov @ grad), rel=1e-6)


def test_class_covariances_are_symmetric_positive_definite(best_fit, screened):
    for cov in class_covariances(best_fit, screened.clean_panel):
        assert np.allclose(cov, cov.T)
        assert np.linalg.eigvalsh(cov).min() > 0
