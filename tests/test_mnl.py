import numpy as np
import pytest

from levelworth import mnl
from levelworth.panel import Panel, build_panel
from levelworth.simulate import simulate_survey, true_classes


def random_panel(rng, n_resp=40, n_tasks=6, n_alts=4, k=3, beta=None):
    t = n_resp * n_tasks
    x = rng.normal(size=(t, n_alts, k))
    beta = np.array([0.8, -0.5, 0.3]) if beta is None else beta
    v = x @ beta + rng.gumbel(size=(t, n_alts))
    y = v.argmax(axis=1)
    resp = np.repeat(np.arange(n_resp), n_tasks)
    return Panel(x, y, resp, np.arange(n_resp), n_tasks)


def test_hand_computed_probabilities():
    x = np.array([[[1.0], [0.0], [-0.5]]])
    p = mnl.choice_probabilities(np.array([1.0]), x)[0]
    assert p == pytest.approx([0.62853, 0.23122, 0.14024], abs=1e-5)
    assert p.sum() == pytest.approx(1.0)


def test_gradient_matches_central_differences():
    rng = np.random.default_rng(0)
    panel = random_panel(rng)
    beta = np.array([0.3, 0.2, -0.4])
    analytic = mnl.gradient(beta, panel.x, panel.y)
    numeric = np.zeros(3)
    h = 1e-5
    for i in range(3):
        step = np.zeros(3)
        step[i] = h
        up = mnl.log_likelihood(beta + step, panel.x, panel.y)
        down = mnl.log_likelihood(beta - step, panel.x, panel.y)
        numeric[i] = (up - down) / (2 * h)
    assert np.max(np.abs(analytic - numeric) / np.maximum(np.abs(analytic), 1.0)) < 1e-6


def test_hessian_matches_differences_of_the_gradient():
    rng = np.random.default_rng(1)
    panel = random_panel(rng)
    beta = np.array([0.1, -0.2, 0.5])
    analytic = mnl.hessian(beta, panel.x, panel.y)
    numeric = np.zeros((3, 3))
    h = 1e-5
    for i in range(3):
        step = np.zeros(3)
        step[i] = h
        numeric[:, i] = (
            mnl.gradient(beta + step, panel.x, panel.y)
            - mnl.gradient(beta - step, panel.x, panel.y)
        ) / (2 * h)
    assert np.allclose(analytic, numeric, rtol=1e-6, atol=1e-6)


def test_combined_evaluation_agrees_with_the_separate_functions():
    rng = np.random.default_rng(2)
    panel = random_panel(rng)
    w = rng.uniform(0.2, 1.5, size=len(panel.y))
    beta = np.array([0.4, 0.1, -0.3])
    ll, g, h = mnl.evaluate(beta, panel.x, panel.y, w)
    assert ll == pytest.approx(mnl.log_likelihood(beta, panel.x, panel.y, w))
    assert np.allclose(g, mnl.gradient(beta, panel.x, panel.y, w))
    assert np.allclose(h, mnl.hessian(beta, panel.x, panel.y, w))


def test_hessian_at_the_mle_is_negative_definite(pooled, panel):
    eigenvalues = np.linalg.eigvalsh(mnl.hessian(pooled.beta, panel.x, panel.y))
    assert eigenvalues.max() < 0
    assert np.abs(mnl.gradient(pooled.beta, panel.x, panel.y)).max() < 1e-3


def test_newton_and_bfgs_reach_the_same_maximum():
    rng = np.random.default_rng(3)
    panel = random_panel(rng, n_resp=60)
    newton = mnl.fit_mnl(panel.x, panel.y)
    beta, ll, ok, _ = mnl.bfgs_maximise(np.zeros(3), panel.x, panel.y, None)
    assert newton.method == "newton" and newton.converged and ok
    assert ll == pytest.approx(newton.log_likelihood, abs=1e-6)
    assert beta == pytest.approx(newton.beta, abs=1e-3)


def test_newton_failure_falls_back_to_bfgs():
    rng = np.random.default_rng(4)
    panel = random_panel(rng)
    fit = mnl.fit_mnl(panel.x, panel.y, max_iter=1)
    assert fit.method == "bfgs" and fit.converged
    reference = mnl.fit_mnl(panel.x, panel.y)
    assert fit.beta == pytest.approx(reference.beta, abs=1e-3)


def test_integer_weights_equal_repeating_tasks():
    rng = np.random.default_rng(5)
    panel = random_panel(rng, n_resp=20)
    w = rng.integers(1, 4, size=len(panel.y)).astype(float)
    weighted = mnl.fit_mnl(panel.x, panel.y, w)
    idx = np.repeat(np.arange(len(panel.y)), w.astype(int))
    repeated = mnl.fit_mnl(panel.x[idx], panel.y[idx])
    assert weighted.beta == pytest.approx(repeated.beta, abs=1e-7)


def test_clustered_errors_are_larger_when_respondents_differ():
    rng = np.random.default_rng(6)
    n_resp, n_tasks = 120, 8
    x = rng.normal(size=(n_resp * n_tasks, 3, 2))
    individual = rng.normal(0.8, 1.0, size=n_resp)  # taste heterogeneity inside the panel
    beta = np.stack([individual, np.full(n_resp, -0.5)], axis=1)
    v = np.einsum("tjk,tk->tj", x, np.repeat(beta, n_tasks, axis=0))
    y = (v + rng.gumbel(size=v.shape)).argmax(axis=1)
    panel = Panel(x, y, np.repeat(np.arange(n_resp), n_tasks), np.arange(n_resp), n_tasks)
    fit = mnl.fit_mnl(panel.x, panel.y)
    naive = np.sqrt(np.diag(np.linalg.inv(-mnl.hessian(fit.beta, panel.x, panel.y))))
    robust = np.sqrt(np.diag(mnl.sandwich_cov(fit.beta, panel.x, panel.y, panel.resp)))
    assert robust[0] > 1.2 * naive[0]


def test_single_class_recovery(spec, design_report):
    survey = simulate_survey(spec, design_report.levels, seed=11, n=800, n_classes=1)
    panel = build_panel(spec, design_report.levels, survey.respondents, survey.choices)
    fit = mnl.estimate(panel)
    truth = true_classes(spec, 1)[0].beta
    assert fit.converged
    z = np.abs(fit.beta - truth) / fit.se
    assert z.max() < 3, dict(zip(spec.param_names, z.round(2), strict=True))
    price = spec.price_index
    assert abs(fit.beta[price] / truth[price] - 1) < 0.10
