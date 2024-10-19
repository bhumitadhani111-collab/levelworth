"""Multinomial logit: log-likelihood, analytic gradient and Hessian, MLE, clustered errors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .panel import Panel


def choice_probabilities(beta: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Softmax over the alternatives of each task. x has shape (T, J, K)."""
    v = x @ beta
    e = np.exp(v - v.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def task_log_probs(beta: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Log probability of the chosen alternative in every task."""
    v = x @ beta
    top = v.max(axis=1)
    return v[np.arange(len(y)), y] - top - np.log(np.exp(v - top[:, None]).sum(axis=1))


def log_likelihood(
    beta: np.ndarray, x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None
) -> float:
    lp = task_log_probs(beta, x, y)
    return float(lp.sum() if w is None else (w * lp).sum())


def task_scores(beta: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-task gradient of the log-likelihood, shape (T, K): x_chosen - sum_j p_j x_j."""
    p = choice_probabilities(beta, x)
    expected = np.einsum("tj,tjk->tk", p, x)
    return x[np.arange(len(y)), y] - expected


def gradient(
    beta: np.ndarray, x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None
) -> np.ndarray:
    scores = task_scores(beta, x, y)
    return scores.sum(axis=0) if w is None else w @ scores


def hessian(
    beta: np.ndarray, x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None
) -> np.ndarray:
    """Analytic Hessian of the log-likelihood: -sum_t w_t X'(diag(p) - pp')X."""
    p = choice_probabilities(beta, x)
    weights = np.ones(len(y)) if w is None else w
    expected = np.einsum("tj,tjk->tk", p, x)
    k = x.shape[2]
    flat = x.reshape(-1, k)
    second = flat.T @ (flat * (weights[:, None] * p).reshape(-1, 1))
    outer = expected.T @ (expected * weights[:, None])
    return -(second - outer)


@dataclass
class MNLFit:
    beta: np.ndarray
    log_likelihood: float
    converged: bool
    iterations: int
    method: str
    cov: np.ndarray | None = None

    @property
    def se(self) -> np.ndarray:
        if self.cov is None:
            raise ValueError("no covariance computed")
        return np.sqrt(np.diag(self.cov))


def evaluate(
    beta: np.ndarray, x: np.ndarray, y: np.ndarray, w: np.ndarray | None
) -> tuple[float, np.ndarray, np.ndarray]:
    """Log-likelihood, gradient and Hessian from a single pass over the tasks."""
    v = x @ beta
    top = v.max(axis=1, keepdims=True)
    e = np.exp(v - top)
    total = e.sum(axis=1, keepdims=True)
    p = e / total
    rows = np.arange(len(y))
    weights = np.ones(len(y)) if w is None else w
    ll = float(weights @ (v[rows, y] - top[:, 0] - np.log(total[:, 0])))
    expected = np.einsum("tj,tjk->tk", p, x)
    grad = weights @ (x[rows, y] - expected)
    k = x.shape[2]
    flat = x.reshape(-1, k)
    second = flat.T @ (flat * (weights[:, None] * p).reshape(-1, 1))
    hess = -(second - expected.T @ (expected * weights[:, None]))
    return ll, grad, hess


def newton_step_maximise(
    beta: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray | None,
    max_iter: int = 50,
    tol: float = 1e-10,
) -> tuple[np.ndarray, float, bool, int]:
    """Newton ascent with backtracking line search. Returns (beta, ll, converged, iterations)."""
    ll, g, h = evaluate(beta, x, y, w)
    for it in range(1, max_iter + 1):
        try:
            direction = np.linalg.solve(-h, g)
        except np.linalg.LinAlgError:
            return beta, ll, False, it
        decrement = float(g @ direction)
        if not np.isfinite(decrement) or decrement < 0:
            return beta, ll, False, it
        if decrement / 2 < tol:
            return beta, ll, True, it
        step = 1.0
        while step > 1e-12:
            candidate = beta + step * direction
            new_ll = log_likelihood(candidate, x, y, w)
            if new_ll >= ll + 1e-4 * step * decrement:
                break
            step *= 0.5
        else:
            return beta, ll, False, it
        beta = candidate
        ll, g, h = evaluate(beta, x, y, w)
    return beta, ll, False, max_iter


def bfgs_maximise(
    beta: np.ndarray, x: np.ndarray, y: np.ndarray, w: np.ndarray | None
) -> tuple[np.ndarray, float, bool, int]:
    result = minimize(
        lambda b: -log_likelihood(b, x, y, w),
        beta,
        jac=lambda b: -gradient(b, x, y, w),
        method="BFGS",
        options={"gtol": 1e-6, "maxiter": 500},
    )
    stationary = float(np.abs(gradient(result.x, x, y, w)).max()) < 1e-4
    return result.x, -float(result.fun), bool(result.success or stationary), int(result.nit)


def fit_mnl(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray | None = None,
    beta0: np.ndarray | None = None,
    tol: float = 1e-10,
    max_iter: int = 50,
) -> MNLFit:
    """Maximum likelihood by Newton with line search, falling back to BFGS."""
    start = np.zeros(x.shape[2]) if beta0 is None else np.array(beta0, dtype=float)
    beta, ll, ok, iters = newton_step_maximise(start, x, y, w, max_iter=max_iter, tol=tol)
    method = "newton"
    if not ok:
        beta, ll, ok, nit = bfgs_maximise(beta, x, y, w)
        iters += nit
        method = "bfgs"
    return MNLFit(beta, ll, ok, iters, method)


def sandwich_cov(
    beta: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    resp: np.ndarray,
    w: np.ndarray | None = None,
) -> np.ndarray:
    """Respondent-clustered sandwich covariance H^-1 B H^-1.

    B sums, over respondents, the outer product of that respondent's summed (weighted) scores.
    """
    scores = task_scores(beta, x, y)
    if w is not None:
        scores = scores * w[:, None]
    n_resp = int(resp.max()) + 1
    cluster = np.zeros((n_resp, scores.shape[1]))
    np.add.at(cluster, resp, scores)
    meat = cluster.T @ cluster
    bread = np.linalg.inv(-hessian(beta, x, y, w))
    return bread @ meat @ bread


def estimate(panel: Panel, w: np.ndarray | None = None) -> MNLFit:
    """Fit the pooled MNL on a panel and attach clustered standard errors."""
    fit = fit_mnl(panel.x, panel.y, w)
    fit.cov = sandwich_cov(fit.beta, panel.x, panel.y, panel.resp, w)
    return fit


def mcfadden_r2(fit: MNLFit, panel: Panel) -> float:
    """McFadden R^2 against the equal-shares model (log of 1/J per task)."""
    null = -len(panel.y) * np.log(panel.x.shape[1])
    return 1.0 - fit.log_likelihood / null
