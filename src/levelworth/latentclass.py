"""Latent-class multinomial logit by EM with seeded multi-start and BIC/CAIC selection."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import logsumexp

from .mnl import fit_mnl, newton_step_maximise, task_log_probs, task_scores
from .panel import Panel

MIN_SHARE = 0.01
SCREEN_ITER = 40  # EM iterations every start gets before the finalists are chosen
FINALISTS = 3


@dataclass
class LCFit:
    n_classes: int
    beta: np.ndarray  # (K, P)
    pi: np.ndarray  # (K,)
    log_likelihood: float
    posterior: np.ndarray  # (R, K)
    trace: list[float]
    iterations: int
    n_resp: int
    n_tasks: int
    price_index: int
    start_log_likelihoods: list[float] = field(default_factory=list)

    @property
    def n_params(self) -> int:
        return self.n_classes * self.beta.shape[1] + self.n_classes - 1

    @property
    def bic(self) -> float:
        return -2 * self.log_likelihood + self.n_params * np.log(self.n_tasks)

    @property
    def caic(self) -> float:
        return -2 * self.log_likelihood + self.n_params * (np.log(self.n_tasks) + 1)


def class_log_likelihoods(beta: np.ndarray, panel: Panel) -> np.ndarray:
    """Per-respondent log-likelihood under each class, shape (R, K)."""
    cols = [panel.respondent_sum(task_log_probs(b, panel.x, panel.y)) for b in beta]
    return np.stack(cols, axis=1)


def e_step(beta: np.ndarray, pi: np.ndarray, panel: Panel) -> tuple[np.ndarray, float]:
    joint = class_log_likelihoods(beta, panel) + np.log(pi)
    norm = logsumexp(joint, axis=1)
    return np.exp(joint - norm[:, None]), float(norm.sum())


def run_em(
    panel: Panel,
    beta: np.ndarray,
    pi: np.ndarray,
    tol: float = 1e-7,
    max_iter: int = 1000,
    newton_steps: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float], bool]:
    """EM from a starting point. Returns beta, pi, posterior, log-likelihood trace, ok.

    Each M step takes damped Newton steps on the weighted class likelihood, so the observed-data
    log-likelihood never decreases (generalised EM). `ok` is False if a class collapses.
    """
    beta = beta.copy()
    posterior, ll = e_step(beta, pi, panel)
    trace = [ll]
    for _ in range(max_iter):
        pi = posterior.mean(axis=0)
        if pi.min() < MIN_SHARE:
            return beta, pi, posterior, trace, False
        for k in range(len(pi)):
            weights = posterior[panel.resp, k]
            beta[k], _, _, _ = newton_step_maximise(
                beta[k], panel.x, panel.y, weights, max_iter=newton_steps, tol=1e-12
            )
        posterior, ll = e_step(beta, pi, panel)
        trace.append(ll)
        if ll - trace[-2] < tol:
            break
    pi = posterior.mean(axis=0)
    return beta, pi, posterior, trace, bool(pi.min() >= MIN_SHARE)


def _sorted(beta: np.ndarray, pi: np.ndarray, posterior: np.ndarray, price_index: int):
    """Order classes by price coefficient, least price-sensitive first (fixes label switching)."""
    order = np.argsort(-beta[:, price_index], kind="stable")
    return beta[order], pi[order], posterior[:, order]


def fit_latent_class(
    panel: Panel,
    n_classes: int,
    price_index: int,
    n_starts: int = 10,
    seed: int = 4,
    tol: float = 1e-7,
) -> LCFit:
    """Best of `n_starts` seeded EM runs by final log-likelihood."""
    pooled = fit_mnl(panel.x, panel.y)
    n_tasks = len(panel.y)
    if n_classes == 1:
        posterior = np.ones((panel.n_resp, 1))
        return LCFit(
            1, pooled.beta[None, :], np.ones(1), pooled.log_likelihood, posterior,
            [pooled.log_likelihood], pooled.iterations, panel.n_resp, n_tasks, price_index,
            [pooled.log_likelihood],
        )  # fmt: skip
    rng = np.random.default_rng(seed)
    pi0 = np.full(n_classes, 1.0 / n_classes)
    # Stage one: every start runs a short EM. Stage two: the leading starts run to convergence.
    pending = []
    for _ in range(n_starts):
        beta0 = pooled.beta + rng.normal(0.0, 0.5, size=(n_classes, len(pooled.beta)))
        beta, pi, posterior, trace, ok = run_em(panel, beta0, pi0, tol, max_iter=SCREEN_ITER)
        if ok:
            pending.append((trace[-1], beta, pi, posterior, trace))
    if not pending:
        raise RuntimeError(f"every start collapsed a class for {n_classes} classes")
    pending.sort(key=lambda item: -item[0])
    starts = [item[0] for item in pending]
    best = None
    for _, beta, pi, posterior, trace in pending[:FINALISTS]:
        beta, pi, posterior, more, ok = run_em(panel, beta, pi, tol)
        trace = trace + more[1:]
        if ok and (best is None or trace[-1] > best[3][-1]):
            best = (beta, pi, posterior, trace)
    if best is None:
        raise RuntimeError(f"every start collapsed a class for {n_classes} classes")
    beta, pi, posterior, trace = best
    beta, pi, posterior = _sorted(beta, pi, posterior, price_index)
    return LCFit(
        n_classes, beta, pi, trace[-1], posterior, trace, len(trace) - 1, panel.n_resp, n_tasks,
        price_index, sorted(starts, reverse=True),
    )  # fmt: skip


def refit_from(panel: Panel, fit: LCFit, tol: float = 1e-6) -> LCFit:
    """Re-run EM from an existing solution (used by the respondent bootstrap)."""
    beta, pi, posterior, trace, _ = run_em(panel, fit.beta, fit.pi, tol)
    beta, pi, posterior = _sorted(beta, pi, posterior, fit.price_index)
    return LCFit(
        fit.n_classes, beta, pi, trace[-1], posterior, trace, len(trace) - 1, panel.n_resp,
        len(panel.y), fit.price_index,
    )  # fmt: skip


def select_classes(
    panel: Panel, price_index: int, max_classes: int = 4, n_starts: int = 10, seed: int = 4
) -> list[LCFit]:
    return [
        fit_latent_class(panel, k, price_index, n_starts=n_starts, seed=seed)
        for k in range(1, max_classes + 1)
    ]


def best_by_bic(fits: list[LCFit]) -> LCFit:
    return min(fits, key=lambda f: (f.bic, f.n_classes))


def _mixture_scores(theta: np.ndarray, panel: Panel, n_classes: int) -> np.ndarray:
    """Per-respondent score of the mixture log-likelihood, shape (R, D).

    theta holds the class coefficients (K x P) followed by K-1 logits of the class shares, the
    last class being the reference with logit 0.
    """
    n_par = panel.x.shape[2]
    beta = theta[: n_classes * n_par].reshape(n_classes, n_par)
    logits = np.append(theta[n_classes * n_par :], 0.0)
    pi = np.exp(logits - logsumexp(logits))
    posterior, _ = e_step(beta, pi, panel)
    blocks = []
    for k in range(n_classes):
        per_resp = panel.respondent_sum(task_scores(beta[k], panel.x, panel.y))
        blocks.append(posterior[:, [k]] * per_resp)
    share = posterior - pi
    return np.hstack(blocks + [share[:, : n_classes - 1]])


def mixture_covariance(fit: LCFit, panel: Panel, step: float = 1e-5) -> np.ndarray:
    """Respondent-clustered sandwich covariance of the whole mixture (class coefficients first).

    Unlike a per-class sandwich with the posteriors held fixed, this one lets class membership
    be uncertain, so the standard errors reflect that respondents are assigned to classes by the
    same data. The bread is a central-difference Jacobian of the summed analytic scores.
    """
    k = fit.n_classes
    pi = np.clip(fit.pi, 1e-12, None)
    theta = np.concatenate([fit.beta.ravel(), np.log(pi[:-1] / pi[-1])])
    scores = _mixture_scores(theta, panel, k)
    meat = scores.T @ scores
    jac = np.zeros((len(theta), len(theta)))
    for d in range(len(theta)):
        up, down = theta.copy(), theta.copy()
        up[d] += step
        down[d] -= step
        jac[:, d] = (
            _mixture_scores(up, panel, k).sum(axis=0) - _mixture_scores(down, panel, k).sum(axis=0)
        ) / (2 * step)
    bread = np.linalg.inv(-(jac + jac.T) / 2)
    return bread @ meat @ bread


def class_covariances(fit: LCFit, panel: Panel) -> list[np.ndarray]:
    """Covariance of each class's coefficients, taken from the full mixture covariance."""
    full = mixture_covariance(fit, panel)
    n_par = fit.beta.shape[1]
    return [
        full[i * n_par : (i + 1) * n_par, i * n_par : (i + 1) * n_par] for i in range(fit.n_classes)
    ]
