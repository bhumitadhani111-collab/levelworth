"""Inattentive-respondent screen: root likelihood against a simulated random-responder null."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from .latentclass import LCFit, class_log_likelihoods, fit_latent_class
from .panel import Panel


def mixture_rlh(fit: LCFit, panel: Panel) -> np.ndarray:
    """Root likelihood per respondent under the fitted model.

    RLH is the geometric mean probability of the chosen options: exp(log L_i / T). For a class
    model L_i = sum_k pi_k L_ik; with one class it is the pooled MNL likelihood.
    """
    joint = class_log_likelihoods(fit.beta, panel) + np.log(fit.pi)
    return np.exp(logsumexp(joint, axis=1) / panel.tasks_per_resp)


def random_responder_rlh(
    fit: LCFit, panel: Panel, n_sim: int, rng: np.random.Generator
) -> np.ndarray:
    """RLH of simulated random responders who answer the same task sets as the panel.

    Simulated responder i answers the tasks of respondent i mod R and picks uniformly among all
    options on screen, the none option included.
    """
    n_alts = panel.x.shape[1]
    n = panel.tasks_per_resp
    rows = np.arange(n_sim) % panel.n_resp
    tasks = (rows[:, None] * n + np.arange(n)).ravel()
    simulated = Panel(
        x=panel.x[tasks],
        y=rng.integers(n_alts, size=len(tasks)),
        resp=np.repeat(np.arange(n_sim), n),
        ids=np.arange(n_sim),
        tasks_per_resp=n,
    )
    return mixture_rlh(fit, simulated)


def straight_liners(panel: Panel) -> np.ndarray:
    """Respondents who gave the same answer position in every task.

    A random responder does that with probability n_options ** (1 - tasks), about 6e-8 here, and
    RLH cannot see it: an always-first-plan answer sits inside the genuine RLH range.
    """
    answers = panel.y.reshape(panel.n_resp, panel.tasks_per_resp)
    return (answers == answers[:, :1]).all(axis=1)


@dataclass
class ScreenResult:
    rlh: np.ndarray
    threshold: float
    flagged: np.ndarray
    null_rlh: np.ndarray
    first_fit: LCFit
    refit: LCFit
    clean_panel: Panel
    straight: np.ndarray

    @property
    def n_flagged(self) -> int:
        return int(self.flagged.sum())


def screen(
    panel: Panel,
    price_index: int,
    n_classes: int = 2,
    seed: int = 3,
    n_sim: int = 2000,
    quantile: float = 0.80,
    n_starts: int = 10,
) -> ScreenResult:
    """Flag low-RLH and straight-lining respondents, drop them, refit once.

    The RLH threshold is a quantile of the random-responder null. The quantile sets the power
    against random clickers (a fraction `quantile` of them fall at or below it) and the false-flag
    rate on genuine respondents, whose RLH distribution overlaps the null at 12 tasks: on the
    seeded survey the 95th percentile flags about 10% of genuine respondents, the 80th about 2%.
    """
    rng = np.random.default_rng(seed)
    first = fit_latent_class(panel, n_classes, price_index, n_starts=n_starts)
    rlh = mixture_rlh(first, panel)
    null = random_responder_rlh(first, panel, n_sim, rng)
    threshold = float(np.quantile(null, quantile))
    straight = straight_liners(panel)
    flagged = (rlh <= threshold) | straight
    clean = panel.subset(np.flatnonzero(~flagged))
    refit = fit_latent_class(clean, n_classes, price_index, n_starts=n_starts)
    return ScreenResult(rlh, threshold, flagged, null, first, refit, clean, straight)
