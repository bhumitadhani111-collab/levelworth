"""Willingness to pay: delta-method standard errors checked against a respondent bootstrap."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .attributes import Spec
from .latentclass import LCFit, class_covariances, refit_from
from .mnl import MNLFit, fit_mnl
from .panel import Panel

Z95 = 1.959963984540054


@dataclass(frozen=True)
class WTPRow:
    group: str
    attribute: str
    level: str
    estimate: float
    se_delta: float
    se_boot: float
    ci_low: float
    ci_high: float


def wtp_levels(spec: Spec) -> list[tuple[str, str, int]]:
    """(attribute, level label, column) for every dummy-coded level."""
    out = []
    for a, attr in enumerate(spec.attributes):
        if attr.coding == "dummy":
            for col, level in spec.columns[a]:
                out.append((attr.name, attr.label(level), col))
    return out


def wtp_values(spec: Spec, beta: np.ndarray) -> np.ndarray:
    """-beta_level / beta_price x unit for each level, in dollars per month."""
    unit = spec.attributes[spec.price_attribute].unit
    cols = [col for _, _, col in wtp_levels(spec)]
    return -beta[cols] / beta[spec.price_index] * unit


def delta_method_se(spec: Spec, beta: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Standard errors of the WTP values from the delta method.

    d(-b_l / b_p x u) / d b_l = -u / b_p and d / d b_p = u b_l / b_p^2.
    """
    unit = spec.attributes[spec.price_attribute].unit
    p = spec.price_index
    out = []
    for _, _, col in wtp_levels(spec):
        grad = np.zeros(len(beta))
        grad[col] = -unit / beta[p]
        grad[p] = unit * beta[col] / beta[p] ** 2
        out.append(float(np.sqrt(grad @ cov @ grad)))
    return np.array(out)


def bootstrap_pooled(spec: Spec, panel: Panel, fit: MNLFit, n_boot: int, seed: int) -> np.ndarray:
    """Respondent bootstrap of the pooled MNL WTP values, shape (B, L)."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        rows = rng.integers(panel.n_resp, size=panel.n_resp)
        sub = panel.subset(rows)
        refit = fit_mnl(sub.x, sub.y, beta0=fit.beta)
        draws.append(wtp_values(spec, refit.beta))
    return np.array(draws)


def bootstrap_classes(spec: Spec, panel: Panel, lc: LCFit, n_boot: int, seed: int) -> np.ndarray:
    """Respondent bootstrap of per-class WTP values, shape (B, K, L); EM restarts from the fit."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        rows = rng.integers(panel.n_resp, size=panel.n_resp)
        refit = refit_from(panel.subset(rows), lc)
        draws.append([wtp_values(spec, b) for b in refit.beta])
    return np.array(draws)


def _rows(
    spec: Spec, group: str, beta: np.ndarray, cov: np.ndarray, boot: np.ndarray
) -> list[WTPRow]:
    est = wtp_values(spec, beta)
    se = delta_method_se(spec, beta, cov)
    se_boot = boot.std(axis=0, ddof=1)
    rows = []
    for i, (attribute, level, _) in enumerate(wtp_levels(spec)):
        rows.append(
            WTPRow(
                group,
                attribute,
                level,
                float(est[i]),
                float(se[i]),
                float(se_boot[i]),
                float(est[i] - Z95 * se[i]),
                float(est[i] + Z95 * se[i]),
            )  # fmt: skip
        )
    return rows


def wtp_table(
    spec: Spec,
    panel: Panel,
    pooled: MNLFit,
    lc: LCFit | None,
    n_boot: int = 200,
    seed: int = 5,
) -> list[WTPRow]:
    """WTP per level for the pooled model and for each latent class."""
    rows = _rows(
        spec, "pooled", pooled.beta, pooled.cov, bootstrap_pooled(spec, panel, pooled, n_boot, seed)
    )
    if lc is not None and lc.n_classes > 1:
        covs = class_covariances(lc, panel)
        boot = bootstrap_classes(spec, panel, lc, n_boot, seed + 1)
        for k in range(lc.n_classes):
            rows += _rows(spec, class_name(lc, k), lc.beta[k], covs[k], boot[:, k, :])
    return rows


def class_name(lc: LCFit, k: int) -> str:
    return f"class {k + 1} ({lc.pi[k]:.0%})"
