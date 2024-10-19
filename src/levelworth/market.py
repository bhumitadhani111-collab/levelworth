"""Share-of-preference simulator with a none option and a revenue-maximising price scan."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .attributes import Spec


def plan_matrix(spec: Spec, plans: list[tuple[str, dict]]) -> np.ndarray:
    return np.array([spec.encode_plan(plan) for _, plan in plans])


def shares(spec: Spec, plan_x: np.ndarray, betas: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Expected choice shares of the plans and, last, of "none".

    Each class applies a logit over the plans and the none option; shares are averaged with the
    class weights. With one class this is the pooled logit.
    """
    x = spec.with_none(plan_x)
    v = x @ np.atleast_2d(betas).T  # (J+1, M)
    e = np.exp(v - v.max(axis=0, keepdims=True))
    p = e / e.sum(axis=0, keepdims=True)
    return p @ np.asarray(weights, dtype=float)


def parse_grid(text: str) -> np.ndarray:
    """'50:110:5' -> 50, 55, ..., 110 (end inclusive)."""
    try:
        start, stop, step = (float(part) for part in text.split(":"))
    except ValueError:
        raise ValueError(f"grid must look like START:STOP:STEP, got {text!r}") from None
    if step <= 0 or stop < start:
        raise ValueError(f"grid {text!r} must have STOP >= START and STEP > 0")
    count = int(np.floor((stop - start) / step + 1e-9)) + 1
    return start + step * np.arange(count)


@dataclass(frozen=True)
class ScanRow:
    price: float
    share: float
    revenue: float


def price_scan(
    spec: Spec,
    plans: list[tuple[str, dict]],
    target: str,
    grid: np.ndarray,
    betas: np.ndarray,
    weights: np.ndarray,
) -> tuple[list[ScanRow], ScanRow]:
    """Scan the price of one plan; revenue is share x price per surveyed household."""
    names = [name for name, _ in plans]
    if target not in names:
        raise ValueError(f"unknown plan {target!r}; plans: {names}")
    idx = names.index(target)
    price_col = spec.price_index
    base = plan_matrix(spec, plans)
    unit = spec.attributes[spec.price_attribute].unit
    first = float(spec.attributes[spec.price_attribute].levels[0])
    rows = []
    for price in grid:
        x = base.copy()
        x[idx, price_col] = (price - first) / unit
        share = float(shares(spec, x, betas, weights)[idx])
        rows.append(ScanRow(float(price), share, share * float(price)))
    best = max(rows, key=lambda r: (r.revenue, -r.price))
    return rows, best


def iia_check(
    spec: Spec, plans: list[tuple[str, dict]], betas: np.ndarray, weights: np.ndarray
) -> dict:
    """Add an exact copy of the first plan; report plan 2 / plan 3 share ratio before and after."""
    if len(plans) < 3:
        raise ValueError("the IIA check needs at least three plans")
    x = plan_matrix(spec, plans)
    before = shares(spec, x, betas, weights)
    after = shares(spec, np.vstack([x, x[0]]), betas, weights)
    ratio_before = float(before[1] / before[2])
    ratio_after = float(after[1] / after[2])
    return {
        "ratio_before": ratio_before,
        "ratio_after": ratio_after,
        "relative_change": ratio_after / ratio_before - 1.0,
        "shares_before": before,
        "shares_after": after,
    }
