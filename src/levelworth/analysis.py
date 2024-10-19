"""Steps shared by the CLI and the report: screening and class estimation with an on-disk cache."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .attributes import Spec
from .latentclass import (
    LCFit,
    best_by_bic,
    e_step,
    select_classes,
)
from .panel import Panel, load_clean_panel, load_panel, load_screen
from .screen import ScreenResult, screen

SCREEN_FILE = "screen.json"
SCREEN_QUANTILE = 0.80
CLASSES_FILE = "classes.json"
MEMBERSHIP_FILE = "class_membership.csv"
# Files derived from the responses; they go stale when the responses or the design are rewritten.
FROM_RESPONSES = (SCREEN_FILE, CLASSES_FILE, MEMBERSHIP_FILE)
FROM_DESIGN = ("respondents.csv", "choices.csv", "truth.json", *FROM_RESPONSES)


def load_truth(data_dir: str | Path) -> dict | None:
    path = Path(data_dir) / "truth.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def run_screen(
    spec: Spec,
    data_dir: str | Path,
    n_classes: int = 2,
    seed: int = 3,
    n_sim: int = 2000,
    quantile: float = SCREEN_QUANTILE,
) -> ScreenResult:
    """Screen the full panel, write screen.json and drop any class fit made on other data."""
    data_dir = Path(data_dir)
    panel, _ = load_panel(data_dir, spec)
    result = screen(
        panel, spec.price_index, n_classes=n_classes, seed=seed, n_sim=n_sim, quantile=quantile
    )
    payload = {
        "threshold": result.threshold,
        "quantile": quantile,
        "n_straight": int(result.straight.sum()),
        "n_simulated": n_sim,
        "seed": seed,
        "classes": n_classes,
        "n_respondents": panel.n_resp,
        "flagged": [int(i) for i in panel.ids[result.flagged]],
        "rlh": {str(int(i)): float(v) for i, v in zip(panel.ids, result.rlh, strict=True)},
    }
    (data_dir / SCREEN_FILE).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    cache = data_dir / CLASSES_FILE
    if cache.exists():
        cache.unlink()
    return result


@dataclass
class ClassSelection:
    fits: list[LCFit]
    best: LCFit


def lc_from_params(panel: Panel, beta: np.ndarray, pi: np.ndarray, price_index: int) -> LCFit:
    posterior, ll = e_step(beta, pi, panel)
    return LCFit(len(pi), beta, pi, ll, posterior, [ll], 0, panel.n_resp, len(panel.y), price_index)


def run_classes(
    spec: Spec, data_dir: str | Path, max_classes: int = 4, n_starts: int = 10, seed: int = 4
) -> tuple[Panel, ClassSelection]:
    """Fit 1..max_classes on the screened panel, pick the BIC minimum and cache it."""
    data_dir = Path(data_dir)
    panel, _ = load_clean_panel(data_dir, spec)
    fits = select_classes(panel, spec.price_index, max_classes, n_starts, seed)
    best = best_by_bic(fits)
    table = [
        {
            "classes": f.n_classes,
            "log_likelihood": f.log_likelihood,
            "parameters": f.n_params,
            "bic": f.bic,
            "caic": f.caic,
            "iterations": f.iterations,
        }
        for f in fits
    ]
    payload = {
        "table": table,
        "best": {"classes": best.n_classes, "beta": best.beta.tolist(), "pi": best.pi.tolist()},
    }
    (data_dir / CLASSES_FILE).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    pd.DataFrame(
        best.posterior, index=panel.ids, columns=[f"class_{k + 1}" for k in range(best.n_classes)]
    ).rename_axis("respondent").round(6).to_csv(data_dir / MEMBERSHIP_FILE)
    return panel, ClassSelection(fits, best)


def best_classes(spec: Spec, data_dir: str | Path) -> tuple[Panel, LCFit, list[dict]]:
    """The cached best class model, or a fresh fit when no cache exists."""
    data_dir = Path(data_dir)
    path = data_dir / CLASSES_FILE
    if not path.exists():
        panel, selection = run_classes(spec, data_dir)
        payload = json.loads(path.read_text(encoding="utf-8"))
        return panel, selection.best, payload["table"]
    payload = json.loads(path.read_text(encoding="utf-8"))
    panel, _ = load_clean_panel(data_dir, spec)
    best = payload["best"]
    lc = lc_from_params(panel, np.array(best["beta"]), np.array(best["pi"]), spec.price_index)
    return panel, lc, payload["table"]


def load_screen_summary(data_dir: str | Path) -> str:
    """One-line description of the screening applied to the panel, for command output."""
    info = load_screen(data_dir)
    if info is None:
        return " (no screening applied)"
    return f" after removing {len(info['flagged'])} flagged respondents"
