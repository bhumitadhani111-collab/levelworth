"""Seeded synthetic survey: two preference classes plus planted inattentive respondents."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .attributes import Spec

# Part-worths of the two planted classes. Price is per $10 above the lowest price level.
SPEED_SEEKERS = {
    "speed": {"1 Gbps": 1.2, "2 Gbps": 2.0},
    "price": -0.35,
    "contract": {"12 months": -0.2, "24 months": -0.5},
    "router": {"rented $10/month": -0.3},
    "installation": {"$99": -0.4},
}
VALUE_SEEKERS = {
    "speed": {"1 Gbps": 0.5, "2 Gbps": 0.6},
    "price": -0.90,
    "contract": {"12 months": -0.4, "24 months": -1.0},
    "router": {"rented $10/month": -0.8},
    "installation": {"$99": -0.9},
}
# The none constants are chosen so that "none" wins 10-20% of tasks (see the tests).
SPEED_NONE = -1.3
VALUE_NONE = -3.5
SPEED_SHARE = 0.35
N_RANDOM = 20
N_FIRST = 10


@dataclass(frozen=True)
class TrueClass:
    name: str
    share: float
    beta: np.ndarray


def true_classes(spec: Spec, n_classes: int = 2) -> list[TrueClass]:
    value = TrueClass("value seekers", 1.0, spec.beta_vector(VALUE_SEEKERS, VALUE_NONE))
    if n_classes == 1:
        return [value]
    if n_classes != 2:
        raise ValueError("n_classes must be 1 or 2")
    speed = TrueClass("speed seekers", SPEED_SHARE, spec.beta_vector(SPEED_SEEKERS, SPEED_NONE))
    return [speed, TrueClass("value seekers", 1.0 - SPEED_SHARE, value.beta)]


def true_wtp(spec: Spec, beta: np.ndarray, attribute: str, label: str) -> float:
    """Willingness to pay (dollars per month) for a level against the base level."""
    unit = spec.attributes[spec.price_attribute].unit
    col = spec.param_index(spec.dummy_param(attribute, label))
    return float(-beta[col] / beta[spec.price_index] * unit)


@dataclass
class Survey:
    respondents: pd.DataFrame
    choices: pd.DataFrame
    truth: dict


def simulate_survey(
    spec: Spec,
    design: np.ndarray,
    seed: int = 2,
    n: int = 630,
    n_classes: int = 2,
    inattentive: int | None = None,
) -> Survey:
    """Simulate respondents answering the design with Gumbel errors.

    Choice codes: 0..J-1 are the plans, J is "none". Inattentive respondents are either random
    clickers (uniform over every option) or always pick the first plan.
    """
    rng = np.random.default_rng(seed)
    classes = true_classes(spec, n_classes)
    if inattentive is None:
        inattentive = N_RANDOM + N_FIRST if n_classes == 2 else 0
    n_random = inattentive * N_RANDOM // (N_RANDOM + N_FIRST) if inattentive else 0
    n_first = inattentive - n_random
    n_genuine = n - inattentive
    if n_genuine <= 0:
        raise ValueError("n must exceed the number of inattentive respondents")
    n_blocks, n_tasks, n_alts, _ = design.shape
    coded = spec.with_none(spec.encode(design))

    counts = [int(round(c.share * n_genuine)) for c in classes]
    counts[-1] = n_genuine - sum(counts[:-1])
    segment = np.concatenate([np.full(c, k) for k, c in enumerate(counts)])
    behaviour = ["genuine"] * n_genuine + ["random"] * n_random + ["first_plan"] * n_first
    segment = np.concatenate([segment, np.full(inattentive, -1)])
    order = rng.permutation(n)
    segment = segment[order]
    behaviour = np.array(behaviour)[order]
    blocks = np.arange(n) % n_blocks
    rng.shuffle(blocks)

    rows, picks = [], []
    for r in range(n):
        for t in range(n_tasks):
            x = coded[blocks[r], t]
            if behaviour[r] == "genuine":
                utility = x @ classes[segment[r]].beta + rng.gumbel(size=n_alts + 1)
                choice = int(np.argmax(utility))
            elif behaviour[r] == "random":
                choice = int(rng.integers(n_alts + 1))
            else:
                choice = 0
            picks.append({"respondent": r + 1, "task": t, "choice": choice})
        rows.append(
            {
                "respondent": r + 1,
                "block": int(blocks[r]),
                "segment": "" if segment[r] < 0 else classes[segment[r]].name,
                "behaviour": str(behaviour[r]),
            }
        )
    respondents = pd.DataFrame(rows)
    choices = pd.DataFrame(picks)
    truth = {
        "n": n,
        "classes": [
            {
                "name": c.name,
                "share": float(c.share),
                "n": counts[k],
                "beta": {name: float(v) for name, v in zip(spec.param_names, c.beta, strict=True)},
                "wtp_1gbps": true_wtp(spec, c.beta, "speed", "1 Gbps"),
            }
            for k, c in enumerate(classes)
        ],
        "inattentive_ids": [int(i + 1) for i in range(n) if behaviour[i] != "genuine"],
        "random_ids": [int(i + 1) for i in range(n) if behaviour[i] == "random"],
        "first_plan_ids": [int(i + 1) for i in range(n) if behaviour[i] == "first_plan"],
    }
    return Survey(respondents, choices, truth)
