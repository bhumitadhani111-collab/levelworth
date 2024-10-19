"""Attribute specification: levels, coding, dominance directions and the none alternative."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

NONE_PARAM = "none"
CODINGS = ("dummy", "linear")
PREFERENCES = ("increasing", "decreasing")


class SpecError(ValueError):
    """Raised when an attribute or plan specification is invalid."""


@dataclass(frozen=True)
class Attribute:
    name: str
    levels: tuple
    coding: str
    unit: float = 1.0
    preference: str | None = None
    fmt: str = ""

    @property
    def n_levels(self) -> int:
        return len(self.levels)

    def label(self, index: int) -> str:
        value = self.levels[index]
        return self.fmt.format(value) if self.fmt else str(value)

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(self.label(i) for i in range(self.n_levels))


@dataclass(frozen=True)
class Spec:
    """Validated attribute specification with dummy/linear coding and a none constant."""

    attributes: tuple[Attribute, ...]
    prior: np.ndarray
    param_names: tuple[str, ...]
    columns: tuple[tuple[tuple[int, int | None], ...], ...]

    @property
    def n_params(self) -> int:
        return len(self.param_names)

    @property
    def n_attributes(self) -> int:
        return len(self.attributes)

    @property
    def none_index(self) -> int:
        return self.n_params - 1

    @property
    def price_index(self) -> int:
        for a, attr in enumerate(self.attributes):
            if attr.coding == "linear":
                return self.columns[a][0][0]
        raise SpecError("the specification has no linear (price) attribute")

    @property
    def price_attribute(self) -> int:
        for a, attr in enumerate(self.attributes):
            if attr.coding == "linear":
                return a
        raise SpecError("the specification has no linear (price) attribute")

    def attribute_index(self, name: str) -> int:
        for a, attr in enumerate(self.attributes):
            if attr.name == name:
                return a
        raise SpecError(f"unknown attribute {name!r}")

    def level_index(self, attribute: str, label: str) -> int:
        attr = self.attributes[self.attribute_index(attribute)]
        for i, text in enumerate(attr.labels):
            if text == str(label):
                return i
        raise SpecError(f"attribute {attribute!r} has no level {label!r}; levels: {attr.labels}")

    def param_index(self, name: str) -> int:
        try:
            return self.param_names.index(name)
        except ValueError:
            raise SpecError(f"unknown parameter {name!r}") from None

    def dummy_param(self, attribute: str, label: str) -> str:
        return f"{attribute}[{label}]"

    # ------------------------------------------------------------------ coding

    def encode(self, levels: np.ndarray) -> np.ndarray:
        """Code level indices of shape (..., A) into design rows of shape (..., K).

        The none column is zero; a none alternative is the unit vector on that column.
        """
        levels = np.asarray(levels)
        out = np.zeros(levels.shape[:-1] + (self.n_params,))
        for a, attr in enumerate(self.attributes):
            for col, level in self.columns[a]:
                if attr.coding == "dummy":
                    out[..., col] = levels[..., a] == level
                else:
                    values = np.asarray(attr.levels, dtype=float)
                    out[..., col] = (values[levels[..., a]] - values[0]) / attr.unit
        return out

    def none_row(self) -> np.ndarray:
        row = np.zeros(self.n_params)
        row[self.none_index] = 1.0
        return row

    def with_none(self, plans: np.ndarray) -> np.ndarray:
        """Append the none alternative to coded plans of shape (..., J, K)."""
        shape = plans.shape[:-2] + (1, self.n_params)
        return np.concatenate([plans, np.broadcast_to(self.none_row(), shape)], axis=-2)

    def encode_plan(self, plan: dict) -> np.ndarray:
        """Code one plan given as {attribute: level label}; price accepts any number."""
        row = np.zeros(self.n_params)
        for a, attr in enumerate(self.attributes):
            if attr.name not in plan:
                raise SpecError(f"plan is missing attribute {attr.name!r}")
            value = plan[attr.name]
            for col, level in self.columns[a]:
                if attr.coding == "dummy":
                    row[col] = float(self.level_index(attr.name, value) == level)
                else:
                    try:
                        number = float(value)
                    except (TypeError, ValueError):
                        raise SpecError(f"price for {attr.name!r} must be a number") from None
                    row[col] = (number - float(attr.levels[0])) / attr.unit
        return row

    def dominance_scores(self, levels: np.ndarray) -> np.ndarray:
        """Preference scores (higher is better) of the attributes that have a direction."""
        levels = np.asarray(levels)
        cols = []
        for a, attr in enumerate(self.attributes):
            if attr.preference == "increasing":
                cols.append(levels[..., a])
            elif attr.preference == "decreasing":
                cols.append(-levels[..., a])
        if not cols:
            return np.zeros(levels.shape[:-1] + (0,), dtype=int)
        return np.stack(cols, axis=-1)

    def beta_vector(self, coefficients: dict, none: float) -> np.ndarray:
        """Build a parameter vector from {attribute: {label: value}} (price: a number)."""
        beta = np.zeros(self.n_params)
        for name, value in coefficients.items():
            a = self.attribute_index(name)
            attr = self.attributes[a]
            if attr.coding == "linear":
                beta[self.columns[a][0][0]] = float(value)
            else:
                for label, coef in value.items():
                    beta[self.param_index(self.dummy_param(name, label))] = float(coef)
        beta[self.none_index] = none
        return beta


def _build_attribute(raw: dict) -> Attribute:
    for key in ("name", "levels", "coding"):
        if key not in raw:
            raise SpecError(f"attribute is missing {key!r}: {raw!r}")
    name = str(raw["name"])
    levels = raw["levels"]
    if not isinstance(levels, list) or len(levels) < 2:
        raise SpecError(f"attribute {name!r} needs at least two levels")
    if len({str(v) for v in levels}) != len(levels):
        raise SpecError(f"attribute {name!r} has duplicate levels")
    coding = raw["coding"]
    if coding not in CODINGS:
        raise SpecError(f"attribute {name!r}: coding must be one of {CODINGS}")
    unit = float(raw.get("unit", 1.0))
    if coding == "linear":
        if not all(isinstance(v, int | float) and not isinstance(v, bool) for v in levels):
            raise SpecError(f"attribute {name!r}: linear coding needs numeric levels")
        if unit <= 0:
            raise SpecError(f"attribute {name!r}: unit must be positive")
        levels = [float(v) for v in levels]
        if levels != sorted(levels):
            raise SpecError(f"attribute {name!r}: linear levels must be ascending")
    else:
        levels = [str(v) for v in levels]
    preference = raw.get("preference")
    if preference is not None and preference not in PREFERENCES:
        raise SpecError(f"attribute {name!r}: preference must be one of {PREFERENCES}")
    return Attribute(
        name=name,
        levels=tuple(levels),
        coding=coding,
        unit=unit,
        preference=preference,
        fmt=str(raw.get("format", "")),
    )


def parse_spec(raw: dict) -> Spec:
    if not isinstance(raw, dict) or "attributes" not in raw:
        raise SpecError("specification needs an 'attributes' list")
    attributes = tuple(_build_attribute(a) for a in raw["attributes"])
    names = [a.name for a in attributes]
    if len(set(names)) != len(names):
        raise SpecError("attribute names must be unique")
    if sum(a.coding == "linear" for a in attributes) != 1:
        raise SpecError("exactly one attribute must use linear coding (the price)")
    if not any(a.preference for a in attributes):
        raise SpecError("at least one attribute needs a preference direction")
    param_names: list[str] = []
    columns: list[tuple[tuple[int, int | None], ...]] = []
    for attr in attributes:
        cols = []
        if attr.coding == "dummy":
            for level in range(1, attr.n_levels):
                cols.append((len(param_names), level))
                param_names.append(f"{attr.name}[{attr.label(level)}]")
        else:
            cols.append((len(param_names), None))
            param_names.append(attr.name)
        columns.append(tuple(cols))
    param_names.append(NONE_PARAM)
    prior_raw = raw.get("prior") or {}
    prior = np.zeros(len(param_names))
    for i, pname in enumerate(param_names):
        if pname not in prior_raw:
            raise SpecError(f"prior is missing parameter {pname!r}")
        prior[i] = float(prior_raw[pname])
    extra = set(prior_raw) - set(param_names)
    if extra:
        raise SpecError(f"prior names unknown parameters: {sorted(extra)}")
    return Spec(attributes, prior, tuple(param_names), tuple(columns))


def load_spec(path: str | Path) -> Spec:
    with open(path, encoding="utf-8") as handle:
        return parse_spec(yaml.safe_load(handle))


def load_plans(path: str | Path, spec: Spec) -> list[tuple[str, dict]]:
    """Read market.yaml into [(name, {attribute: label})], validating every level."""
    with open(path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict) or not raw.get("plans"):
        raise SpecError("market file needs a non-empty 'plans' list")
    plans = []
    seen = set()
    for item in raw["plans"]:
        name = str(item.get("name", "")).strip()
        if not name or name in seen:
            raise SpecError(f"plan names must be present and unique: {name!r}")
        seen.add(name)
        plan = {}
        for attr in spec.attributes:
            if attr.name not in item:
                raise SpecError(f"plan {name!r} is missing {attr.name!r}")
            value = item[attr.name]
            if attr.coding == "dummy":
                spec.level_index(attr.name, value)
                plan[attr.name] = str(value)
            else:
                plan[attr.name] = float(value)
        plans.append((name, plan))
    return plans
