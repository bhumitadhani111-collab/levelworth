"""Level-balanced choice design with a D-error swap search under dominance constraints."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from .attributes import Spec


def task_ok(spec: Spec, task: np.ndarray) -> bool:
    """True if a task (J, A) has no duplicate alternatives and no dominated alternative."""
    return violations(spec, task) == 0


def violations(spec: Spec, task: np.ndarray) -> int:
    """Number of duplicate pairs plus number of ordered (dominator, dominated) pairs."""
    scores = spec.dominance_scores(task)
    count = 0
    n_alts = task.shape[0]
    for i in range(n_alts):
        for j in range(n_alts):
            if i == j:
                continue
            if i < j and np.array_equal(task[i], task[j]):
                count += 1
            if np.all(scores[i] >= scores[j]) and np.any(scores[i] > scores[j]):
                count += 1
    return count


def _balanced_block(spec: Spec, rng: np.random.Generator, n_tasks: int, n_alts: int) -> np.ndarray:
    """One block (T, J, A) in which every level of every attribute is used equally often."""
    slots = n_tasks * n_alts
    block = np.zeros((n_tasks, n_alts, spec.n_attributes), dtype=int)
    for a, attr in enumerate(spec.attributes):
        column = np.resize(np.arange(attr.n_levels), slots)
        rng.shuffle(column)
        block[:, :, a] = column.reshape(n_tasks, n_alts)
    return block


def _repair_block(spec: Spec, rng: np.random.Generator, block: np.ndarray, max_sweeps: int) -> None:
    """Swap levels between slots of the same block until no task breaks a constraint."""
    n_tasks, n_alts, n_attr = block.shape
    for _ in range(max_sweeps):
        bad = [t for t in range(n_tasks) if violations(spec, block[t]) > 0]
        if not bad:
            return
        for t in bad:
            for _ in range(50):
                if violations(spec, block[t]) == 0:
                    break
                other = int(rng.integers(n_tasks))
                a = int(rng.integers(n_attr))
                j1, j2 = (int(v) for v in rng.integers(n_alts, size=2))
                before = violations(spec, block[t]) + (
                    violations(spec, block[other]) if other != t else 0
                )
                block[t, j1, a], block[other, j2, a] = block[other, j2, a], block[t, j1, a]
                after = violations(spec, block[t]) + (
                    violations(spec, block[other]) if other != t else 0
                )
                if after > before:
                    block[t, j1, a], block[other, j2, a] = block[other, j2, a], block[t, j1, a]
    raise RuntimeError("could not build a design that satisfies the constraints")


def random_design(
    spec: Spec, rng: np.random.Generator, n_blocks: int, n_tasks: int, n_alts: int
) -> np.ndarray:
    """Random level-balanced design (B, T, J, A) with no duplicate or dominated alternatives."""
    blocks = []
    for _ in range(n_blocks):
        block = _balanced_block(spec, rng, n_tasks, n_alts)
        _repair_block(spec, rng, block, max_sweeps=200)
        blocks.append(block)
    return np.stack(blocks)


def task_information(x_task: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """MNL Fisher information of one task. x_task: (J, K), none row included."""
    v = x_task @ beta
    p = np.exp(v - logsumexp(v))
    centred = x_task - p @ x_task
    return (centred * p[:, None]).T @ centred


def design_information(spec: Spec, levels: np.ndarray, beta: np.ndarray) -> np.ndarray:
    x = spec.with_none(spec.encode(levels))
    total = np.zeros((spec.n_params, spec.n_params))
    for b in range(x.shape[0]):
        for t in range(x.shape[1]):
            total += task_information(x[b, t], beta)
    return total


def d_error_from_information(info: np.ndarray) -> float:
    """D-error = det(I)^(-1/K), with I the information summed over every task in the design."""
    sign, logdet = np.linalg.slogdet(info)
    if sign <= 0:
        return float("inf")
    return float(np.exp(-logdet / info.shape[0]))


def d_error(spec: Spec, levels: np.ndarray, beta: np.ndarray | None = None) -> float:
    beta = spec.prior if beta is None else beta
    return d_error_from_information(design_information(spec, levels, beta))


@dataclass
class SearchResult:
    levels: np.ndarray
    d_error: float
    initial_d_error: float
    accepted: int
    rejected_constraint: int
    iterations: int


def swap_search(
    spec: Spec,
    levels: np.ndarray,
    rng: np.random.Generator,
    iterations: int = 12000,
    beta: np.ndarray | None = None,
) -> SearchResult:
    """Exchange one attribute's levels between two alternatives of a block when D-error drops.

    A swap inside a block keeps every level's frequency in that block unchanged. Swaps that
    create a duplicate or dominated alternative are rejected.
    """
    beta = spec.prior if beta is None else beta
    levels = levels.copy()
    n_blocks, n_tasks, n_alts, n_attr = levels.shape
    x = spec.with_none(spec.encode(levels))
    info = np.zeros((spec.n_params, spec.n_params))
    task_info = np.zeros((n_blocks, n_tasks, spec.n_params, spec.n_params))
    for b in range(n_blocks):
        for t in range(n_tasks):
            task_info[b, t] = task_information(x[b, t], beta)
            info += task_info[b, t]
    current = d_error_from_information(info)
    initial = current
    accepted = rejected = 0
    for _ in range(iterations):
        b = int(rng.integers(n_blocks))
        a = int(rng.integers(n_attr))
        t1, t2 = (int(v) for v in rng.integers(n_tasks, size=2))
        j1, j2 = (int(v) for v in rng.integers(n_alts, size=2))
        if levels[b, t1, j1, a] == levels[b, t2, j2, a]:
            continue
        levels[b, t1, j1, a], levels[b, t2, j2, a] = levels[b, t2, j2, a], levels[b, t1, j1, a]
        touched = {t1, t2}
        if not all(task_ok(spec, levels[b, t]) for t in touched):
            levels[b, t1, j1, a], levels[b, t2, j2, a] = levels[b, t2, j2, a], levels[b, t1, j1, a]
            rejected += 1
            continue
        new_x = {t: spec.with_none(spec.encode(levels[b, t])) for t in touched}
        new_info = {t: task_information(new_x[t], beta) for t in touched}
        candidate = info.copy()
        for t in touched:
            candidate += new_info[t] - task_info[b, t]
        value = d_error_from_information(candidate)
        if value < current - 1e-12:
            info, current = candidate, value
            for t in touched:
                task_info[b, t] = new_info[t]
            accepted += 1
        else:
            levels[b, t1, j1, a], levels[b, t2, j2, a] = levels[b, t2, j2, a], levels[b, t1, j1, a]
    return SearchResult(levels, current, initial, accepted, rejected, iterations)


def level_frequencies(spec: Spec, levels: np.ndarray) -> list[dict]:
    """Counts of each level per block (min and max across blocks) and overall."""
    rows = []
    n_blocks = levels.shape[0]
    for a, attr in enumerate(spec.attributes):
        for i in range(attr.n_levels):
            per_block = [int((levels[b, :, :, a] == i).sum()) for b in range(n_blocks)]
            rows.append(
                {
                    "attribute": attr.name,
                    "level": attr.label(i),
                    "total": int(sum(per_block)),
                    "min_per_block": min(per_block),
                    "max_per_block": max(per_block),
                }
            )
    return rows


def is_balanced(spec: Spec, levels: np.ndarray) -> bool:
    """Every level appears equally often in each block, plus or minus one."""
    for b in range(levels.shape[0]):
        for a, attr in enumerate(spec.attributes):
            counts = [int((levels[b, :, :, a] == i).sum()) for i in range(attr.n_levels)]
            if max(counts) - min(counts) > 1:
                return False
    return True


@dataclass
class DesignReport:
    levels: np.ndarray
    d_error: float
    random_d_errors: list[float]
    search: SearchResult

    @property
    def random_best(self) -> float:
        return min(self.random_d_errors)

    @property
    def random_mean(self) -> float:
        return float(np.mean(self.random_d_errors))


def build_design(
    spec: Spec,
    n_tasks: int,
    n_blocks: int,
    n_alts: int,
    seed: int,
    iterations: int = 20000,
    n_random: int = 20,
) -> DesignReport:
    """Search a design and compare it with `n_random` random designs under the same constraints."""
    rng = np.random.default_rng(seed)
    start = random_design(spec, rng, n_blocks, n_tasks, n_alts)
    result = swap_search(spec, start, rng, iterations)
    random_errors = [
        d_error(spec, random_design(spec, rng, n_blocks, n_tasks, n_alts)) for _ in range(n_random)
    ]
    return DesignReport(result.levels, result.d_error, random_errors, result)
