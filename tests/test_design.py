import numpy as np
import pytest

from levelworth.design import (
    build_design,
    d_error,
    is_balanced,
    level_frequencies,
    random_design,
    swap_search,
    task_ok,
    violations,
)


def test_no_task_has_a_duplicate_or_dominated_alternative(spec, design_report):
    levels = design_report.levels
    assert levels.shape == (10, 12, 3, 5)
    assert all(task_ok(spec, levels[b, t]) for b in range(10) for t in range(12))


def test_every_level_is_balanced_within_each_block(spec, design_report):
    assert is_balanced(spec, design_report.levels)
    for row in level_frequencies(spec, design_report.levels):
        assert row["max_per_block"] - row["min_per_block"] <= 1


def test_d_error_beats_every_random_constrained_design(design_report):
    assert len(design_report.random_d_errors) == 20
    assert design_report.d_error < design_report.random_best
    assert design_report.d_error <= 0.9 * design_report.random_mean


def test_reported_d_error_matches_a_fresh_computation(spec, design_report):
    assert d_error(spec, design_report.levels) == pytest.approx(design_report.d_error, rel=1e-9)


def test_violation_detection(spec):
    fine = np.array([[0, 0, 0, 0, 0], [2, 3, 1, 1, 1], [1, 1, 2, 0, 1]])
    duplicate = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [1, 1, 2, 0, 1]])
    # alternative 0 is faster, cheaper, includes the router and has no installation fee
    dominated = np.array([[2, 0, 1, 0, 0], [1, 1, 1, 1, 1], [0, 3, 2, 1, 1]])
    assert violations(spec, fine) == 0
    assert violations(spec, duplicate) >= 1
    assert violations(spec, dominated) >= 1
    # differing only in contract length does not make one alternative dominate
    contract_only = np.array([[1, 1, 0, 0, 0], [1, 1, 2, 0, 0], [2, 3, 1, 1, 1]])
    assert violations(spec, contract_only) == 0


def test_swap_search_keeps_balance_and_constraints(spec):
    rng = np.random.default_rng(3)
    start = random_design(spec, rng, 3, 12, 3)
    result = swap_search(spec, start, rng, iterations=1500)
    assert result.d_error < result.initial_d_error
    assert is_balanced(spec, result.levels)
    assert all(task_ok(spec, result.levels[b, t]) for b in range(3) for t in range(12))
    # a swap exchanges levels, so the level counts of every block are untouched
    for a in range(5):
        assert np.array_equal(
            np.sort(start[..., a].reshape(3, -1), axis=1),
            np.sort(result.levels[..., a].reshape(3, -1), axis=1),
        )


def test_search_is_deterministic_for_a_seed(spec):
    first = build_design(spec, 6, 2, 3, seed=7, iterations=300, n_random=2)
    second = build_design(spec, 6, 2, 3, seed=7, iterations=300, n_random=2)
    assert np.array_equal(first.levels, second.levels)
    assert first.random_d_errors == second.random_d_errors


def test_random_designs_are_balanced_and_valid(spec):
    levels = random_design(spec, np.random.default_rng(9), 4, 12, 3)
    assert is_balanced(spec, levels)
    assert all(task_ok(spec, levels[b, t]) for b in range(4) for t in range(12))
