import numpy as np
import pytest

from levelworth.attributes import load_plans
from levelworth.market import iia_check, parse_grid, plan_matrix, price_scan, shares
from levelworth.simulate import true_classes
from tests.conftest import ROOT


@pytest.fixture(scope="module")
def plans(spec):
    return load_plans(ROOT / "config" / "market.yaml", spec)


@pytest.fixture(scope="module")
def truth_model(spec):
    classes = true_classes(spec)
    return np.array([c.beta for c in classes]), np.array([c.share for c in classes])


def test_shares_sum_to_one_for_every_model(spec, plans, best_fit, pooled):
    x = plan_matrix(spec, plans)
    for betas, weights in (
        (best_fit.beta, best_fit.pi),
        (pooled.beta[None, :], np.ones(1)),
    ):
        result = shares(spec, x, betas, weights)
        assert len(result) == 4
        assert result.sum() == pytest.approx(1.0, abs=1e-12)
        assert (result > 0).all()


def test_pooled_model_satisfies_iia_exactly(spec, plans, pooled):
    check = iia_check(spec, plans, pooled.beta[None, :], np.ones(1))
    assert check["ratio_after"] == pytest.approx(check["ratio_before"], rel=1e-12)
    assert check["shares_after"].sum() == pytest.approx(1.0, abs=1e-12)


def test_class_model_breaks_iia(spec, plans, best_fit):
    check = iia_check(spec, plans, best_fit.beta, best_fit.pi)
    assert abs(check["relative_change"]) > 0.01


def test_hand_computed_two_plan_share(spec):
    plans = [
        (
            "A",
            dict(speed="300 Mbps", price=45, contract="none", router="included", installation="$0"),
        ),
        (
            "B",
            dict(speed="300 Mbps", price=45, contract="none", router="included", installation="$0"),
        ),
    ]
    beta = np.zeros(spec.n_params)
    beta[spec.none_index] = np.log(2.0)
    result = shares(spec, plan_matrix(spec, plans), beta[None, :], np.ones(1))
    assert result == pytest.approx([0.25, 0.25, 0.5])


def test_price_scan_is_close_to_the_optimum_of_the_true_parameters(
    spec, plans, best_fit, truth_model
):
    grid = parse_grid("50:110:5")
    _, estimated = price_scan(spec, plans, "Gigabit", grid, best_fit.beta, best_fit.pi)
    _, optimum = price_scan(spec, plans, "Gigabit", grid, *truth_model)
    assert abs(estimated.price - optimum.price) <= 10


def test_price_scan_is_deterministic_and_revenue_is_share_times_price(spec, plans, best_fit):
    grid = parse_grid("50:110:5")
    first, best = price_scan(spec, plans, "Gigabit", grid, best_fit.beta, best_fit.pi)
    second, again = price_scan(spec, plans, "Gigabit", grid, best_fit.beta, best_fit.pi)
    assert first == second and best == again
    assert all(r.revenue == pytest.approx(r.share * r.price) for r in first)
    assert best.revenue == max(r.revenue for r in first)
    assert [r.share for r in first] == sorted((r.share for r in first), reverse=True)


def test_price_scan_rejects_an_unknown_plan(spec, plans, pooled):
    with pytest.raises(ValueError, match="unknown plan"):
        price_scan(spec, plans, "Nope", parse_grid("50:60:5"), pooled.beta[None, :], np.ones(1))


def test_parse_grid():
    assert parse_grid("50:110:5").tolist() == list(range(50, 115, 5))
    with pytest.raises(ValueError):
        parse_grid("110:50:5")
    with pytest.raises(ValueError):
        parse_grid("50-110")
