import copy

import numpy as np
import pytest
import yaml

from levelworth.attributes import SpecError, load_plans, load_spec, parse_spec
from tests.conftest import ROOT


def raw_config():
    with open(ROOT / "config" / "broadband.yaml", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_parameters_use_first_level_as_base(spec):
    assert spec.param_names == (
        "speed[1 Gbps]",
        "speed[2 Gbps]",
        "price",
        "contract[12 months]",
        "contract[24 months]",
        "router[rented $10/month]",
        "installation[$99]",
        "none",
    )
    assert spec.n_params == 8


def test_dummy_and_linear_coding(spec):
    # speed 2 Gbps, price $75, contract 12 months, router rented, installation $0
    row = spec.encode(np.array([2, 2, 1, 1, 0]))
    assert row.tolist() == [0, 1, 3.0, 1, 0, 1, 0, 0]
    base = spec.encode(np.array([0, 0, 0, 0, 0]))
    assert not base.any()


def test_none_alternative_is_the_unit_vector_on_its_constant(spec):
    plans = spec.encode(np.zeros((3, 5), dtype=int))
    full = spec.with_none(plans)
    assert full.shape == (4, 8)
    assert full[3].tolist() == [0, 0, 0, 0, 0, 0, 0, 1]


def test_dominance_scores_follow_preference_direction(spec):
    scores = spec.dominance_scores(np.array([[2, 0, 1, 0, 0], [0, 3, 1, 1, 1]]))
    # speed up, price down, router and installation down are better; contract is ignored
    assert scores.tolist() == [[2, 0, 0, 0], [0, -3, -1, -1]]


def test_encode_plan_accepts_any_price(spec):
    row = spec.encode_plan(
        {
            "speed": "1 Gbps",
            "price": 105,
            "contract": "none",
            "router": "included",
            "installation": "$99",
        }
    )
    assert row[spec.price_index] == pytest.approx(6.0)
    assert row[spec.param_index("installation[$99]")] == 1.0


def test_beta_vector_rejects_unknown_level(spec):
    with pytest.raises(SpecError):
        spec.beta_vector({"speed": {"5 Gbps": 1.0}}, none=0.0)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda c: c["prior"].pop("none"), "prior is missing"),
        (lambda c: c["attributes"][0].update(levels=["300 Mbps", "300 Mbps"]), "duplicate"),
        (lambda c: c["attributes"][1].update(levels=[45, "sixty"]), "numeric"),
        (lambda c: c["attributes"][1].update(levels=[90, 45]), "ascending"),
        (lambda c: c["attributes"][0].update(coding="effects"), "coding"),
        (lambda c: c["attributes"][0].update(preference="up"), "preference"),
        (lambda c: c["attributes"].pop(1), "linear"),
        (lambda c: c["prior"].update(bogus=1.0), "unknown parameters"),
    ],
)
def test_invalid_specifications_are_rejected(mutate, message):
    config = copy.deepcopy(raw_config())
    mutate(config)
    with pytest.raises(SpecError, match=message):
        parse_spec(config)


def test_plans_are_validated_against_the_spec(spec, tmp_path):
    good = load_plans(ROOT / "config" / "market.yaml", spec)
    assert [name for name, _ in good] == ["Gigabit", "Essential", "Ultra"]
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "plans:\n  - {name: X, speed: 5 Gbps, price: 50, contract: none,"
        " router: included, installation: '$0'}\n"
    )
    with pytest.raises(SpecError, match="no level"):
        load_plans(bad, spec)


def test_load_spec_reads_the_shipped_config():
    assert load_spec(ROOT / "config" / "broadband.yaml").n_attributes == 5
