import numpy as np
import pytest

from levelworth.simulate import SPEED_SHARE, simulate_survey, true_classes, true_wtp


def test_panel_shape_and_blocks(survey, design_report):
    resp = survey.respondents
    assert len(resp) == 630
    assert len(survey.choices) == 630 * 12
    assert (survey.choices.groupby("respondent").size() == 12).all()
    assert (resp["block"].value_counts() == 63).all()
    assert set(survey.choices["choice"]) <= {0, 1, 2, 3}


def test_planted_composition(survey):
    resp = survey.respondents
    assert resp["behaviour"].value_counts().to_dict() == {
        "genuine": 600,
        "random": 20,
        "first_plan": 10,
    }
    genuine = resp[resp["behaviour"] == "genuine"]
    assert (genuine["segment"] == "speed seekers").sum() == round(SPEED_SHARE * 600)
    assert len(survey.truth["inattentive_ids"]) == 30


def test_first_plan_respondents_always_choose_the_first_plan(survey):
    ids = survey.truth["first_plan_ids"]
    picks = survey.choices[survey.choices["respondent"].isin(ids)]
    assert (picks["choice"] == 0).all()


def test_none_is_chosen_in_ten_to_twenty_percent_of_genuine_tasks(survey):
    genuine = survey.respondents.loc[survey.respondents["behaviour"] == "genuine", "respondent"]
    picks = survey.choices[survey.choices["respondent"].isin(genuine)]
    assert 0.10 <= (picks["choice"] == 3).mean() <= 0.20


def test_true_wtp_matches_the_spec(spec):
    speed, value = (c.beta for c in true_classes(spec))
    assert true_wtp(spec, speed, "speed", "1 Gbps") == pytest.approx(34.2857, abs=1e-3)
    assert true_wtp(spec, value, "speed", "1 Gbps") == pytest.approx(5.5556, abs=1e-3)


def test_simulation_is_deterministic(spec, design_report):
    a = simulate_survey(spec, design_report.levels, seed=5, n=60, inattentive=6)
    b = simulate_survey(spec, design_report.levels, seed=5, n=60, inattentive=6)
    c = simulate_survey(spec, design_report.levels, seed=6, n=60, inattentive=6)
    assert a.choices.equals(b.choices)
    assert not a.choices.equals(c.choices)


def test_single_class_panel_has_no_inattentive_respondents(spec, design_report):
    survey = simulate_survey(spec, design_report.levels, seed=1, n=100, n_classes=1)
    assert (survey.respondents["behaviour"] == "genuine").all()
    assert survey.truth["classes"][0]["wtp_1gbps"] == pytest.approx(5.5556, abs=1e-3)


def test_utilities_use_gumbel_errors_so_probabilities_match_frequencies(spec, design_report):
    # one fixed task, many genuine value-seeker draws: empirical shares follow the logit
    from levelworth.mnl import choice_probabilities

    levels = np.repeat(design_report.levels[:1, :1], 1, axis=0)
    survey = simulate_survey(spec, levels, seed=3, n=4000, n_classes=1)
    x = spec.with_none(spec.encode(levels))[0]
    expected = choice_probabilities(true_classes(spec, 1)[0].beta, x[:1])[0]
    first_task = survey.choices[survey.choices["task"] == 0]["choice"]
    observed = np.bincount(first_task, minlength=4) / len(first_task)
    assert observed == pytest.approx(expected, abs=0.03)
