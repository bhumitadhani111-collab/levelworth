import numpy as np
import pytest

from levelworth.latentclass import fit_latent_class
from levelworth.mnl import task_log_probs
from levelworth.screen import mixture_rlh, random_responder_rlh, screen


def test_rlh_is_the_geometric_mean_probability_of_the_chosen_options(panel, spec):
    fit = fit_latent_class(panel, 1, spec.price_index)
    rlh = mixture_rlh(fit, panel)
    assert ((rlh > 0) & (rlh < 1)).all()
    log_probs = task_log_probs(fit.beta[0], panel.x, panel.y)
    assert rlh == pytest.approx(np.exp(panel.respondent_sum(log_probs) / panel.tasks_per_resp))
    assert np.log(rlh).sum() * panel.tasks_per_resp == pytest.approx(fit.log_likelihood)


def test_threshold_is_the_chosen_quantile_of_the_random_null(screened):
    assert screened.threshold == pytest.approx(np.quantile(screened.null_rlh, 0.80))
    assert len(screened.null_rlh) == 2000
    low = screened.rlh <= screened.threshold
    assert (screened.flagged == (low | screened.straight)).all()


def test_random_null_is_worse_than_attentive_respondents(screened, survey, panel):
    genuine = survey.respondents.set_index("respondent")["behaviour"].loc[panel.ids] == "genuine"
    assert screened.null_rlh.mean() < screened.rlh[genuine.to_numpy()].mean() - 0.05


def test_straight_liners_are_exactly_the_always_first_plan_respondents(screened, survey, panel):
    straight = {int(i) for i in panel.ids[screened.straight]}
    assert straight == set(survey.truth["first_plan_ids"])


def test_screen_finds_most_inattentive_respondents_and_few_genuine_ones(screened, survey, panel):
    planted = set(survey.truth["inattentive_ids"])
    flagged = {int(i) for i in panel.ids[screened.flagged]}
    random_ids = set(survey.truth["random_ids"])
    # Random clickers who happen to answer like a genuine respondent cannot be told apart by RLH:
    # the 80th null percentile catches 13 of the 20. At the 95th percentile the screen would
    # find 23 of 30 but flag about 10% of genuine respondents, because their RLH distribution
    # overlaps the null (see test_95th_percentile_trades_false_flags_for_power).
    # The counts are pinned: 23 of 30 planted respondents, 9 of 600 genuine ones (1.5%), and the
    # README reports the same numbers.
    assert len(flagged & random_ids) == 13
    assert len(flagged & planted) == 23
    assert len(flagged - planted) == 9


def test_95th_percentile_trades_false_flags_for_power(panel, spec, survey, screened):
    wide = screen(panel, spec.price_index, quantile=0.95)
    planted = set(survey.truth["inattentive_ids"])
    flagged = {int(i) for i in panel.ids[wide.flagged]}
    assert len(flagged & planted) > len({int(i) for i in panel.ids[screened.flagged]} & planted)
    assert len(flagged - planted) > 0.05 * (len(panel.ids) - len(planted))


def test_refit_uses_only_the_respondents_that_were_kept(screened, panel):
    assert screened.clean_panel.n_resp == panel.n_resp - screened.n_flagged
    assert screened.refit.n_resp == screened.clean_panel.n_resp


def test_null_simulation_is_seeded(panel, spec):
    fit = fit_latent_class(panel, 1, spec.price_index)
    a = random_responder_rlh(fit, panel, 50, np.random.default_rng(1))
    b = random_responder_rlh(fit, panel, 50, np.random.default_rng(1))
    assert np.array_equal(a, b)


def test_screen_is_reproducible(panel, spec):
    one = screen(panel.subset(np.arange(120)), spec.price_index, n_classes=1, n_sim=100, seed=8)
    two = screen(panel.subset(np.arange(120)), spec.price_index, n_classes=1, n_sim=100, seed=8)
    assert one.threshold == two.threshold
    assert np.array_equal(one.flagged, two.flagged)
