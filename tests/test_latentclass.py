import numpy as np
import pytest

from levelworth.latentclass import LCFit, fit_latent_class, refit_from


def test_bic_is_lowest_at_two_classes(class_fits):
    assert [f.n_classes for f in class_fits] == [1, 2, 3, 4]
    bics = [f.bic for f in class_fits]
    assert int(np.argmin(bics)) + 1 == 2
    assert min(f.caic for f in class_fits) == class_fits[1].caic


def test_parameter_count_and_criteria_formulas(class_fits):
    two = class_fits[1]
    assert two.n_params == 2 * 8 + 1
    n = len(two.posterior) * 12
    assert two.bic == pytest.approx(-2 * two.log_likelihood + two.n_params * np.log(n))
    assert two.caic == pytest.approx(-2 * two.log_likelihood + two.n_params * (np.log(n) + 1))


def test_em_log_likelihood_never_decreases(class_fits):
    for fit in class_fits[1:]:
        assert np.diff(fit.trace).min() > -1e-9
        assert fit.trace[-1] == pytest.approx(fit.log_likelihood)


def test_posterior_memberships_are_probabilities(best_fit):
    assert best_fit.posterior.sum(axis=1) == pytest.approx(1.0)
    assert best_fit.pi == pytest.approx(best_fit.posterior.mean(axis=0))


def test_class_shares_match_the_planted_shares(best_fit, survey):
    planted = survey.truth["classes"][0]["share"]
    assert planted == 0.35
    assert abs(best_fit.pi[0] - planted) < 0.05


def test_class_price_coefficients_are_recovered(best_fit, truth_betas, spec):
    price = spec.price_index
    for k in range(2):
        assert best_fit.beta[k, price] == pytest.approx(truth_betas[k, price], rel=0.15)


def test_classes_are_ordered_by_price_sensitivity(best_fit, spec):
    assert best_fit.beta[0, spec.price_index] > best_fit.beta[1, spec.price_index]


def test_two_best_of_ten_starts_agree_after_the_forty_stage_one_iterations(class_fits):
    # These are the stage-one values (40 EM iterations each), kept on the fit; they are not the
    # converged log-likelihoods, which only the finalists reach.
    starts = class_fits[1].start_log_likelihoods
    assert len(starts) == 10
    assert starts == sorted(starts, reverse=True)
    assert starts[0] - starts[1] < 1e-3


def test_one_class_equals_the_pooled_model(screened, spec, class_fits):
    from levelworth.mnl import fit_mnl

    pooled = fit_mnl(screened.clean_panel.x, screened.clean_panel.y)
    assert class_fits[0].beta[0] == pytest.approx(pooled.beta)
    assert class_fits[0].n_params == 8


def test_fit_is_deterministic_for_a_seed(screened, spec):
    sub = screened.clean_panel.subset(np.arange(150))
    a = fit_latent_class(sub, 2, spec.price_index, n_starts=2, seed=9)
    b = fit_latent_class(sub, 2, spec.price_index, n_starts=2, seed=9)
    assert np.array_equal(a.beta, b.beta)


def test_refit_from_a_converged_solution_barely_moves(best_fit, screened):
    again = refit_from(screened.clean_panel, best_fit)
    assert isinstance(again, LCFit)
    assert again.log_likelihood == pytest.approx(best_fit.log_likelihood, abs=1e-3)
    assert len(again.trace) < 10
