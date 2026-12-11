"""Unit tests for the glmm high-level API and all six response families."""

import numpy as np
import pytest

import glmm


@pytest.mark.parametrize(
    "family,family_kwargs,gen",
    [
        ("poisson", None, lambda rng: rng.poisson(2.0, size=(30, 12)).astype(np.float32)),
        ("bernoulli", None, lambda rng: (rng.uniform(size=(30, 12)) < 0.35).astype(np.float32)),
        ("binomial", {"trials": 8.0}, lambda rng: rng.binomial(8, 0.4, size=(30, 12)).astype(np.float32)),
        ("negative_binomial", {"size": 4.0}, lambda rng: rng.poisson(3.0, size=(30, 12)).astype(np.float32)),
        ("gamma", {"shape": 3.0}, lambda rng: rng.gamma(3.0, 1.2, size=(30, 12)).astype(np.float32)),
        ("gumbel", {"scale": 1.0}, lambda rng: rng.gumbel(0.0, 1.0, size=(30, 12)).astype(np.float32)),
    ],
)
def test_fit_glmm_all_families(family, family_kwargs, gen):
    rng = np.random.default_rng(0)
    y = gen(rng)
    fit = glmm.fit_glmm(
        y,
        rank=3,
        family=family,
        family_kwargs=family_kwargs,
        max_iter=8,
        run_prefit=False,
        device="cpu",
        seed=0,
    )
    assert np.isfinite(fit.elbo)
    assert fit.latent_scores.shape == (30, 3)
    assert fit.loadings.shape == (12, 3)
    assert fit.fixed_effects.shape == (12, 1)
    mean, var = fit.predict()
    assert mean.shape == (30, 12)
    assert var.shape == (30, 12)
    assert np.all(np.isfinite(mean))


def test_fit_glmm_missing_mask_and_full_model():
    rng = np.random.default_rng(1)
    y = rng.poisson(2.5, size=(25, 10)).astype(np.float32)
    mask = rng.uniform(size=y.shape) > 0.15
    fit = glmm.fit_glmm(
        y,
        rank=2,
        family="poisson",
        observed_mask=mask,
        max_iter=6,
        run_prefit=False,
        device="cpu",
        seed=1,
    )
    assert np.isfinite(fit.elbo)
    assert fit.linear_predictor().shape == (25, 10)
