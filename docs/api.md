# API Reference

## High-Level Interface

### `glmm.fit_glmm(Y, X=None, *, rank=5, family="poisson", ...)`

Fits a multivariate GLMM via damped Gaussian-surrogate IRLS + Adam and returns a `GLMMFit` object.

**Key Arguments**
- `Y`: array-like `(N, D)` response matrix.
- `X`: optional array-like `(N, Q)` covariate matrix (defaults to an intercept column).
- `rank`: latent factor dimension `R`.
- `family`: `"poisson"`, `"bernoulli"`, `"binomial"`, `"negative_binomial"`, `"gamma"`, or `"gumbel"`.
- `family_kwargs`: optional family parameters (`trials`, `size`, `shape`, `scale`).
- `offsets`: optional `(N,)` array of fixed offsets.
- `observed_mask`: optional `(N, D)` boolean mask of observed entries.
- `model_type`: `"factor"` (`FactorGLMM`, default) or `"full"` (`FullGLMM`).
- `max_iter`, `ilrs_inner_steps`, `ilrs_alpha`, `lr`, `run_prefit`, `device`, `seed`.

### `GLMMFit`
- `.latent_scores`: `(N, R)` posterior mean embeddings `m_n`.
- `.latent_covs`: `(N, R, R)` posterior covariances `S_n`.
- `.loadings`: `(D, R)` factor loading matrix `R`.
- `.fixed_effects`: `(D, Q)` fixed-effects matrix `B`.
- `.offsets`: `(N,)` offset vector `o`.
- `.elbo`: final scalar ELBO value.
- `.predict()`: returns `(mean, var)` posterior predictive moments on the response scale.
- `.linear_predictor()`: returns `(N, D)` posterior mean linear predictor `eta_hat`.

## Core Classes

- `glmm.FactorGLMM`: Low-rank factor mGLMM ($\boldsymbol{\Sigma} = \mathbf{R}\mathbf{R}^\top$).
- `glmm.FullGLMM` / `glmm.FullDGLMM`: Low-rank-plus-diagonal mGLMM ($\boldsymbol{\Sigma} = \mathbf{R}\mathbf{R}^\top + \mathbf{D}$).
- `glmm.TrainingConfig`: Configuration dataclass for `train_ilrs()` / `train()`.
- `glmm.get_family(name, **kwargs)`: Factory returning a `Family` instance (`PoissonFamily`, `BernoulliFamily`, `BinomialFamily`, `NegativeBinomialFamily`, `GammaFamily`, `GumbelFamily`, `CanonicalExponentialFamily`).
