# Quickstart Guide

## 1. Poisson Count Data with Offsets

```python
import numpy as np
import glmm

rng = np.random.default_rng(42)
N, D = 300, 60
Y = rng.poisson(lam=2.0, size=(N, D))
offsets = np.log(Y.sum(axis=1) + 1.0) - np.log(1e4)

fit = glmm.fit_glmm(
    Y,
    rank=5,
    family="poisson",
    offsets=offsets,
    max_iter=60,
    seed=42,
)
print(fit)
```

## 2. Binary / Bernoulli Data

```python
Y_bin = (rng.uniform(size=(200, 40)) < 0.2).astype(np.float32)
fit_bin = glmm.fit_glmm(Y_bin, rank=4, family="bernoulli", max_iter=40, seed=0)
```

## 3. Other Response Families

```python
# Binomial with M = 10 trials
Y_binom = rng.binomial(10, 0.3, size=(150, 30))
fit_binom = glmm.fit_glmm(
    Y_binom, rank=3, family="binomial", family_kwargs={"trials": 10.0}, max_iter=30
)

# Gamma positive continuous responses (log link)
Y_gamma = rng.gamma(shape=3.0, scale=1.5, size=(150, 30))
fit_gamma = glmm.fit_glmm(
    Y_gamma, rank=3, family="gamma", family_kwargs={"shape": 3.0}, max_iter=30
)

# Gumbel extreme-value responses
Y_gumbel = rng.gumbel(loc=0.0, scale=1.0, size=(150, 30))
fit_gumbel = glmm.fit_glmm(
    Y_gumbel, rank=3, family="gumbel", family_kwargs={"scale": 1.0}, max_iter=30
)
```

## 4. Missing Entries

Pass a boolean `observed_mask` (`True` = observed, `False` = held-out/missing):

```python
mask = rng.uniform(size=Y.shape) > 0.1
fit_miss = glmm.fit_glmm(Y, rank=5, family="poisson", observed_mask=mask, max_iter=50)
pred_mean, pred_var = fit_miss.predict()
```

## 5. Low-Level `FactorGLMM` / `FullGLMM` Control

For full control over schedules, checkpoints, or custom `TrainingConfig`:

```python
from glmm import FactorGLMM, TrainingConfig

model = FactorGLMM(Y, X=np.ones((N, 1), dtype=np.float32), R=8, family="poisson")
model.init_model_params(learn_offsets=False)
model.init_var_params()
model.train_ilrs(TrainingConfig(max_iter=100, ilrs_inner_steps=3, ilrs_alpha=0.5))
```
