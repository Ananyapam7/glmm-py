# glmm

**Scalable Gaussian-surrogate variational inference for multivariate generalized linear mixed models (mGLMMs) and generalized linear latent variable models (GLLVMs).**

`glmm` is a PyTorch-accelerated Python package implementing the variational inference framework of *Scalable Variational Inference for Multivariate Generalized Linear Mixed Models*. It retains the native non-Gaussian response likelihood while capturing cross-response correlations through a low-rank Gaussian latent layer.

For a dependency-free R correctness-reference implementation, see the companion R package [`Ananyapam7/glmm`](https://github.com/Ananyapam7/glmm).

---

## Key Features

- **Native non-Gaussian likelihoods:** Built-in support for `poisson`, `bernoulli`, `binomial`, `negative_binomial`, `gamma` (log link), and `gumbel` (location link), plus custom `CanonicalExponentialFamily` extensions.
- **Stateless local inference:** Expected-score and expected-curvature Gaussian surrogates reduce per-sample posterior updates to closed-form $O(DR^2 + R^3)$ updates without storing $O(N)$ persistent local variational parameters.
- **GPU & CPU ready:** Runs seamlessly on CPU or CUDA via PyTorch.
- **Convergence-safe initialization:** Null-anchored rank-0 initialization keeps local posterior precisions well-conditioned as feature dimension $D$ grows.
- **Flexible modeling:** Supports known or learnable offsets, covariates $\mathbf{X}$, missing-entry masks, low-rank factor models (`FactorGLMM`), and low-rank-plus-diagonal covariance models (`FullGLMM`).

---

## Installation

```bash
pip install glmm
```

Or install from source:

```bash
git clone https://github.com/Ananyapam7/glmm-py.git
cd glmm-py
pip install -e .
```

For optional single-cell (`scanpy` / `leidenalg` / `plotly`) utilities:

```bash
pip install "glmm[single-cell]"
```

---

## Quick Start

```python
import numpy as np
import glmm

rng = np.random.default_rng(0)
N, D, R = 200, 50, 4
X = np.column_stack([np.ones(N), rng.normal(size=N)])
U = rng.normal(size=(N, R))
R_true = rng.normal(scale=0.35, size=(D, R))
B_true = rng.normal(scale=0.3, size=(D, 2))
Y = rng.poisson(np.exp(X @ B_true.T + U @ R_true.T))

fit = glmm.fit_glmm(
    Y,
    X,
    rank=4,
    family="poisson",
    max_iter=80,
    seed=0,
)

print(fit)
scores = fit.latent_scores     # (N, R) posterior mean embeddings
loadings = fit.loadings        # (D, R) factor loading matrix
mean, var = fit.predict()      # (N, D) posterior predictive moments
```

---

## Supported Response Families

| Family | `family=` string | Link | `family_kwargs` |
|---|---|---|---|
| Poisson | `"poisson"` | Log | — |
| Bernoulli | `"bernoulli"` | Logit | — |
| Binomial | `"binomial"` | Logit | `{"trials": M}` |
| Negative Binomial | `"negative_binomial"` | Log-mean | `{"size": r}` |
| Gamma | `"gamma"` | Log-mean | `{"shape": alpha}` |
| Gumbel | `"gumbel"` | Location | `{"scale": beta}` |

---

## Documentation

- [Overview & Installation](docs/index.md)
- [Quickstart & Examples](docs/quickstart.md)
- [API Reference](docs/api.md)

---

## Citation

If you use `glmm` in your research, please cite:

```bibtex
@article{de2026glmm,
  title   = {Scalable Variational Inference for Multivariate Generalized Linear Mixed Models},
  author  = {De, Ananyapam and Hilger, Amelie and Papadopoulos, Nicolaos and S{\"a}fken, Benjamin and S{\"o}ding, Johannes},
  year    = {2026}
}
```

## License

MIT License — see [LICENSE](LICENSE).
