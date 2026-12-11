# glmm Documentation

`glmm` provides scalable Gaussian-surrogate variational inference for multivariate generalized linear mixed models (mGLMMs) and generalized linear latent variable models (GLLVMs) in PyTorch.

## Model Overview

For observations $n = 1, \dots, N$ and response dimensions $d = 1, \dots, D$:

$$\eta_{nd} = \boldsymbol{\beta}_d^\top \mathbf{x}_n + o_n + \mathbf{r}_d^\top \mathbf{u}_n, \qquad \mathbf{u}_n \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_R),$$

$$p(\mathbf{y}_n \mid \mathbf{u}_n, \mathbf{x}_n, o_n) = \prod_{d=1}^D p(y_{nd} \mid \eta_{nd}, \vartheta_d).$$

Each scalar likelihood term is approximated on the link scale by a univariate Gaussian surrogate whose precision equals the negative expected curvature $-\mathbb{E}_q[\ell''_{nd}(\eta_{nd})]$ and whose natural mean tracks the expected score $\mathbb{E}_q[\ell'_{nd}(\eta_{nd})]$. Posterior updates require only $O(DR^2 + R^3)$ operations per sample.

## Contents

- [Quickstart Guide](quickstart.md)
- [API Reference](api.md)
