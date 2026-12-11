"""Minimal runnable example for the glmm Python package."""

import numpy as np
import glmm


def main() -> None:
    rng = np.random.default_rng(0)
    n, d, r = 120, 40, 3
    x = np.column_stack([np.ones(n), rng.normal(size=n)])
    u_true = rng.normal(size=(n, r))
    r_true = rng.normal(scale=0.35, size=(d, r))
    b_true = rng.normal(scale=0.25, size=(d, 2))
    y = rng.poisson(np.exp(np.clip(x @ b_true.T + u_true @ r_true.T, -3, 3)))

    fit = glmm.fit_glmm(y, x, rank=r, family="poisson", max_iter=40, device="cpu", seed=0)
    mean, var = fit.predict()
    print(fit)
    print("Latent scores shape:", fit.latent_scores.shape)
    print("Predicted mean shape:", mean.shape, "min/max:", mean.min(), mean.max())


if __name__ == "__main__":
    main()
