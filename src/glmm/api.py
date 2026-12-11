"""High-level user-friendly API for fitting multivariate GLMMs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Union

import numpy as np
import torch

from glmm.models.factor import FactorGLMM
from glmm.models.full import FullGLMM
from glmm.utils.helpers import TrainingConfig, set_seeds

ArrayLike = Union[np.ndarray, torch.Tensor]


@dataclass
class GLMMFit:
    """Container for a fitted multivariate GLMM.

    Attributes
    ----------
    model : FactorGLMM or FullGLMM
        The underlying PyTorch model instance.
    family : str
        Response likelihood family name.
    rank : int
        Latent factor dimension.
    elbo : float
        Final variational evidence lower bound (ELBO).
    """

    model: Union[FactorGLMM, FullGLMM]
    family: str
    rank: int
    elbo: float

    @property
    def latent_scores(self) -> np.ndarray:
        """Posterior mean latent embeddings of shape ``(N, R)``."""
        return self.model.m_n.detach().cpu().numpy()

    @property
    def latent_covs(self) -> np.ndarray:
        """Posterior latent covariances of shape ``(N, R, R)`` (or ``(N, D)``)."""
        return self.model.S_n.detach().cpu().numpy()

    @property
    def loadings(self) -> np.ndarray:
        """Factor loading matrix ``R`` of shape ``(D, R)``."""
        return self.model.R.detach().cpu().numpy()

    @property
    def fixed_effects(self) -> np.ndarray:
        """Fixed-effects matrix ``B`` of shape ``(D, Q)``."""
        return self.model.B.detach().cpu().numpy()

    @property
    def offsets(self) -> np.ndarray:
        """Observation offsets of shape ``(N,)``."""
        return self.model.o.detach().cpu().numpy()

    def linear_predictor(self) -> np.ndarray:
        """Return posterior mean linear predictor ``eta_hat`` of shape ``(N, D)``."""
        with torch.no_grad():
            eta = self.model.X @ self.model.B.T + self.model.o.unsqueeze(1)
            if isinstance(self.model, FactorGLMM):
                eta = eta + self.model.m_n @ self.model.R.T
            else:
                eta = eta + self.model.m_n
            return eta.detach().cpu().numpy()

    def predict(self) -> tuple[np.ndarray, np.ndarray]:
        """Return posterior predictive response means and variances ``(mean, var)``."""
        if self.family == "poisson" and hasattr(self.model, "predict_response_moments"):
            mean, var = self.model.predict_response_moments()
            return mean.detach().cpu().numpy(), var.detach().cpu().numpy()

        with torch.no_grad():
            eta_hat = torch.as_tensor(self.linear_predictor(), device=self.model.R.device)
            if isinstance(self.model, FactorGLMM):
                v = torch.einsum("dr,nrk,dk->nd", self.model.R, self.model.S_n, self.model.R).clamp_min(0.0)
            else:
                v = torch.zeros_like(eta_hat)

            fam = self.model.family
            if self.family == "bernoulli":
                p = torch.sigmoid(eta_hat / torch.sqrt(1.0 + (np.pi / 8.0) * v))
                mean, var = p, p * (1.0 - p)
            elif self.family == "binomial":
                m_trials = getattr(fam, "trials", 1.0)
                p = torch.sigmoid(eta_hat / torch.sqrt(1.0 + (np.pi / 8.0) * v))
                mean, var = m_trials * p, m_trials * p * (1.0 - p)
            elif self.family == "negative_binomial":
                size = getattr(fam, "size", 1.0)
                mu = torch.exp((eta_hat + 0.5 * v).clamp(-20.0, 20.0))
                mean = mu
                var = mu + (mu ** 2) / size
            elif self.family == "gamma":
                shape = getattr(fam, "shape", 1.0)
                mu = torch.exp((eta_hat + 0.5 * v).clamp(-20.0, 20.0))
                mean = mu
                var = (mu ** 2) / shape
            elif self.family == "gumbel":
                scale = getattr(fam, "scale", 1.0)
                euler_gamma = 0.5772156649015329
                mean = eta_hat + scale * euler_gamma
                var = torch.full_like(eta_hat, (np.pi ** 2 / 6.0) * (scale ** 2)) + v
            else:
                mean, var = eta_hat, v
            return mean.detach().cpu().numpy(), var.detach().cpu().numpy()

    def __repr__(self) -> str:
        n, d = self.model.Y.shape
        return (
            f"GLMMFit(family={self.family!r}, N={n}, D={d}, "
            f"rank={self.rank}, elbo={self.elbo:.2f})"
        )


def fit_glmm(
    Y: ArrayLike,
    X: Optional[ArrayLike] = None,
    *,
    rank: int = 5,
    family: str = "poisson",
    family_kwargs: Optional[dict[str, Any]] = None,
    offsets: Optional[ArrayLike] = None,
    learn_offsets: bool = False,
    observed_mask: Optional[ArrayLike] = None,
    model_type: str = "factor",
    max_iter: int = 100,
    ilrs_inner_steps: int = 3,
    ilrs_alpha: float = 0.5,
    lr: float = 0.05,
    run_prefit: bool = True,
    device: Optional[str] = None,
    seed: Optional[int] = None,
    config: Optional[TrainingConfig] = None,
    verbose: bool = False,
) -> GLMMFit:
    """Fit a multivariate generalized linear mixed model via Gaussian-surrogate VI.

    Parameters
    ----------
    Y : array-like of shape (N, D)
        Multivariate response matrix.
    X : array-like of shape (N, Q), optional
        Covariate matrix. If ``None``, an intercept-only column of ones is used.
    rank : int, default=5
        Latent factor dimension ``R``.
    family : str, default="poisson"
        Conditional response family: ``"poisson"``, ``"bernoulli"``,
        ``"binomial"``, ``"negative_binomial"``, ``"gamma"``, or ``"gumbel"``.
    family_kwargs : dict, optional
        Family-specific parameters (e.g., ``{"trials": M}`` for Binomial,
        ``{"size": r}`` for Negative Binomial, ``{"shape": alpha}`` for Gamma,
        ``{"scale": beta}`` for Gumbel).
    offsets : array-like of shape (N,), optional
        Known sample-level offsets (e.g., log library size).
    learn_offsets : bool, default=False
        Whether to optimize sample-level offsets during training.
    observed_mask : array-like of bool, shape (N, D), optional
        Mask indicating observed entries (``True``) vs. missing entries (``False``).
    model_type : {"factor", "full"}, default="factor"
        Use low-rank ``FactorGLMM`` (``"factor"``) or low-rank-plus-diagonal
        ``FullGLMM`` (``"full"``).
    max_iter : int, default=100
        Maximum number of outer optimization iterations.
    ilrs_inner_steps : int, default=3
        Number of damped IRLS updates per outer step.
    ilrs_alpha : float, default=0.5
        Natural-coordinate damping step size in ``(0, 1]``.
    lr : float, default=0.05
        Outer Adam learning rate for ``(B, R, o)``.
    run_prefit : bool, default=True
        Whether to run null-anchored rank-0 initialization before training.
    device : str, optional
        PyTorch device (e.g., ``"cuda"`` or ``"cpu"``). Defaults to CUDA if available.
    seed : int, optional
        Random seed for reproducibility.
    config : TrainingConfig, optional
        Optional full ``TrainingConfig`` overriding ``max_iter``, ``lr``, etc.
    verbose : bool, default=False
        Whether to show progress bars and diagnostic output.

    Returns
    -------
    GLMMFit
        Fitted model wrapper with ``latent_scores``, ``loadings``,
        ``fixed_effects``, ``elbo``, and ``predict()``.
    """
    if seed is not None:
        set_seeds(seed)

    Y_arr = np.asarray(Y, dtype=np.float32) if not isinstance(Y, torch.Tensor) else Y
    n = Y_arr.shape[0]
    if X is None:
        X_arr: ArrayLike = np.ones((n, 1), dtype=np.float32)
    else:
        X_arr = np.asarray(X, dtype=np.float32) if not isinstance(X, torch.Tensor) else X

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    model_cls = FactorGLMM if model_type == "factor" else FullGLMM
    if model_type not in {"factor", "full"}:
        raise ValueError(f"model_type must be 'factor' or 'full', got {model_type!r}")

    model = model_cls(
        Y_arr,
        X_arr,
        rank,
        family=family,
        family_kwargs=family_kwargs,
        observed_mask=observed_mask,
        device=resolved_device,
    )
    model.init_model_params(
        o_init=offsets,
        learn_offsets=learn_offsets,
        center_offsets=learn_offsets,
    )
    model.init_var_params()

    train_cfg = config or TrainingConfig(
        max_iter=max_iter,
        track_histories=False,
        num_checkpoints=0,
        run_prefit=run_prefit,
        optimize_variational_sites=False,
        ilrs_inner_steps=ilrs_inner_steps,
        ilrs_alpha=ilrs_alpha,
        lr_R=lr,
        lr_B=lr,
        lr_o=lr,
    )
    model.train_ilrs(config=train_cfg)

    with torch.no_grad():
        elbo_val = float(model.compute_elbo().detach().cpu().item())

    return GLMMFit(model=model, family=family, rank=rank, elbo=elbo_val)
