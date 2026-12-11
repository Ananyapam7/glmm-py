"""General low-rank Gaussian-site factor mGLMM."""

from __future__ import annotations

import json
import logging
import copy
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Union

import torch

from glmm.models.base import GLMM
from glmm.models.families import Family, get_family
from glmm.models.extensions import (
    LoadingAnchors,
    LoadingRegularizationConfig,
    StudentTConfig,
    singular_values_and_rank,
)
from glmm.utils.helpers import TrainingConfig, get_logger, setup_output_dir


logger = get_logger(__name__)


class FactorGLMM(GLMM):
    """Low-rank factor mGLMM with Gaussian variational sites.

    The model uses eta_nd = x_n^T B_d + r_d^T z_n + o_n and a standard
    Gaussian prior for z_n. Response-specific behavior is delegated to a
    ``Family`` object.
    """

    def __init__(
        self,
        Y: Union[torch.Tensor, Any],
        X: Union[torch.Tensor, Any],
        r: int,
        *,
        family: Union[str, Family] = "poisson",
        family_kwargs: Optional[dict[str, Any]] = None,
        observed_mask: Optional[Union[torch.Tensor, Any]] = None,
        factor_prior: str = "gaussian",
        student_t_config: Optional[StudentTConfig] = None,
        loading_regularization: Optional[LoadingRegularizationConfig] = None,
        device: Optional[Union[torch.device, str]] = None,
        dtype: torch.dtype = torch.float32,
        output_dir: Optional[str] = None,
        run_name: Optional[str] = None,
        rho_chunk_size: Optional[int] = 2048,
        row_chunk_size: Optional[int] = 64,
    ) -> None:
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device if isinstance(device, torch.device) else torch.device(device)
        self.dtype = dtype
        self.family = get_family(family, **(family_kwargs or {}))

        raw_y = torch.as_tensor(Y, device=self.device)
        if observed_mask is None and torch.is_floating_point(raw_y):
            inferred_mask = torch.isfinite(raw_y)
        elif observed_mask is None:
            inferred_mask = torch.ones_like(raw_y, dtype=torch.bool)
        else:
            inferred_mask = torch.as_tensor(observed_mask, dtype=torch.bool, device=self.device)
        if inferred_mask.shape != raw_y.shape:
            raise ValueError("observed_mask must have the same shape as Y")
        if torch.is_floating_point(raw_y) and not torch.isfinite(raw_y[inferred_mask]).all():
            raise ValueError("observed responses must be finite")
        safe_y = torch.where(inferred_mask, raw_y, torch.zeros_like(raw_y))
        if self.family.name == "bernoulli":
            self.Y = safe_y.to(dtype=torch.bool)
        else:
            self.Y = safe_y.to(dtype=self.dtype)
        self.X = torch.as_tensor(X, dtype=self.dtype, device=self.device)
        if self.Y.ndim != 2 or self.X.ndim != 2:
            raise ValueError("Y and X must both be 2D tensors")
        if self.Y.shape[0] != self.X.shape[0]:
            raise ValueError("Y and X must have the same number of rows")

        self.N = self.Y.shape[0]
        self.d = self.Y.shape[1]
        self.Q = self.X.shape[1]
        self.r = int(r)
        self._I_r = torch.eye(self.r, dtype=self.dtype, device=self.device)

        self.observed_mask = inferred_mask
        self.factor_prior = factor_prior.lower().replace("-", "_")
        if self.factor_prior not in {"gaussian", "student_t"}:
            raise ValueError("factor_prior must be 'gaussian' or 'student_t'")
        if self.factor_prior == "student_t" and student_t_config is None:
            raise ValueError("student_t_config is required for a Student-t factor prior")
        self.student_t_config = student_t_config
        self.loading_regularization = loading_regularization or LoadingRegularizationConfig()
        self._setup_loading_regularization()

        self.learn_offsets = True
        self.center_offsets = True
        self.rho_chunk_size = (
            rho_chunk_size if rho_chunk_size is not None and rho_chunk_size > 0 else 2048
        )
        self.row_chunk_size = (
            row_chunk_size if row_chunk_size is not None and row_chunk_size > 0 else 64
        )
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = "." if output_dir is None else output_dir
        run_name = f"run_{self.timestamp}" if run_name is None else run_name
        self.run_dir = setup_output_dir(output_dir, run_name)
        self._setup_file_logging()
        logger.info(
            "Initialized %s on device=%s dtype=%s shape=(%s,%s) r=%s",
            self.__class__.__name__,
            self.device,
            self.dtype,
            self.N,
            self.d,
            self.r,
        )
        self.metrics_tracker = None

    def _setup_loading_regularization(self) -> None:
        config = self.loading_regularization
        self._anchor_zero_mask = None
        self._anchor_positive_mask = None
        if config.anchors is not None:
            zero = torch.as_tensor(config.anchors.zero_mask, dtype=torch.bool, device=self.device)
            positive = torch.as_tensor(config.anchors.positive_mask, dtype=torch.bool, device=self.device)
            expected = (self.d, self.r)
            if zero.shape != expected or positive.shape != expected:
                raise ValueError("anchor masks must have shape (d, r)")
            if torch.any(zero & positive):
                raise ValueError("zero and positive anchor masks must be disjoint")
            if not torch.all(positive.any(dim=0)):
                raise ValueError("each factor requires a positive anchor")
            self._anchor_zero_mask = zero
            self._anchor_positive_mask = positive
        if config.kind == "group_lasso":
            seen: set[int] = set()
            normalized = []
            for group in config.groups or ():
                indices = tuple(int(i) for i in group)
                if not indices:
                    raise ValueError("groups must be non-empty")
                if any(i < 0 or i >= self.d for i in indices):
                    raise ValueError("group index out of range")
                if seen.intersection(indices):
                    raise ValueError("loading groups must be disjoint")
                seen.update(indices)
                normalized.append(indices)
            self._loading_groups = normalized
        else:
            self._loading_groups = []

    def _setup_file_logging(self) -> None:
        log_file = Path(self.run_dir) / "training.log"
        root_logger = logging.getLogger()
        for handler in list(root_logger.handlers):
            if isinstance(handler, logging.FileHandler):
                root_logger.removeHandler(handler)
                handler.close()
        file_handler = logging.FileHandler(str(log_file))
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
        root_logger.setLevel(logging.INFO)

    def init_model_params(
        self,
        B: Optional[Union[torch.Tensor, Any]] = None,
        R: Optional[Union[torch.Tensor, Any]] = None,
        o_init: Optional[Union[torch.Tensor, Any]] = None,
        *,
        learn_offsets: bool = True,
        center_offsets: bool = True,
        init_scale_B: float = 0.01,
        init_scale_R: float = 0.01,
    ) -> None:
        if B is None:
            B = torch.empty(self.d, self.Q, dtype=self.dtype, device=self.device).normal_(
                0.0, init_scale_B
            )
        else:
            B = torch.as_tensor(B, dtype=self.dtype, device=self.device)
        if R is None:
            R = torch.empty(self.d, self.r, dtype=self.dtype, device=self.device).normal_(
                0.0, init_scale_R
            )
        else:
            R = torch.as_tensor(R, dtype=self.dtype, device=self.device)
        self.B = B.detach().clone().requires_grad_(True)
        self.R = R.detach().clone().requires_grad_(True)
        self._apply_loading_anchors()
        if self.loading_regularization.kind == "ard":
            self.ard_shape_q = torch.full(
                (self.r,),
                self.loading_regularization.ard_shape + 0.5 * self.d,
                dtype=self.dtype,
                device=self.device,
            )
            self.ard_rate_q = torch.full(
                (self.r,),
                self.loading_regularization.ard_rate,
                dtype=self.dtype,
                device=self.device,
            )
            self.update_ard()
        if self.factor_prior == "student_t":
            cfg = self.student_t_config
            assert cfg is not None
            self.factor_scale_shape = torch.full(
                (self.N,), 0.5 * (cfg.df + self.r), dtype=self.dtype, device=self.device
            )
            self.factor_scale_rate = torch.full(
                (self.N,), 0.5 * cfg.df, dtype=self.dtype, device=self.device
            )
        self.learn_offsets = bool(learn_offsets)
        self.center_offsets = bool(center_offsets)

        if o_init is None:
            o_val = self._compute_initial_offsets().detach()
        else:
            o_val = torch.as_tensor(o_init, dtype=self.dtype, device=self.device).detach()
        self.o = o_val.clone().requires_grad_(self.learn_offsets)

    def _compute_initial_offsets(self, eps: float = 1e-8) -> torch.Tensor:
        if self.family.name != "poisson":
            return torch.zeros(self.N, dtype=self.dtype, device=self.device)
        S_shared = torch.linalg.inv(self.R.T @ self.R + self._I_r)
        var_corr = torch.einsum("dr,rs,ds->d", self.R, S_shared, self.R)
        denom = torch.zeros(self.N, dtype=self.dtype, device=self.device)
        mask = self.observed_mask.to(self.dtype)
        chunk = self.rho_chunk_size
        for j0 in range(0, self.d, chunk):
            j1 = min(self.d, j0 + chunk)
            XB = self.X @ self.B[j0:j1, :].T
            denom = denom + (
                torch.exp(
                (XB + 0.5 * var_corr[j0:j1][None, :]).clamp(-30, 30)
                )
                * mask[:, j0:j1]
            ).sum(dim=1)
        numer = (self.Y.to(self.dtype) * mask).sum(dim=1)
        has_observed = self.observed_mask.any(dim=1)
        o0 = torch.where(
            has_observed,
            torch.log(numer.clamp_min(eps)) - torch.log(denom.clamp_min(eps)),
            torch.zeros_like(numer),
        )
        return o0 - o0.mean()

    def init_var_params(self, **_: Any) -> None:
        mu_init = self.family.init_mu(self.Y)
        log_lamda_init = self.family.init_log_precision(self.Y)
        self.mu_n = mu_init.to(dtype=self.dtype).detach().clone().requires_grad_(True)
        self.log_lamda_n = log_lamda_init.to(dtype=self.dtype).detach().clone().requires_grad_(True)

    def phase1_glm_prefit_B(
        self,
        steps: int = 25,
        lr: float = 1.0,
        max_iter_per_step: int = 10,
        clip_eta: float = 20.0,
    ) -> None:
        """Rank-0 GLM fit for B (R, sites, offsets frozen), family-general.

        The negative log-likelihood is ``-E_q[log p]`` evaluated at zero posterior
        variance, i.e. the pointwise GLM deviance for any log-concave family
        (Poisson, Bernoulli, Binomial, Gamma, Gumbel, ...). See
        initialization_theory.tex, Section 5, Step 1.
        """
        self.R.requires_grad_(False)
        self.mu_n.requires_grad_(False)
        self.log_lamda_n.requires_grad_(False)
        self.o.requires_grad_(False)
        opt = torch.optim.LBFGS(
            [self.B], lr=lr, max_iter=max_iter_per_step, line_search_fn="strong_wolfe"
        )
        Y, X, o, mask = self.Y, self.X, self._current_offsets(), self.observed_mask

        def closure() -> torch.Tensor:
            opt.zero_grad()
            nll = torch.tensor(0.0, dtype=self.dtype, device=self.device)
            for j0 in range(0, self.d, self.rho_chunk_size):
                j1 = min(self.d, j0 + self.rho_chunk_size)
                eta = (X @ self.B[j0:j1, :].T + o[:, None]).clamp(-clip_eta, clip_eta)
                y = Y[:, j0:j1].to(dtype=self.dtype)
                family = self._family_for_chunk(0, self.N, j0, j1)
                ll = family.expected_log_prob(y, eta, torch.zeros_like(eta))
                nll = nll - (ll * mask[:, j0:j1]).sum()
            nll.backward()
            return nll

        for _ in range(steps):
            opt.step(closure)
        self.R.requires_grad_(True)
        self.mu_n.requires_grad_(True)
        self.log_lamda_n.requires_grad_(True)
        self.o.requires_grad_(self.learn_offsets)

    @torch.no_grad()
    def _rank0_site(self, j0: int, j1: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Family-general rank-0 site quantities at eta^0 = X beta_d + o (R=0, V=0):
        the working response mu^0 = z, the curvature lambda^0 = -ell''(eta^0), and the
        GLM score g^0 = ell'(eta^0) = lambda^0 (mu^0 - eta^0). For Poisson this is
        (eta^0+(y-mu_hat)/mu_hat, mu_hat, y-mu_hat); for Bernoulli/Binomial it is the
        logistic working response with lambda^0 = M p(1-p), g^0 = y - M p; etc.
        """
        o = self._current_offsets()
        eta0 = self.X @ self.B[j0:j1, :].T + o[:, None]
        y = self.Y[:, j0:j1].to(self.dtype)
        family = self._family_for_chunk(0, self.N, j0, j1)
        z0, lam0 = family.working_response_precision(y, eta0, torch.zeros_like(eta0))
        score = lam0 * (z0 - eta0)
        mask = self.observed_mask[:, j0:j1].to(self.dtype)
        lam0 = lam0 * mask
        score = score * mask
        z0 = torch.where(self.observed_mask[:, j0:j1], z0, eta0)
        return eta0, z0, lam0, score

    @torch.no_grad()
    def init_sites_from_glm(self, mu_clip: float = 20.0) -> None:
        """Safe init (Step 2): anchor sites at the rank-0 GLM Laplace fixed point.

        lambda^0_site = -ell''(eta^0);  mu^0_site = eta^0 + ell'(eta^0)/lambda^0
        (the GLM working response), for any log-concave family. Replaces the
        log(1+y) anchors so that lambda sits at the curvature scale and
        nu^0 = mu^0 - eta^0 stays small. See initialization_theory.tex, Section 5.
        """
        mu_n = torch.empty(self.N, self.d, dtype=self.dtype, device=self.device)
        log_lam = torch.empty(self.N, self.d, dtype=self.dtype, device=self.device)
        for j0 in range(0, self.d, self.rho_chunk_size):
            j1 = min(self.d, j0 + self.rho_chunk_size)
            _, z0, lam0, _ = self._rank0_site(j0, j1)
            mu_n[:, j0:j1] = z0.clamp(-mu_clip, mu_clip)
            log_lam[:, j0:j1] = torch.log(lam0.clamp_min(1e-12)).clamp(-30.0, 30.0)
        self.mu_n = mu_n.detach().clone().requires_grad_(True)
        self.log_lamda_n = log_lam.detach().clone().requires_grad_(True)

    @torch.no_grad()
    def phase1_init_R_safe(
        self,
        v_bud: float = 0.25,
        kappa: float = 1e2,
        m_eta: float = 0.1,
        clip_c: float = 10.0,
        pearson_a: float = 1.0,
        eps_user: float = 1.0,
        max_genes_for_svd: int = 5000,
    ) -> None:
        """Safe init (Steps 3-4): curvature-standardized score residual SVD directions
        scaled by variance / spectral / mean-shift budgets, for any log-concave family.
        Residual E = g^0 / sqrt(lambda^0 + a) (Pearson/score residual); the spectral
        budget uses the trace upper bound lambda_max(R~' Lam^0_n R~) <= sum_d lambda^0_nd
        ||r~_d||^2 with the rank-0 curvature lambda^0 (cheap, conservative). Zero
        denominators => that budget is inactive (+inf).
        See initialization_theory.tex, Section 5, Steps 3-4.
        """
        E = torch.empty(self.N, self.d, dtype=self.dtype, device=self.device)
        lam = torch.empty(self.N, self.d, dtype=self.dtype, device=self.device)
        score = torch.empty(self.N, self.d, dtype=self.dtype, device=self.device)
        for j0 in range(0, self.d, self.rho_chunk_size):
            j1 = min(self.d, j0 + self.rho_chunk_size)
            _, _, lam0, g0 = self._rank0_site(j0, j1)
            lam[:, j0:j1] = lam0
            score[:, j0:j1] = g0
            E[:, j0:j1] = (g0 / torch.sqrt(lam0 + pearson_a)).clamp(-clip_c, clip_c)
        E = E - E.mean(dim=0, keepdim=True)
        Rt = torch.zeros(self.d, self.r, dtype=self.dtype, device=self.device)
        if self.d > max_genes_for_svd:
            idx = torch.topk(E.var(dim=0), k=max_genes_for_svd).indices
            _, _, Vh = torch.linalg.svd(E[:, idx], full_matrices=False)
            r_eff = min(self.r, Vh.shape[0])
            Rt[idx, :r_eff] = Vh[:r_eff, :].T
        else:
            _, _, Vh = torch.linalg.svd(E, full_matrices=False)
            r_eff = min(self.r, Vh.shape[0])
            Rt[:, :r_eff] = Vh[:r_eff, :].T
        rownorm2 = (Rt * Rt).sum(dim=1)                       # ||r~_d||^2
        eps_var2 = v_bud / rownorm2.max().clamp_min(1e-12)
        spec = (lam @ rownorm2).max().clamp_min(1e-12)         # max_n sum_d lambda^0_nd ||r~_d||^2
        eps_spec2 = kappa / spec
        proj_max = (score @ Rt).norm(dim=1).max().clamp_min(1e-12)  # max_n ||R~' g^0_n||
        eps_mean2 = m_eta / (rownorm2.sqrt().max().clamp_min(1e-12) * proj_max)
        eps_user2 = torch.as_tensor(float(eps_user) ** 2, dtype=self.dtype, device=self.device)
        eps = torch.stack([eps_var2, eps_spec2, eps_mean2, eps_user2]).min().clamp_min(0.0).sqrt()
        self.R.copy_(Rt * eps)
        self._last_init_eps = float(eps)
        logger.info(
            "safe R init: eps=%.4g (var=%.3g spec=%.3g mean=%.3g)",
            float(eps), float(eps_var2.sqrt()), float(eps_spec2.sqrt()), float(eps_mean2.sqrt()),
        )

    @torch.no_grad()
    def scale_diagnostics(self) -> dict:
        """A_max, V_max, lambda_max^site, s_min, ||m||_max at the current state
        (after a posterior solve). Used to characterize stability / blow-up."""
        self._posterior_moments_from_sites()
        o = self._current_offsets()
        a_max, v_max = -float("inf"), 0.0
        for j0 in range(0, self.d, self.rho_chunk_size):
            j1 = min(self.d, j0 + self.rho_chunk_size)
            Rj = self.R[j0:j1, :]
            V = torch.einsum("nab,jb,ja->nj", self.S_n, Rj, Rj)
            eta_hat = self.X @ self.B[j0:j1, :].T + o[:, None] + self.m_n @ Rj.T
            a = eta_hat + 0.5 * V
            a_max = max(a_max, float(a.max()))
            v_max = max(v_max, float(V.max()))
        finite = bool(torch.isfinite(self.S_n).all() and torch.isfinite(self.m_n).all())
        s_min = float(torch.linalg.eigvalsh(self.S_n).min()) if finite else 0.0
        return {
            "A_max": a_max,
            "V_max": v_max,
            "lambda_max": float(torch.exp(self.log_lamda_n).max()),
            "s_min": s_min,
            "m_max": float(self.m_n.norm(dim=1).max()),
            "finite": finite,
        }

    def run_prefit(self, config: TrainingConfig) -> None:
        """Safe initialization: rank-0 Poisson GLM for B, then GLM-anchored sites
        (Laplace fixed point) and budget-scaled loadings R. See
        initialization_theory.tex. (The legacy log(1+y)-site / mean-variance-R
        scheme was removed; it degraded in conditioning as D grew.)"""
        self.phase1_glm_prefit_B(steps=getattr(config, "prefit_steps", 25))
        self.init_sites_from_glm(mu_clip=getattr(config, "ilrs_mu_max", 20.0))
        self.phase1_init_R_safe(
            v_bud=getattr(config, "init_v_bud", 0.25),
            kappa=getattr(config, "init_kappa", 1e2),
            m_eta=getattr(config, "init_m_eta", 0.1),
            clip_c=getattr(config, "init_pearson_clip", 10.0),
            eps_user=getattr(config, "init_eps_user", 1.0),
            max_genes_for_svd=getattr(config, "prefit_max_genes_for_svd", 5000),
        )

    def _site_precision_chunk(
        self,
        n0: int,
        n1: int,
        j0: Optional[int] = None,
        j1: Optional[int] = None,
    ) -> torch.Tensor:
        cols = slice(None) if j0 is None or j1 is None else slice(j0, j1)
        return torch.exp(self.log_lamda_n[n0:n1, cols]).clamp(min=1e-6, max=1e6)

    def _family_for_chunk(self, n0: int, n1: int, j0: int, j1: int) -> Family:
        """Return a family object with entrywise auxiliary parameters sliced.

        Families usually carry scalar or feature-level parameters. Binomial real
        panels can carry an N x D trial-count matrix, which must be sliced with
        Y for chunked likelihood/site updates.
        """
        family = self.family
        for name in ("trials", "size", "shape", "scale"):
            value = getattr(family, name, None)
            if value is None:
                continue
            tensor = torch.as_tensor(value, dtype=self.dtype, device=self.device)
            if tensor.shape == self.Y.shape:
                chunk_family = copy.copy(family)
                setattr(chunk_family, name, tensor[n0:n1, j0:j1])
                return chunk_family
        return family

    def _y_chunk(self, n0: int, n1: int, j0: int, j1: int) -> torch.Tensor:
        y = self.Y[n0:n1, j0:j1]
        return y.to(dtype=self.dtype) if y.dtype != self.dtype else y

    def _quadratic_variance(self, S: torch.Tensor, Rj: torch.Tensor) -> torch.Tensor:
        return torch.einsum("nab,jb,ja->nj", S, Rj, Rj)

    @property
    def expected_factor_scales(self) -> Optional[torch.Tensor]:
        if self.factor_prior != "student_t" or not hasattr(self, "factor_scale_rate"):
            return None
        return self.factor_scale_shape / self.factor_scale_rate

    @torch.no_grad()
    def _apply_loading_anchors(self) -> None:
        if not hasattr(self, "R"):
            return
        if self._anchor_zero_mask is not None:
            self.R.masked_fill_(self._anchor_zero_mask, 0.0)
        if self._anchor_positive_mask is not None:
            values = self.R[self._anchor_positive_mask]
            self.R[self._anchor_positive_mask] = values.clamp_min(0.0)

    def loading_penalty(self) -> torch.Tensor:
        config = self.loading_regularization
        zero = torch.zeros((), dtype=self.dtype, device=self.device)
        if config.kind == "nuclear":
            return (
                config.strength
                / self.d**0.5
                * torch.linalg.svdvals(self.R).sum()
            )
        if config.kind == "l1":
            return config.strength * self.R.abs().sum()
        if config.kind == "group_lasso":
            weights = config.group_weights or [1.0] * len(self._loading_groups)
            value = zero
            for weight, group in zip(weights, self._loading_groups):
                value = value + float(weight) * torch.linalg.vector_norm(self.R[list(group), :], dim=0).sum()
            return config.strength * value
        return zero

    def _elbo_optimization_scale(self) -> float:
        """Scale used by the smooth objective optimized with a loading penalty."""
        if not self.loading_regularization.normalize_elbo_by_observed_entries:
            return 1.0
        observed_entries = int(self.observed_mask.sum().item())
        if observed_entries == 0:
            raise ValueError("cannot normalize the ELBO with no observed entries")
        return 1.0 / observed_entries

    def _update_optimization_objective(self) -> None:
        self.optimization_elbo = self.elbo * self._elbo_optimization_scale()
        self.penalized_objective = self.optimization_elbo - self.loading_penalty()

    def loading_singular_values(self) -> torch.Tensor:
        return torch.linalg.svdvals(self.R)

    def effective_rank(self) -> int:
        _, rank = singular_values_and_rank(
            self.R.detach(), self.loading_regularization.effective_rank_tol
        )
        return rank

    @torch.no_grad()
    def update_ard(self) -> None:
        if self.loading_regularization.kind != "ard":
            return
        config = self.loading_regularization
        self.ard_shape_q.fill_(config.ard_shape + 0.5 * self.d)
        self.ard_rate_q.copy_(config.ard_rate + 0.5 * self.R.square().sum(dim=0))

    @property
    def expected_ard_precision(self) -> Optional[torch.Tensor]:
        if self.loading_regularization.kind != "ard" or not hasattr(self, "ard_rate_q"):
            return None
        return self.ard_shape_q / self.ard_rate_q

    def _ard_elbo(self) -> torch.Tensor:
        if self.loading_regularization.kind != "ard":
            return torch.zeros((), dtype=self.dtype, device=self.device)
        config = self.loading_regularization
        a = self.ard_shape_q.detach()
        b = self.ard_rate_q.detach()
        e_alpha = a / b
        e_log_alpha = torch.digamma(a) - torch.log(b)
        log_p_r = (
            0.5 * self.d * e_log_alpha
            - 0.5 * e_alpha * self.R.square().sum(dim=0)
        ).sum()
        log_p_alpha = (
            config.ard_shape * torch.log(
                torch.as_tensor(config.ard_rate, dtype=self.dtype, device=self.device)
            )
            - torch.lgamma(
                torch.as_tensor(config.ard_shape, dtype=self.dtype, device=self.device)
            )
            + (config.ard_shape - 1.0) * e_log_alpha
            - config.ard_rate * e_alpha
        ).sum()
        entropy_alpha = (
            a - torch.log(b) + torch.lgamma(a) + (1.0 - a) * torch.digamma(a)
        ).sum()
        return log_p_r + log_p_alpha + entropy_alpha

    @torch.no_grad()
    def loading_prox_candidate(
        self, step_size: float, gradient: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Return a proximal loading candidate without changing the model."""
        config = self.loading_regularization
        if config.kind not in {"nuclear", "l1", "group_lasso"}:
            return self.R.detach().clone()
        gradient = self.R.grad if gradient is None else gradient
        if gradient is None:
            raise RuntimeError("R gradient is required for a proximal update")
        # Trainer differentiates the negative ELBO, so ``R.grad`` is the
        # negative smooth-objective gradient.
        z = self.R - float(step_size) * gradient
        tau = float(step_size) * config.strength
        if config.kind == "nuclear":
            tau /= self.d**0.5
            u, s, vh = torch.linalg.svd(z, full_matrices=False)
            return (u * (s - tau).clamp_min(0.0)) @ vh

        if self._anchor_zero_mask is not None:
            z = z.masked_fill(self._anchor_zero_mask, 0.0)
        if self._anchor_positive_mask is not None:
            z = torch.where(self._anchor_positive_mask, z.clamp_min(0.0), z)
        if config.kind == "l1":
            out = z.sign() * (z.abs() - tau).clamp_min(0.0)
        else:
            out = z.clone()
            weights = config.group_weights or [1.0] * len(self._loading_groups)
            for weight, group in zip(weights, self._loading_groups):
                idx = list(group)
                block = z[idx, :]
                norm = torch.linalg.vector_norm(block, dim=0)
                shrink = (1.0 - tau * float(weight) / norm.clamp_min(1e-30)).clamp_min(0.0)
                out[idx, :] = block * shrink
        return out

    @torch.no_grad()
    def apply_loading_prox(self, step_size: float) -> None:
        """Apply one exact proximal map using the current loading gradient."""
        self.R.copy_(self.loading_prox_candidate(step_size))
        self._apply_loading_anchors()

    @torch.no_grad()
    def fixed_q_smooth_loss(self) -> torch.Tensor:
        """Evaluate the smooth loading loss without recomputing local moments."""
        return -self._elbo_optimization_scale() * self.expCondLogProb()

    def _posterior_moments_from_sites(self) -> None:
        Rt_Lambda_R = torch.empty(
            self.N, self.r, self.r, dtype=self.dtype, device=self.device
        )
        row_chunk = min(self.N, self.row_chunk_size)
        feature_chunk = max(1, min(self.d, min(self.rho_chunk_size, 128)))
        for n0 in range(0, self.N, row_chunk):
            n1 = min(self.N, n0 + row_chunk)
            acc = torch.zeros(n1 - n0, self.r, self.r, dtype=self.dtype, device=self.device)
            for j0 in range(0, self.d, feature_chunk):
                j1 = min(self.d, j0 + feature_chunk)
                Rj = self.R[j0:j1, :]
                lam_rows = self._site_precision_chunk(n0, n1, j0, j1)
                lam_rows = lam_rows * self.observed_mask[n0:n1, j0:j1].to(self.dtype)
                weighted_R = lam_rows.unsqueeze(-1) * Rj.unsqueeze(0)
                acc = acc + torch.matmul(Rj.T.unsqueeze(0), weighted_R)
            Rt_Lambda_R[n0:n1, :, :] = acc
        o = self._current_offsets()
        natural = torch.zeros(self.N, self.r, dtype=self.dtype, device=self.device)
        for j0 in range(0, self.d, feature_chunk):
            j1 = min(self.d, j0 + feature_chunk)
            nu_chunk = self.mu_n[:, j0:j1] - o[:, None] - self.X @ self.B[j0:j1, :].T
            lam_chunk = self._site_precision_chunk(0, self.N, j0, j1)
            lam_chunk = lam_chunk * self.observed_mask[:, j0:j1].to(self.dtype)
            natural = natural + (lam_chunk * nu_chunk) @ self.R[j0:j1, :]

        if self.factor_prior == "gaussian":
            prior_precision = torch.ones(self.N, dtype=self.dtype, device=self.device)
            coordinate_steps = 1
            coordinate_tol = 0.0
        else:
            cfg = self.student_t_config
            assert cfg is not None
            prior_precision = self.expected_factor_scales.detach() / cfg.scale_squared
            coordinate_steps = cfg.max_coordinate_steps
            coordinate_tol = cfg.coordinate_tol

        for _ in range(coordinate_steps):
            A = Rt_Lambda_R + prior_precision[:, None, None] * self._I_r
            L = torch.linalg.cholesky(A)
            S = torch.cholesky_inverse(L)
            m = torch.cholesky_solve(natural.unsqueeze(-1), L).squeeze(-1)
            if self.factor_prior == "gaussian":
                break
            cfg = self.student_t_config
            assert cfg is not None
            kappa = m.square().sum(dim=1) + torch.diagonal(S, dim1=1, dim2=2).sum(dim=1)
            new_rate = 0.5 * cfg.df + 0.5 * kappa / cfg.scale_squared
            new_precision = self.factor_scale_shape / new_rate
            new_precision = new_precision / cfg.scale_squared
            change = torch.max(torch.abs(new_precision - prior_precision))
            self.factor_scale_rate = new_rate.detach()
            prior_precision = new_precision.detach()
            if float(change.detach().item()) <= coordinate_tol:
                break
        self.S_n = S
        self.m_n = m

    @torch.no_grad()
    def update_fixed_q(self) -> None:
        self._posterior_moments_from_sites()
        self.S_n = self.S_n.detach()
        self.m_n = self.m_n.detach()

    def _fixed_q_elbo_constants(self) -> tuple[torch.Tensor, torch.Tensor]:
        entropy = 0.5 * torch.sum(torch.logdet(self.S_n))
        if self.factor_prior == "gaussian":
            cross_entropy = 0.5 * (
                torch.sum(torch.diagonal(self.S_n, dim1=1, dim2=2)) + torch.sum(self.m_n**2)
            )
        else:
            cross_entropy = -self._student_factor_prior_elbo()
        return entropy.detach(), cross_entropy.detach()

    def _student_factor_prior_elbo(self) -> torch.Tensor:
        cfg = self.student_t_config
        assert cfg is not None
        a = self.factor_scale_shape.detach()
        b = self.factor_scale_rate.detach()
        e_xi = a / b
        e_log_xi = torch.digamma(a) - torch.log(b)
        kappa = self.m_n.square().sum(dim=1) + torch.diagonal(
            self.S_n, dim1=1, dim2=2
        ).sum(dim=1)
        log_p_u = (
            0.5 * self.r * e_log_xi
            - 0.5 * self.r * torch.log(
                torch.as_tensor(cfg.scale_squared, dtype=self.dtype, device=self.device)
            )
            - 0.5 * e_xi * kappa / cfg.scale_squared
        ).sum()
        half_df = torch.as_tensor(0.5 * cfg.df, dtype=self.dtype, device=self.device)
        log_p_xi = (
            half_df * torch.log(half_df)
            - torch.lgamma(half_df)
            + (half_df - 1.0) * e_log_xi
            - half_df * e_xi
        ).sum()
        entropy_xi = (
            a - torch.log(b) + torch.lgamma(a) + (1.0 - a) * torch.digamma(a)
        ).sum()
        return log_p_u + log_p_xi + entropy_xi

    def compute_elbo(self) -> torch.Tensor:
        self._posterior_moments_from_sites()
        if self.factor_prior == "gaussian":
            self.cross_entropy = 0.5 * (
                torch.sum(torch.diagonal(self.S_n, dim1=1, dim2=2)) + torch.sum(self.m_n**2)
            )
            prior_extra = self._ard_elbo()
        else:
            self.cross_entropy = -self._student_factor_prior_elbo()
            prior_extra = self._ard_elbo()
        self.entropy = 0.5 * torch.sum(torch.logdet(self.S_n))
        self.rho = self.expCondLogProb()
        self.elbo = self.entropy - self.cross_entropy + self.rho + prior_extra
        self._update_optimization_objective()
        return self.elbo

    def evaluate_elbo_fixed_q(self) -> torch.Tensor:
        """Evaluate the complete ELBO using the currently stored, frozen q."""
        self.entropy, self.cross_entropy = self._fixed_q_elbo_constants()
        self.rho = self.expCondLogProb()
        self.elbo = self.entropy - self.cross_entropy + self.rho + self._ard_elbo()
        self._update_optimization_objective()
        return self.elbo

    def compute_elbo_fixed_q(self) -> torch.Tensor:
        self.update_fixed_q()
        return self.evaluate_elbo_fixed_q()

    def expCondLogProb_chunk(
        self,
        j0: int,
        j1: int,
        *,
        track_components: bool = False,
    ) -> torch.Tensor:
        o = self._current_offsets()
        row_chunk = min(self.N, self.row_chunk_size)
        rho = torch.tensor(0.0, dtype=self.dtype, device=self.device)
        sum_linear = 0.0
        sum_bilinear = 0.0
        Rj = self.R[j0:j1, :]
        Rj_t = Rj.T
        Bj_t = self.B[j0:j1, :].T
        for n0 in range(0, self.N, row_chunk):
            n1 = min(self.N, n0 + row_chunk)
            mean = self.X[n0:n1, :] @ Bj_t + self.m_n[n0:n1, :] @ Rj_t + o[n0:n1, None]
            var = self._quadratic_variance(self.S_n[n0:n1, :, :], Rj)
            family = self._family_for_chunk(n0, n1, j0, j1)
            values = family.expected_log_prob(self._y_chunk(n0, n1, j0, j1), mean, var)
            values = values * self.observed_mask[n0:n1, j0:j1]
            rho = rho + values.sum()
            if track_components and self.metrics_tracker is not None:
                sum_linear += mean.sum().item()
                sum_bilinear += var.sum().item()
        if track_components and self.metrics_tracker is not None and self.N * self.d > 0:
            total = self.N * self.d
            self.metrics_tracker.track_conditional_log_prob_components(
                rho.item(), sum_linear / total, sum_bilinear / total
            )
        return rho

    def expCondLogProb(self) -> torch.Tensor:
        chunk = self.rho_chunk_size
        rho = torch.tensor(0.0, dtype=self.dtype, device=self.device)
        for j0 in range(0, self.d, chunk):
            j1 = min(self.d, j0 + chunk)
            rho = rho + self.expCondLogProb_chunk(j0, j1, track_components=False)
        return rho

    def backward_fixed_q_elbo(self) -> torch.Tensor:
        self.update_fixed_q()
        self.entropy, self.cross_entropy = self._fixed_q_elbo_constants()
        objective_scale = self._elbo_optimization_scale()
        rho_total = torch.tensor(0.0, dtype=self.dtype, device=self.device)
        chunk = self.rho_chunk_size
        for j0 in range(0, self.d, chunk):
            j1 = min(self.d, j0 + chunk)
            rho_chunk = self.expCondLogProb_chunk(j0, j1, track_components=False)
            (-(objective_scale * rho_chunk)).backward()
            rho_total = rho_total + rho_chunk.detach()
        self.rho = rho_total
        extra = self._ard_elbo()
        if extra.requires_grad:
            (-(objective_scale * extra)).backward()
        self.elbo = self.entropy - self.cross_entropy + self.rho + extra.detach()
        self._update_optimization_objective()
        return self.elbo

    @torch.no_grad()
    def predict_link_moments(
        self, entries: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return posterior link means and variances, optionally for selected entries."""
        self._posterior_moments_from_sites()
        means = torch.empty(self.N, self.d, dtype=self.dtype, device=self.device)
        variances = torch.empty_like(means)
        o = self._current_offsets()
        for j0 in range(0, self.d, self.rho_chunk_size):
            j1 = min(self.d, j0 + self.rho_chunk_size)
            Rj = self.R[j0:j1]
            means[:, j0:j1] = (
                self.X @ self.B[j0:j1].T + self.m_n @ Rj.T + o[:, None]
            )
            variances[:, j0:j1] = self._quadratic_variance(self.S_n, Rj)
        if entries is None:
            return means, variances
        selection = torch.as_tensor(entries, dtype=torch.bool, device=self.device)
        if selection.shape != self.Y.shape:
            raise ValueError("entries must have the same shape as Y")
        return means[selection], variances[selection]

    @torch.no_grad()
    def predict_response_moments(
        self, entries: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return exact Poisson-lognormal predictive mean and variance."""
        if self.family.name != "poisson":
            raise NotImplementedError(
                "response-scale predictive moments are currently implemented for Poisson"
            )
        mean_link, variance_link = self.predict_link_moments(entries)
        response_mean = torch.exp((mean_link + 0.5 * variance_link).clamp(-30, 30))
        response_variance = response_mean + response_mean.square() * torch.expm1(
            variance_link.clamp(max=30)
        )
        return response_mean, response_variance

    def update_sites_irls(
        self,
        wmin: float = 1e-4,
        wmax: float = 1e4,
        mu_min: float = -20.0,
        mu_max: float = 20.0,
        alpha: float = 0.5,
        XB: Optional[torch.Tensor] = None,
    ) -> None:
        with torch.no_grad():
            self._posterior_moments_from_sites()
            o = self._current_offsets()
            chunk = max(1, min(self.d, min(self.rho_chunk_size, 128)))
            row_chunk = min(self.N, self.row_chunk_size)
            for j0 in range(0, self.d, chunk):
                j1 = min(self.d, j0 + chunk)
                Rj = self.R[j0:j1, :]
                Rj_t = Rj.T
                Bj_t = self.B[j0:j1, :].T
                for n0 in range(0, self.N, row_chunk):
                    n1 = min(self.N, n0 + row_chunk)
                    if XB is not None:
                        XB_j = XB[n0:n1, j0:j1]
                    else:
                        XB_j = self.X[n0:n1, :] @ Bj_t
                    mean = XB_j + self.m_n[n0:n1, :] @ Rj_t + o[n0:n1, None]
                    var = self._quadratic_variance(self.S_n[n0:n1, :, :], Rj)
                    family = self._family_for_chunk(n0, n1, j0, j1)
                    z, precision = family.working_response_precision(
                        self._y_chunk(n0, n1, j0, j1), mean, var
                    )
                    z = z.clamp(mu_min, mu_max)
                    precision = precision.clamp(wmin, wmax)
                    mask = self.observed_mask[n0:n1, j0:j1]
                    z = torch.where(mask, z, self.mu_n[n0:n1, j0:j1])
                    old_precision = self._site_precision_chunk(n0, n1, j0, j1)
                    precision = torch.where(mask, precision, old_precision)
                    old_mu = self.mu_n[n0:n1, j0:j1]
                    old_natural = old_precision * old_mu
                    new_natural = precision * z
                    if alpha < 1.0:
                        lamda_blend = (
                            (1.0 - alpha) * old_precision + alpha * precision
                        ).clamp_min(1e-8)
                        natural_blend = (1.0 - alpha) * old_natural + alpha * new_natural
                        self.mu_n[n0:n1, j0:j1].copy_(
                            (natural_blend / lamda_blend).clamp(mu_min, mu_max)
                        )
                        self.log_lamda_n[n0:n1, j0:j1].copy_(
                            torch.log(lamda_blend)
                        )
                    else:
                        self.mu_n[n0:n1, j0:j1].copy_(z)
                        self.log_lamda_n[n0:n1, j0:j1].copy_(
                            torch.log(precision.clamp_min(1e-8))
                        )

    def update_sites_ep(
        self,
        wmin: float = 1e-4,
        wmax: float = 1e4,
        mu_min: float = -20.0,
        mu_max: float = 20.0,
        alpha: float = 0.5,
        XB: Optional[torch.Tensor] = None,
    ) -> None:
        with torch.no_grad():
            self._posterior_moments_from_sites()
            o = self._current_offsets()
            chunk = max(1, min(self.d, min(self.rho_chunk_size, 128)))
            row_chunk = min(self.N, self.row_chunk_size)
            quadrature_points = int(getattr(self.family, "quadrature_points", 15))
            for j0 in range(0, self.d, chunk):
                j1 = min(self.d, j0 + chunk)
                Rj = self.R[j0:j1, :]
                Rj_t = Rj.T
                Bj_t = self.B[j0:j1, :].T
                for n0 in range(0, self.N, row_chunk):
                    n1 = min(self.N, n0 + row_chunk)
                    if XB is not None:
                        XB_j = XB[n0:n1, j0:j1]
                    else:
                        XB_j = self.X[n0:n1, :] @ Bj_t
                    mean = XB_j + self.m_n[n0:n1, :] @ Rj_t + o[n0:n1, None]
                    var = self._quadratic_variance(self.S_n[n0:n1, :, :], Rj)
                    old_precision = self._site_precision_chunk(n0, n1, j0, j1)
                    old_mu = self.mu_n[n0:n1, j0:j1]
                    family = self._family_for_chunk(n0, n1, j0, j1)
                    new_mu, new_precision, valid = family.ep_site_update(
                        self._y_chunk(n0, n1, j0, j1),
                        mean,
                        var,
                        old_mu,
                        old_precision,
                        quadrature_points=quadrature_points,
                    )
                    new_precision = new_precision.clamp(wmin, wmax)
                    old_natural = old_precision * old_mu
                    new_natural = new_precision * new_mu
                    damped_precision = (
                        (1.0 - alpha) * old_precision + alpha * new_precision
                    ).clamp(wmin, wmax)
                    damped_natural = (1.0 - alpha) * old_natural + alpha * new_natural
                    damped_mu = (damped_natural / damped_precision.clamp_min(1e-8)).clamp(
                        mu_min, mu_max
                    )
                    mask = self.observed_mask[n0:n1, j0:j1] & valid
                    self.mu_n[n0:n1, j0:j1].copy_(torch.where(mask, damped_mu, old_mu))
                    self.log_lamda_n[n0:n1, j0:j1].copy_(
                        torch.log(torch.where(mask, damped_precision, old_precision).clamp_min(1e-8))
                    )

    def update_sites_natural_grad(
        self,
        wmin: float = 1e-4,
        wmax: float = 1e4,
        mu_min: float = -20.0,
        mu_max: float = 20.0,
        alpha: float = 0.5,
        XB: Optional[torch.Tensor] = None,
    ) -> None:
        del XB
        self.mu_n.requires_grad_(True)
        self.log_lamda_n.requires_grad_(True)
        elbo = self.compute_elbo()
        grad_mu, grad_log_lamda = torch.autograd.grad(
            elbo,
            (self.mu_n, self.log_lamda_n),
            retain_graph=False,
            create_graph=False,
        )
        with torch.no_grad():
            lamda = self._site_precision_chunk(0, self.N).clamp(wmin, wmax)
            grad_lambda = grad_log_lamda / lamda.clamp_min(1e-8)
            proposed_mu = (self.mu_n + alpha * grad_mu / lamda.clamp_min(1e-8)).clamp(
                mu_min, mu_max
            )
            proposed_lamda = (lamda + alpha * 2.0 * lamda.square() * grad_lambda).clamp(
                wmin, wmax
            )
            mask = self.observed_mask & torch.isfinite(proposed_mu) & torch.isfinite(proposed_lamda)
            self.mu_n.copy_(torch.where(mask, proposed_mu, self.mu_n))
            self.log_lamda_n.copy_(torch.where(mask, proposed_lamda, lamda).clamp_min(1e-8).log())
        self.mu_n.requires_grad_(False)
        self.log_lamda_n.requires_grad_(False)

    def save_compact_summary(self, filename: str = "summary.json") -> str:
        with torch.no_grad():
            if hasattr(self, "compute_elbo_fixed_q"):
                self.compute_elbo_fixed_q()
            else:
                self.compute_elbo()
        observed = self.observed_mask.sum().item()
        summary = {
            "model_class": self.__class__.__name__,
            "family": self.family.name,
            "N": self.N,
            "d": self.d,
            "Q": self.Q,
            "r": self.r,
            "factor_prior": self.factor_prior,
            "loading_regularization": self.loading_regularization.kind,
            "effective_rank": self.effective_rank(),
            "observed_entries": observed,
            "elbo": float(self.elbo.detach().cpu()),
            "loading_penalty_value": float(self.loading_penalty().detach().cpu()),
            "penalized_objective": float(self.penalized_objective.detach().cpu()),
            "rho": float(self.rho.detach().cpu()),
            "entropy": float(self.entropy.detach().cpu()),
            "cross_entropy": float(self.cross_entropy.detach().cpu()),
            "elbo_per_observed": float(self.elbo.detach().cpu()) / max(observed, 1.0),
        }
        path = Path(self.run_dir) / filename
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return str(path.resolve())
