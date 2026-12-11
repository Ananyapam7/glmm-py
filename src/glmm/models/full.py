"""Full d-dimensional mGLMM with low-rank-plus-diagonal covariance."""

from __future__ import annotations

from typing import Any, Optional, Union

import torch

from glmm.models.factor import FactorGLMM
from glmm.models.families import Family
from glmm.models.extensions import LoadingRegularizationConfig, StudentTConfig


class FullGLMM(FactorGLMM):
    """Full ``d``-dimensional mGLMM.

    Unlike :class:`FactorGLMM`, whose variational latent variable has dimension
    ``r``, this model places a Gaussian prior directly on the ``d`` link-scale
    predictors::

        eta_n ~ N(mu + B x_n + o_n, Sigma)
        Sigma = R R.T + diag(D)

    Gaussian likelihood sites produce a full ``d``-dimensional posterior.  Its
    covariance is retained as a diagonal-plus-low-rank representation, avoiding
    an ``N x d x d`` allocation.  ``S_n_diag`` contains its marginal variances.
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
        residual_prior: str = "gaussian",
        student_t_config: Optional[StudentTConfig] = None,
        loading_regularization: Optional[LoadingRegularizationConfig] = None,
        device: Optional[Union[torch.device, str]] = None,
        dtype: torch.dtype = torch.float32,
        output_dir: Optional[str] = None,
        run_name: Optional[str] = None,
        rho_chunk_size: Optional[int] = 2048,
        row_chunk_size: Optional[int] = 64,
    ) -> None:
        super().__init__(
            Y,
            X,
            r,
            family=family,
            family_kwargs=family_kwargs,
            observed_mask=observed_mask,
            loading_regularization=loading_regularization,
            device=device,
            dtype=dtype,
            output_dir=output_dir,
            run_name=run_name,
            rho_chunk_size=rho_chunk_size,
            row_chunk_size=row_chunk_size,
        )
        self._I_rank = torch.eye(self.r, dtype=self.dtype, device=self.device)
        self.residual_prior = residual_prior.lower().replace("-", "_")
        if self.residual_prior not in {"gaussian", "student_t"}:
            raise ValueError("residual_prior must be 'gaussian' or 'student_t'")
        if self.residual_prior == "student_t" and student_t_config is None:
            raise ValueError("student_t_config is required for Student-t residuals")
        self.residual_student_t_config = student_t_config

    def init_model_params(
        self,
        B: Optional[Union[torch.Tensor, Any]] = None,
        R: Optional[Union[torch.Tensor, Any]] = None,
        D: Optional[Union[torch.Tensor, Any]] = None,
        mu: Optional[Union[torch.Tensor, Any]] = None,
        o_init: Optional[Union[torch.Tensor, Any]] = None,
        *,
        learn_offsets: bool = True,
        center_offsets: bool = True,
        init_scale_B: float = 0.01,
        init_scale_R: float = 0.01,
        init_D: float = 1.0,
    ) -> None:
        initialize_offsets = o_init is None
        inherited_o_init = (
            torch.zeros(self.N, dtype=self.dtype, device=self.device)
            if initialize_offsets
            else o_init
        )
        super().init_model_params(
            B=B,
            R=R,
            o_init=inherited_o_init,
            learn_offsets=learn_offsets,
            center_offsets=center_offsets,
            init_scale_B=init_scale_B,
            init_scale_R=init_scale_R,
        )
        if D is None:
            D_tensor = torch.full((self.d,), init_D, dtype=self.dtype, device=self.device)
        else:
            D_tensor = torch.as_tensor(D, dtype=self.dtype, device=self.device)
        if D_tensor.shape != (self.d,) or not torch.all(D_tensor > 0):
            raise ValueError("D must be a positive vector with shape (d,)")
        if mu is None:
            mu_tensor = torch.zeros(self.d, dtype=self.dtype, device=self.device)
        else:
            mu_tensor = torch.as_tensor(mu, dtype=self.dtype, device=self.device)
        if mu_tensor.shape != (self.d,):
            raise ValueError("mu must have shape (d,)")
        self.log_D_diag = D_tensor.log().detach().clone().requires_grad_(True)
        self.mu = mu_tensor.detach().clone().requires_grad_(True)
        if self.residual_prior == "student_t":
            cfg = self.residual_student_t_config
            assert cfg is not None
            self.residual_scale_shape = torch.full(
                (self.N,), 0.5 * (cfg.df + self.d), dtype=self.dtype, device=self.device
            )
            self.residual_scale_rate = torch.full(
                (self.N,), 0.5 * cfg.df, dtype=self.dtype, device=self.device
            )
        if initialize_offsets:
            with torch.no_grad():
                self.o.copy_(self._compute_full_initial_offsets())

    def _compute_full_initial_offsets(self, eps: float = 1e-8) -> torch.Tensor:
        if self.family.name != "poisson":
            return torch.zeros(self.N, dtype=self.dtype, device=self.device)
        prior_variance = self.D + self.R.square().sum(dim=1)
        base = self.X @ self.B.T + self.mu[None, :] + 0.5 * prior_variance[None, :]
        mask = self.observed_mask.to(self.dtype)
        denominator = (torch.exp(base.clamp(-30, 30)) * mask).sum(dim=1).clamp_min(eps)
        numerator = (self.Y.to(self.dtype) * mask).sum(dim=1).clamp_min(eps)
        offsets = numerator.log() - denominator.log()
        return offsets - offsets.mean() if self.center_offsets else offsets

    @property
    def D(self) -> torch.Tensor:
        """Positive diagonal of the prior covariance."""
        return torch.exp(self.log_D_diag).clamp(min=1e-6, max=1e6)

    @property
    def Sigma(self) -> torch.Tensor:
        """Materialized prior covariance; intended for inspection/testing."""
        return self.R @ self.R.T + torch.diag(self.D)

    def _prior_mean(self) -> torch.Tensor:
        return self.X @ self.B.T + self.mu[None, :] + self._current_offsets()[:, None]

    def _posterior_moments_from_sites(self) -> None:
        if self.residual_prior == "student_t":
            self._student_residual_posterior_moments()
            return
        # Sigma^-1 = diag(D^-1) - U C U.T, where
        # U = D^-1 R and C^-1 = I + R.T D^-1 R.
        D = self.D
        D_inv = D.reciprocal()
        U = D_inv[:, None] * self.R
        C_inv = self._I_rank + self.R.T @ U
        C = torch.linalg.inv(C_inv)

        lam = self._site_precision_chunk(0, self.N)
        lam = lam * self.observed_mask.to(self.dtype)
        G = (lam + D_inv[None, :]).reciprocal()
        V = G[:, :, None] * U[None, :, :]
        H = torch.einsum("dr,nds->nrs", U, V)
        K = C_inv[None, :, :] - H
        Lk = torch.linalg.cholesky(K)
        K_inv = torch.cholesky_inverse(Lk)

        h = self._prior_mean()
        sigma_inv_h = D_inv[None, :] * h - (h @ U) @ C @ U.T
        natural = lam * self.mu_n + sigma_inv_h
        G_natural = G * natural
        correction = torch.einsum(
            "ndr,nrs,ns->nd", V, K_inv, torch.einsum("ndr,nd->nr", V, natural)
        )
        self.m_n = G_natural + correction
        self.S_n_diag = G + torch.einsum("ndr,nrs,nds->nd", V, K_inv, V)

        # Compact full covariance representation S_n = diag(G_n) + V_n K_n^-1 V_n.T.
        self.S_n_base_diag = G
        self.S_n_factor = V
        self.S_n_core = K_inv
        self._posterior_H = H
        self._posterior_logdet = (
            torch.log(G).sum(dim=1)
            + torch.linalg.slogdet(C_inv).logabsdet
            - 2.0 * torch.log(torch.diagonal(Lk, dim1=-2, dim2=-1)).sum(dim=1)
        )

    @property
    def expected_residual_scales(self) -> Optional[torch.Tensor]:
        if self.residual_prior != "student_t" or not hasattr(self, "residual_scale_rate"):
            return None
        return self.residual_scale_shape / self.residual_scale_rate

    def _student_residual_delta(self) -> torch.Tensor:
        mean_e = self.m_v_n - self.m_u_n @ self.R.T
        var_e = (
            self.S_vv_n
            + torch.einsum("dr,nrs,es->nde", self.R, self.S_uu_n, self.R)
            - torch.einsum("ndr,er->nde", self.S_vu_n, self.R)
            - torch.einsum("dr,nre->nde", self.R, self.S_uv_n)
        )
        return (mean_e.square() / self.D[None, :]).sum(dim=1) + torch.einsum(
            "nii,i->n", var_e, self.D.reciprocal()
        )

    def _student_residual_posterior_moments(self) -> None:
        cfg = self.residual_student_t_config
        assert cfg is not None
        lam = self._site_precision_chunk(0, self.N)
        lam = lam * self.observed_mask.to(self.dtype)
        nu = self.mu_n - self._prior_mean()
        omega = self.expected_residual_scales.detach() / cfg.scale_squared
        D_inv = self.D.reciprocal()
        joint_dim = self.r + self.d
        eye_r = torch.eye(self.r, dtype=self.dtype, device=self.device)
        means = None
        covariances = None
        for _ in range(cfg.max_coordinate_steps):
            J = torch.zeros(
                self.N, joint_dim, joint_dim, dtype=self.dtype, device=self.device
            )
            weighted_R = D_inv[:, None] * self.R
            J[:, : self.r, : self.r] = (
                eye_r[None, :, :]
                + omega[:, None, None] * (self.R.T @ weighted_R)[None, :, :]
            )
            cross = -omega[:, None, None] * (self.R.T * D_inv[None, :])[None, :, :]
            J[:, : self.r, self.r :] = cross
            J[:, self.r :, : self.r] = cross.transpose(1, 2)
            diagonal = lam + omega[:, None] * D_inv[None, :]
            J[:, self.r :, self.r :] = torch.diag_embed(diagonal)
            natural = torch.zeros(
                self.N, joint_dim, dtype=self.dtype, device=self.device
            )
            natural[:, self.r :] = lam * nu
            L = torch.linalg.cholesky(J)
            covariances = torch.cholesky_inverse(L)
            means = torch.cholesky_solve(natural.unsqueeze(-1), L).squeeze(-1)
            self.m_u_n = means[:, : self.r]
            self.m_v_n = means[:, self.r :]
            self.S_uu_n = covariances[:, : self.r, : self.r]
            self.S_uv_n = covariances[:, : self.r, self.r :]
            self.S_vu_n = covariances[:, self.r :, : self.r]
            self.S_vv_n = covariances[:, self.r :, self.r :]
            delta = self._student_residual_delta()
            new_rate = 0.5 * (cfg.df + delta / cfg.scale_squared)
            new_omega = self.residual_scale_shape / new_rate
            new_omega = new_omega / cfg.scale_squared
            change = torch.max(torch.abs(new_omega - omega))
            self.residual_scale_rate = new_rate.detach()
            omega = new_omega.detach()
            if float(change.detach().item()) <= cfg.coordinate_tol:
                break
        assert means is not None and covariances is not None
        self.m_n = self._prior_mean() + self.m_v_n
        self.S_n_diag = torch.diagonal(self.S_vv_n, dim1=1, dim2=2)
        self._posterior_logdet = torch.linalg.slogdet(covariances).logabsdet

    def _student_residual_prior_elbo(self) -> torch.Tensor:
        cfg = self.residual_student_t_config
        assert cfg is not None
        a = self.residual_scale_shape.detach()
        b = self.residual_scale_rate.detach()
        e_omega = a / b
        e_log_omega = torch.digamma(a) - torch.log(b)
        eu2 = self.m_u_n.square().sum(dim=1) + torch.diagonal(
            self.S_uu_n, dim1=1, dim2=2
        ).sum(dim=1)
        delta = self._student_residual_delta()
        log_p_u = -0.5 * eu2.sum()
        log_p_v = (
            0.5 * self.d * e_log_omega
            - 0.5 * torch.log(self.D).sum()
            - 0.5 * self.d * torch.log(
                torch.as_tensor(cfg.scale_squared, dtype=self.dtype, device=self.device)
            )
            - 0.5 * e_omega * delta / cfg.scale_squared
        ).sum()
        half_df = torch.as_tensor(0.5 * cfg.df, dtype=self.dtype, device=self.device)
        log_p_omega = (
            half_df * torch.log(half_df)
            - torch.lgamma(half_df)
            + (half_df - 1.0) * e_log_omega
            - half_df * e_omega
        ).sum()
        entropy_omega = (
            a - torch.log(b) + torch.lgamma(a) + (1.0 - a) * torch.digamma(a)
        ).sum()
        return log_p_u + log_p_v + log_p_omega + entropy_omega

    def posterior_covariance(self, index: int) -> torch.Tensor:
        """Materialize one sample's full ``d x d`` posterior covariance."""
        if self.residual_prior == "student_t":
            return self.S_vv_n[index]
        G = self.S_n_base_diag[index]
        V = self.S_n_factor[index]
        return torch.diag(G) + V @ self.S_n_core[index] @ V.T

    def _cross_entropy_current_prior(self) -> torch.Tensor:
        if self.residual_prior == "student_t":
            return -self._student_residual_prior_elbo()
        D_inv = self.D.reciprocal()
        U = D_inv[:, None] * self.R
        C_inv = self._I_rank + self.R.T @ U
        C = torch.linalg.inv(C_inv)
        logdet_sigma = torch.log(self.D).sum() + torch.linalg.slogdet(C_inv).logabsdet

        # q covariance may be attached (ordinary ELBO) or detached (fixed-q ELBO).
        G = self.S_n_base_diag
        V = self.S_n_factor
        K_inv = self.S_n_core
        diag_S = self.S_n_diag
        first = (diag_S * D_inv[None, :]).sum(dim=1)
        Ut_diagG_U = torch.einsum("dr,nd,ds->nrs", U, G, U)
        VtU = torch.einsum("ndr,ds->nrs", V, U)
        Ut_lowrank_U = torch.einsum("nri,nij,njs->nrs", VtU.transpose(1, 2), K_inv, VtU)
        trace_term = first - torch.einsum("rs,nsr->n", C, Ut_diagG_U + Ut_lowrank_U)

        delta = self._prior_mean() - self.m_n
        projected = delta @ U
        quadratic = (delta.square() * D_inv[None, :]).sum(dim=1) - torch.einsum(
            "nr,rs,ns->n", projected, C, projected
        )
        return 0.5 * (self.N * logdet_sigma + trace_term.sum() + quadratic.sum())

    def expCondLogProb_chunk(self, j0: int, j1: int, *, track_components: bool = False) -> torch.Tensor:
        mean = (
            self._prior_mean()[:, j0:j1] + self.m_v_n[:, j0:j1]
            if self.residual_prior == "student_t"
            else self.m_n[:, j0:j1]
        )
        values = self.family.expected_log_prob(
            self._y_chunk(0, self.N, j0, j1),
            mean,
            self.S_n_diag[:, j0:j1],
        )
        return (values * self.observed_mask[:, j0:j1]).sum()

    @torch.no_grad()
    def predict_link_moments(
        self, entries: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._posterior_moments_from_sites()
        if entries is None:
            return self.m_n, self.S_n_diag
        selection = torch.as_tensor(entries, dtype=torch.bool, device=self.device)
        if selection.shape != self.Y.shape:
            raise ValueError("entries must have the same shape as Y")
        return self.m_n[selection], self.S_n_diag[selection]

    def compute_elbo(self) -> torch.Tensor:
        self._posterior_moments_from_sites()
        self.entropy = 0.5 * self._posterior_logdet.sum()
        self.cross_entropy = self._cross_entropy_current_prior()
        self.rho = self.expCondLogProb()
        self.elbo = self.entropy - self.cross_entropy + self.rho + self._ard_elbo()
        self._update_optimization_objective()
        return self.elbo

    @torch.no_grad()
    def update_fixed_q(self) -> None:
        self._posterior_moments_from_sites()
        names = ["m_n", "S_n_diag", "_posterior_logdet"]
        if self.residual_prior == "student_t":
            names.extend(
                [
                    "m_u_n", "m_v_n", "S_uu_n", "S_uv_n", "S_vu_n", "S_vv_n",
                    "residual_scale_rate",
                ]
            )
        else:
            names.extend(["S_n_base_diag", "S_n_factor", "S_n_core"])
        for name in names:
            setattr(self, name, getattr(self, name).detach())

    def evaluate_elbo_fixed_q(self) -> torch.Tensor:
        """Evaluate the complete ELBO using the currently stored, frozen q."""
        self.entropy = 0.5 * self._posterior_logdet.sum()
        self.cross_entropy = self._cross_entropy_current_prior()
        self.rho = self.expCondLogProb()
        self.elbo = self.entropy - self.cross_entropy + self.rho + self._ard_elbo()
        self._update_optimization_objective()
        return self.elbo

    def compute_elbo_fixed_q(self) -> torch.Tensor:
        self.update_fixed_q()
        return self.evaluate_elbo_fixed_q()

    @torch.no_grad()
    def fixed_q_smooth_loss(self) -> torch.Tensor:
        """Evaluate negative smooth ELBO at the stored q and current loadings."""
        smooth_elbo = -self._cross_entropy_current_prior() + self.expCondLogProb()
        return -self._elbo_optimization_scale() * smooth_elbo

    def backward_fixed_q_elbo(self) -> torch.Tensor:
        elbo = self.compute_elbo_fixed_q()
        (-self.optimization_elbo).backward()
        return elbo

    def update_sites_irls(
        self,
        wmin: float = 1e-4,
        wmax: float = 1e4,
        mu_min: float = -20.0,
        mu_max: float = 20.0,
        alpha: float = 0.5,
        XB: Optional[torch.Tensor] = None,
    ) -> None:
        del XB
        with torch.no_grad():
            self._posterior_moments_from_sites()
            z, precision = self.family.working_response_precision(
                self.Y.to(self.dtype), self.m_n, self.S_n_diag
            )
            z = z.clamp(mu_min, mu_max)
            precision = precision.clamp(wmin, wmax)
            mask = self.observed_mask
            old_precision = self._site_precision_chunk(0, self.N)
            z = torch.where(mask, z, self.mu_n)
            precision = torch.where(mask, precision, old_precision)
            old_natural = old_precision * self.mu_n
            new_natural = precision * z
            blended = ((1.0 - alpha) * old_precision + alpha * precision).clamp_min(1e-8)
            natural_blend = (1.0 - alpha) * old_natural + alpha * new_natural
            self.mu_n.copy_((natural_blend / blended).clamp(mu_min, mu_max))
            self.log_lamda_n.copy_(blended.log())

    def update_sites_ep(
        self,
        wmin: float = 1e-4,
        wmax: float = 1e4,
        mu_min: float = -20.0,
        mu_max: float = 20.0,
        alpha: float = 0.5,
        XB: Optional[torch.Tensor] = None,
    ) -> None:
        del XB
        with torch.no_grad():
            self._posterior_moments_from_sites()
            old_precision = self._site_precision_chunk(0, self.N)
            old_mu = self.mu_n
            quadrature_points = int(getattr(self.family, "quadrature_points", 15))
            new_mu, new_precision, valid = self.family.ep_site_update(
                self.Y.to(self.dtype),
                self.m_n,
                self.S_n_diag,
                old_mu,
                old_precision,
                quadrature_points=quadrature_points,
            )
            new_precision = new_precision.clamp(wmin, wmax)
            old_natural = old_precision * old_mu
            new_natural = new_precision * new_mu
            damped_precision = ((1.0 - alpha) * old_precision + alpha * new_precision).clamp(
                wmin, wmax
            )
            damped_natural = (1.0 - alpha) * old_natural + alpha * new_natural
            damped_mu = (damped_natural / damped_precision.clamp_min(1e-8)).clamp(
                mu_min, mu_max
            )
            mask = self.observed_mask & valid
            self.mu_n.copy_(torch.where(mask, damped_mu, old_mu))
            self.log_lamda_n.copy_(
                torch.where(mask, damped_precision, old_precision).clamp_min(1e-8).log()
            )

    def save_compact_summary(self, filename: str = "summary.json") -> str:
        path = super().save_compact_summary(filename)
        return path


# Explicit alias for users searching by latent dimensionality.
FullDGLMM = FullGLMM
