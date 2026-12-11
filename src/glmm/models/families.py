"""Response-family definitions for Gaussian-site factor GLMMs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F


TensorLike = Union[torch.Tensor, Any]


def _as_param(
    value: TensorLike,
    *,
    like: torch.Tensor,
    name: str,
) -> torch.Tensor:
    out = torch.as_tensor(value, dtype=like.dtype, device=like.device)
    if out.ndim == 0:
        return out
    if out.shape != like.shape and out.shape != like.shape[1:]:
        raise ValueError(
            f"{name} must be scalar, shape {tuple(like.shape)}, "
            f"or shape {tuple(like.shape[1:])}; got {tuple(out.shape)}"
        )
    return out


@dataclass
class Family:
    """Base class for response likelihoods.

    Methods drop parameter-free constants because the training objective only
    needs terms depending on the linear predictor.
    """

    name: str
    min_precision: float = 1e-4
    max_precision: float = 1e4
    eta_min: float = -30.0
    eta_max: float = 30.0

    def init_mu(self, y: torch.Tensor) -> torch.Tensor:
        return torch.log1p(y).clamp(-3.0, 3.0)

    def init_log_precision(self, y: torch.Tensor) -> torch.Tensor:
        return (0.01 * torch.log1p(y)).clamp(-1.0, 2.0)

    def expected_log_prob(
        self,
        y: torch.Tensor,
        mean: torch.Tensor,
        var: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError

    def log_prob_link(self, y: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
        """Log likelihood as a function of link-scale eta, up to constants."""
        raise NotImplementedError

    def working_response_precision(
        self,
        y: torch.Tensor,
        mean: torch.Tensor,
        var: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return IRLS working response and positive precision."""
        mean_req = mean.detach().requires_grad_(True)
        objective = self.expected_log_prob(y.detach(), mean_req, var.detach()).sum()
        (grad,) = torch.autograd.grad(objective, mean_req, create_graph=True)
        (hess,) = torch.autograd.grad(grad.sum(), mean_req)
        precision = (-hess).clamp(self.min_precision, self.max_precision)
        z = mean_req.detach() + grad.detach() / precision.clamp_min(1e-8)
        return z, precision

    def ep_site_update(
        self,
        y: torch.Tensor,
        mean: torch.Tensor,
        var: torch.Tensor,
        site_mean: torch.Tensor,
        site_precision: torch.Tensor,
        *,
        quadrature_points: int = 15,
        tau_floor: float = 1e-8,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return EP moment-matched site mean, precision, and valid-update mask."""
        nodes_np, weights_np = np.polynomial.hermite.hermgauss(quadrature_points)
        nodes = torch.as_tensor(nodes_np, dtype=mean.dtype, device=mean.device)
        log_weights = torch.log(torch.as_tensor(weights_np, dtype=mean.dtype, device=mean.device))

        v = var.clamp_min(tau_floor)
        tau = v.reciprocal()
        tau_cav = tau - site_precision
        valid = tau_cav > tau_floor
        tau_cav_safe = torch.where(valid, tau_cav, torch.ones_like(tau_cav))
        r_cav = mean / v - site_precision * site_mean
        m_cav = r_cav / tau_cav_safe
        v_cav = tau_cav_safe.reciprocal()

        eta = m_cav.unsqueeze(-1) + torch.sqrt(2.0 * v_cav).unsqueeze(-1) * nodes
        log_likelihood = self.log_prob_link(y, eta)
        log_weighted = log_likelihood + log_weights
        log_norm = torch.logsumexp(log_weighted, dim=-1, keepdim=True)
        probs = torch.exp(log_weighted - log_norm)
        tilted_mean = (probs * eta).sum(dim=-1)
        centered = eta - tilted_mean.unsqueeze(-1)
        tilted_var = (probs * centered.square()).sum(dim=-1).clamp_min(tau_floor)

        precision_new = tilted_var.reciprocal() - tau_cav_safe
        valid = valid & torch.isfinite(precision_new) & (precision_new > self.min_precision)
        precision_safe = torch.where(valid, precision_new, torch.ones_like(precision_new))
        natural_mean_new = tilted_mean / tilted_var - r_cav
        site_mean_new = natural_mean_new / precision_safe
        return site_mean_new, precision_new.clamp(self.min_precision, self.max_precision), valid


@dataclass
class QuadratureFamily(Family):
    """Base class for families evaluated by Gauss-Hermite quadrature."""

    quadrature_points: int = 15
    quadrature_chunk_size: int = 5

    def _log_prob_link(self, y: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def log_prob_link(self, y: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
        return self._log_prob_link(y.unsqueeze(-1), eta)

    def expected_log_prob(
        self,
        y: torch.Tensor,
        mean: torch.Tensor,
        var: torch.Tensor,
    ) -> torch.Tensor:
        nodes_np, weights_np = np.polynomial.hermite.hermgauss(self.quadrature_points)
        nodes = torch.as_tensor(nodes_np, dtype=mean.dtype, device=mean.device)
        weights = torch.as_tensor(weights_np, dtype=mean.dtype, device=mean.device)
        scale = torch.sqrt(2.0 * var.clamp_min(0.0)).unsqueeze(-1)
        y_expanded = y.unsqueeze(-1)
        out = torch.zeros_like(mean)
        chunk = self.quadrature_chunk_size if self.quadrature_chunk_size > 0 else self.quadrature_points
        for q0 in range(0, self.quadrature_points, chunk):
            q1 = min(self.quadrature_points, q0 + chunk)
            eta = mean.unsqueeze(-1) + scale * nodes[q0:q1]
            values = self._log_prob_link(y_expanded, eta)
            out = out + (values * weights[q0:q1]).sum(dim=-1)
        return out / np.sqrt(np.pi)

    def _sigmoid_moments(
        self,
        mean: torch.Tensor,
        var: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return E[sigmoid(eta)] and E[sigmoid(eta)(1-sigmoid(eta))].

        The expectation is over eta ~ N(mean, var) and uses the same
        Gauss-Hermite rule as expected_log_prob.
        """
        nodes_np, weights_np = np.polynomial.hermite.hermgauss(self.quadrature_points)
        nodes = torch.as_tensor(nodes_np, dtype=mean.dtype, device=mean.device)
        weights = torch.as_tensor(weights_np, dtype=mean.dtype, device=mean.device)
        scale = torch.sqrt(2.0 * var.clamp_min(0.0)).unsqueeze(-1)
        es = torch.zeros_like(mean)
        ew = torch.zeros_like(mean)
        chunk = self.quadrature_chunk_size if self.quadrature_chunk_size > 0 else self.quadrature_points
        for q0 in range(0, self.quadrature_points, chunk):
            q1 = min(self.quadrature_points, q0 + chunk)
            eta = mean.unsqueeze(-1) + scale * nodes[q0:q1]
            p = torch.sigmoid(eta)
            w = weights[q0:q1]
            es = es + (p * w).sum(dim=-1)
            ew = ew + (p * (1.0 - p) * w).sum(dim=-1)
        normalizer = np.sqrt(np.pi)
        return es / normalizer, ew / normalizer


@dataclass
class CanonicalExponentialFamily(QuadratureFamily):
    """Generic canonical exponential-family adapter.

    Supports likelihoods of the form ``log p(y | eta) = y * eta - psi(eta) + c(y)``.
    The user supplies the log-partition function ``psi`` and its first two
    derivatives. This matches the generic row in Appendix B.
    """

    psi: Callable[[torch.Tensor], torch.Tensor] = lambda eta: torch.exp(eta)
    psi_prime: Callable[[torch.Tensor], torch.Tensor] = lambda eta: torch.exp(eta)
    psi_second: Callable[[torch.Tensor], torch.Tensor] = lambda eta: torch.exp(eta)
    name: str = "canonical_exponential"

    def init_mu(self, y: torch.Tensor) -> torch.Tensor:
        return super().init_mu(y)

    def init_log_precision(self, y: torch.Tensor) -> torch.Tensor:
        return super().init_log_precision(y)

    def expected_log_prob(
        self,
        y: torch.Tensor,
        mean: torch.Tensor,
        var: torch.Tensor,
    ) -> torch.Tensor:
        psi_expectation = self._quadrature_expectation(mean, var, self.psi)
        return y * mean - psi_expectation

    def log_prob_link(self, y: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
        return y.unsqueeze(-1).to(dtype=eta.dtype) * eta - self.psi(eta)

    def working_response_precision(
        self,
        y: torch.Tensor,
        mean: torch.Tensor,
        var: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        score = self._quadrature_expectation(mean, var, self.psi_prime)
        info = self._quadrature_expectation(mean, var, self.psi_second)
        precision = info.clamp(self.min_precision, self.max_precision)
        z = mean + (y - score) / precision.clamp_min(1e-8)
        return z, precision

    def _quadrature_expectation(
        self,
        mean: torch.Tensor,
        var: torch.Tensor,
        func: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        nodes_np, weights_np = np.polynomial.hermite.hermgauss(self.quadrature_points)
        nodes = torch.as_tensor(nodes_np, dtype=mean.dtype, device=mean.device)
        weights = torch.as_tensor(weights_np, dtype=mean.dtype, device=mean.device)
        scale = torch.sqrt(2.0 * var.clamp_min(0.0)).unsqueeze(-1)
        out = torch.zeros_like(mean)
        chunk = self.quadrature_chunk_size if self.quadrature_chunk_size > 0 else self.quadrature_points
        for q0 in range(0, self.quadrature_points, chunk):
            q1 = min(self.quadrature_points, q0 + chunk)
            eta = mean.unsqueeze(-1) + scale * nodes[q0:q1]
            values = func(eta)
            out = out + (values * weights[q0:q1]).sum(dim=-1)
        return out / np.sqrt(np.pi)


@dataclass
class PoissonFamily(Family):
    name: str = "poisson"

    def init_mu(self, y: torch.Tensor) -> torch.Tensor:
        return (0.2 * torch.log1p(y)).clamp(-3.0, 3.0)

    def init_log_precision(self, y: torch.Tensor) -> torch.Tensor:
        return (0.01 * torch.log1p(y)).clamp(-1.0, 2.0)

    def expected_log_prob(
        self,
        y: torch.Tensor,
        mean: torch.Tensor,
        var: torch.Tensor,
    ) -> torch.Tensor:
        return y * mean - torch.exp((mean + 0.5 * var).clamp(self.eta_min, self.eta_max))

    def log_prob_link(self, y: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
        return y.unsqueeze(-1).to(dtype=eta.dtype) * eta - torch.exp(
            eta.clamp(self.eta_min, self.eta_max)
        )

    def working_response_precision(
        self,
        y: torch.Tensor,
        mean: torch.Tensor,
        var: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w = torch.exp((mean + 0.5 * var).clamp(self.eta_min, self.eta_max))
        precision = w.clamp(self.min_precision, self.max_precision)
        z = mean + (y - w) / w.clamp_min(1e-8)
        return z, precision


@dataclass
class BernoulliFamily(QuadratureFamily):
    name: str = "bernoulli"

    def init_mu(self, y: torch.Tensor) -> torch.Tensor:
        y = y.to(torch.float32) if not torch.is_floating_point(y) else y
        p = ((y + 0.5) / 2.0).clamp(1e-4, 1.0 - 1e-4)
        return torch.logit(p).clamp(-3.0, 3.0)

    def init_log_precision(self, y: torch.Tensor) -> torch.Tensor:
        dtype = y.dtype if torch.is_floating_point(y) else torch.float32
        return torch.zeros_like(y, dtype=dtype)

    def _log_prob_link(self, y: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
        y = y.to(dtype=eta.dtype)
        return y * F.logsigmoid(eta) + (1.0 - y) * F.logsigmoid(-eta)

    def working_response_precision(
        self,
        y: torch.Tensor,
        mean: torch.Tensor,
        var: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        y = y.to(dtype=mean.dtype)
        es, ew = self._sigmoid_moments(mean, var)
        precision = ew.clamp(self.min_precision, self.max_precision)
        z = mean + (y - es) / precision.clamp_min(1e-8)
        return z, precision


@dataclass
class BinomialFamily(QuadratureFamily):
    trials: TensorLike = 1.0
    name: str = "binomial"

    def init_mu(self, y: torch.Tensor) -> torch.Tensor:
        trials = _as_param(self.trials, like=y, name="trials")
        p = ((y + 0.5) / (trials + 1.0)).clamp(1e-4, 1.0 - 1e-4)
        return torch.logit(p).clamp(-3.0, 3.0)

    def init_log_precision(self, y: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(y)

    def _log_prob_link(self, y: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
        trials = _as_param(self.trials, like=y.squeeze(-1), name="trials").unsqueeze(-1)
        return y * eta + trials * F.logsigmoid(-eta)

    def working_response_precision(
        self,
        y: torch.Tensor,
        mean: torch.Tensor,
        var: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        trials = _as_param(self.trials, like=y, name="trials")
        es, ew = self._sigmoid_moments(mean, var)
        precision = (trials * ew).clamp(self.min_precision, self.max_precision)
        z = mean + (y - trials * es) / precision.clamp_min(1e-8)
        return z, precision


@dataclass
class NegativeBinomialFamily(QuadratureFamily):
    """Negative binomial (NB2) with mean mu = exp(eta) and dispersion ``size`` r:
    Var(y) = mu + mu^2/r. Log-concave in the log-mean link eta, so it uses the same
    variance-aware Gaussian-site machinery as Binomial. With the shifted mean
    p_r(eta) = sigma(eta - log r) = mu/(r+mu), the site terms are the Binomial terms
    with trials M -> (y + r) and sigma -> p_r:
        rho   = y*eta - (y+r) E_q[log(1+e^{eta-log r})]
        gbar  = y - (y+r) E_q[p_r],   lambda = (y+r) E_q[p_r(1-p_r)].
    As r -> infinity the family reduces to Poisson. See Appendix B / the
    initialization appendix for the derivation.
    """

    size: TensorLike = 10.0
    name: str = "negative_binomial"

    def init_mu(self, y: torch.Tensor) -> torch.Tensor:
        return torch.log1p(y).clamp(-3.0, 3.0)

    def init_log_precision(self, y: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(y)

    def _log_prob_link(self, y: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
        size = _as_param(self.size, like=y.squeeze(-1), name="size").unsqueeze(-1)
        shift = torch.log(size)
        # ell(eta) = y*eta - (y+r) log(1+e^{eta-log r}) = y*eta + (y+r) logsigmoid(log r - eta)
        return y * eta + (y + size) * F.logsigmoid(shift - eta)

    def working_response_precision(
        self,
        y: torch.Tensor,
        mean: torch.Tensor,
        var: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        size = _as_param(self.size, like=y, name="size")
        shift = torch.log(size)
        es, ew = self._sigmoid_moments(mean - shift, var)  # E[p_r], E[p_r(1-p_r)]
        weight = y + size
        precision = (weight * ew).clamp(self.min_precision, self.max_precision)
        z = mean + (y - weight * es) / precision.clamp_min(1e-8)
        return z, precision


@dataclass
class GammaFamily(Family):
    shape: TensorLike = 1.0
    name: str = "gamma"

    def init_mu(self, y: torch.Tensor) -> torch.Tensor:
        return torch.log(y.clamp_min(1e-6)).clamp(-3.0, 3.0)

    def init_log_precision(self, y: torch.Tensor) -> torch.Tensor:
        shape = _as_param(self.shape, like=y, name="shape")
        return torch.log(shape.expand_as(y).clamp_min(self.min_precision))

    def expected_log_prob(
        self,
        y: torch.Tensor,
        mean: torch.Tensor,
        var: torch.Tensor,
    ) -> torch.Tensor:
        shape = _as_param(self.shape, like=y, name="shape")
        return -shape * mean - shape * y * torch.exp((-mean + 0.5 * var).clamp(self.eta_min, self.eta_max))

    def log_prob_link(self, y: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
        shape = _as_param(self.shape, like=y, name="shape").unsqueeze(-1)
        y_expanded = y.unsqueeze(-1).to(dtype=eta.dtype)
        return -shape * eta - shape * y_expanded * torch.exp(
            (-eta).clamp(self.eta_min, self.eta_max)
        )

    def working_response_precision(
        self,
        y: torch.Tensor,
        mean: torch.Tensor,
        var: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shape = _as_param(self.shape, like=y, name="shape")
        exp_term = torch.exp((-mean + 0.5 * var).clamp(self.eta_min, self.eta_max))
        grad = -shape + shape * y * exp_term
        precision = (shape * y * exp_term).clamp(self.min_precision, self.max_precision)
        z = mean + grad / precision.clamp_min(1e-8)
        return z, precision


@dataclass
class GumbelFamily(Family):
    scale: TensorLike = 1.0
    name: str = "gumbel"

    def init_mu(self, y: torch.Tensor) -> torch.Tensor:
        return y.clamp(-3.0, 3.0)

    def init_log_precision(self, y: torch.Tensor) -> torch.Tensor:
        scale = _as_param(self.scale, like=y, name="scale")
        return torch.log((scale ** -2).expand_as(y).clamp_min(self.min_precision))

    def expected_log_prob(
        self,
        y: torch.Tensor,
        mean: torch.Tensor,
        var: torch.Tensor,
    ) -> torch.Tensor:
        scale = _as_param(self.scale, like=y, name="scale")
        arg = ((mean - y) / scale + var / (2.0 * scale.square())).clamp(
            self.eta_min, self.eta_max
        )
        return (mean - y) / scale - torch.exp(arg)

    def log_prob_link(self, y: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
        scale = _as_param(self.scale, like=y, name="scale").unsqueeze(-1)
        y_expanded = y.unsqueeze(-1).to(dtype=eta.dtype)
        arg = ((eta - y_expanded) / scale).clamp(self.eta_min, self.eta_max)
        return (eta - y_expanded) / scale - torch.exp(arg)

    def working_response_precision(
        self,
        y: torch.Tensor,
        mean: torch.Tensor,
        var: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale = _as_param(self.scale, like=y, name="scale")
        exp_term = torch.exp(
            ((mean - y) / scale + var / (2.0 * scale.square())).clamp(
                self.eta_min, self.eta_max
            )
        )
        grad = (1.0 - exp_term) / scale
        precision = (exp_term / scale.square()).clamp(self.min_precision, self.max_precision)
        z = mean + grad / precision.clamp_min(1e-8)
        return z, precision


def get_family(
    family: Union[str, Family],
    **kwargs: Any,
) -> Family:
    if isinstance(family, Family):
        return family
    key = family.lower().replace("-", "_")
    if key in {"poisson", "poisson_lognormal"}:
        return PoissonFamily(**kwargs)
    if key in {"bernoulli", "binary"}:
        return BernoulliFamily(**kwargs)
    if key == "binomial":
        return BinomialFamily(**kwargs)
    if key in {"negative_binomial", "nb", "nbinom"}:
        return NegativeBinomialFamily(**kwargs)
    if key == "gamma":
        return GammaFamily(**kwargs)
    if key == "gumbel":
        return GumbelFamily(**kwargs)
    raise ValueError(f"Unknown family: {family!r}")
