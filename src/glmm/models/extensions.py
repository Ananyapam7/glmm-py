"""Configuration and proximal operators for model extensions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional, Sequence

import torch


@dataclass(frozen=True)
class StudentTConfig:
    """Fixed hyperparameters for a Gaussian--Gamma Student-t hierarchy."""

    df: float
    standardize: bool = True
    max_coordinate_steps: int = 25
    coordinate_tol: float = 1e-8

    def __post_init__(self) -> None:
        if self.df <= 0:
            raise ValueError("df must be positive")
        if self.standardize and self.df <= 2:
            raise ValueError("standardized Student-t priors require df > 2")
        if self.max_coordinate_steps < 1:
            raise ValueError("max_coordinate_steps must be positive")
        if self.coordinate_tol <= 0:
            raise ValueError("coordinate_tol must be positive")

    @property
    def scale_squared(self) -> float:
        return (self.df - 2.0) / self.df if self.standardize else 1.0


@dataclass(frozen=True)
class LoadingAnchors:
    """Convex zero and non-negative sign constraints for loading entries."""

    zero_mask: Any
    positive_mask: Any


@dataclass(frozen=True)
class LoadingRegularizationConfig:
    """One mutually exclusive loading regularizer."""

    kind: Literal["none", "nuclear", "ard", "l1", "group_lasso"] = "none"
    strength: float = 0.0
    effective_rank_tol: float = 1e-6
    normalize_elbo_by_observed_entries: bool = False
    ard_shape: float = 1e-3
    ard_rate: float = 1e-3
    groups: Optional[Sequence[Sequence[int]]] = None
    group_weights: Optional[Sequence[float]] = None
    anchors: Optional[LoadingAnchors] = None

    def __post_init__(self) -> None:
        allowed = {"none", "nuclear", "ard", "l1", "group_lasso"}
        if self.kind not in allowed:
            raise ValueError(f"kind must be one of {sorted(allowed)}")
        if self.strength < 0:
            raise ValueError("strength must be non-negative")
        if self.effective_rank_tol <= 0:
            raise ValueError("effective_rank_tol must be positive")
        if self.kind == "ard" and (self.ard_shape <= 0 or self.ard_rate <= 0):
            raise ValueError("ARD shape and rate must be positive")
        if self.kind == "group_lasso" and not self.groups:
            raise ValueError("group_lasso requires non-empty groups")
        if self.group_weights is not None and self.groups is not None:
            if len(self.group_weights) != len(self.groups):
                raise ValueError("group_weights must match groups")
        if self.anchors is not None and self.kind not in {"l1", "group_lasso"}:
            raise ValueError("anchors are supported only for sparse loading modes")


def singular_values_and_rank(
    loadings: torch.Tensor, relative_tol: float
) -> tuple[torch.Tensor, int]:
    values = torch.linalg.svdvals(loadings)
    if values.numel() == 0 or float(values[0]) == 0.0:
        return values, 0
    rank = int((values > relative_tol * values[0]).sum().item())
    return values, rank
