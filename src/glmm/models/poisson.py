"""Backward-compatible Poisson factor GLMM wrapper."""

from __future__ import annotations

from typing import Any, Optional, Union

import torch

from glmm.models.factor import FactorGLMM
from glmm.models.extensions import LoadingRegularizationConfig, StudentTConfig


class Poisson(FactorGLMM):
    """Poisson log-normal low-rank factor model.

    This class preserves the historical ``Poisson(Y, X, r, ...)`` API while
    delegating the implementation to ``FactorGLMM(family="poisson")``.
    """

    def __init__(
        self,
        Y: Union[torch.Tensor, Any],
        X: Union[torch.Tensor, Any],
        r: int,
        device: Optional[Union[torch.device, str]] = None,
        dtype: torch.dtype = torch.float32,
        output_dir: Optional[str] = None,
        run_name: Optional[str] = None,
        rho_chunk_size: Optional[int] = 2048,
        row_chunk_size: Optional[int] = 64,
        observed_mask: Optional[Union[torch.Tensor, Any]] = None,
        factor_prior: str = "gaussian",
        student_t_config: Optional[StudentTConfig] = None,
        loading_regularization: Optional[LoadingRegularizationConfig] = None,
    ) -> None:
        super().__init__(
            Y=Y,
            X=X,
            r=r,
            family="poisson",
            observed_mask=observed_mask,
            factor_prior=factor_prior,
            student_t_config=student_t_config,
            loading_regularization=loading_regularization,
            device=device,
            dtype=dtype,
            output_dir=output_dir,
            run_name=run_name,
            rho_chunk_size=rho_chunk_size,
            row_chunk_size=row_chunk_size,
        )
