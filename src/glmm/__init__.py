"""glmm: Scalable Gaussian-surrogate variational inference for multivariate GLMMs."""

from importlib import import_module
from typing import Any

import torch

from glmm.api import GLMMFit, fit_glmm
from glmm.models.extensions import (
    LoadingAnchors,
    LoadingRegularizationConfig,
    StudentTConfig,
)
from glmm.models.factor import FactorGLMM
from glmm.models.families import (
    BernoulliFamily,
    BinomialFamily,
    CanonicalExponentialFamily,
    Family,
    GammaFamily,
    GumbelFamily,
    NegativeBinomialFamily,
    PoissonFamily,
    QuadratureFamily,
    get_family,
)
from glmm.models.full import FullDGLMM, FullGLMM
from glmm.models.poisson import Poisson
from glmm.utils.helpers import TrainingConfig, set_seeds

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

__version__ = "0.1.0"

_OPTIONAL_SINGLE_CELL_EXPORTS = {
    "run_single_cell_pipeline",
    "SingleCellPipeline",
    "PipelineConfig",
    "DEFAULT_MARKER_GENES",
}
_OPTIONAL_SINGLE_CELL_DEPENDENCIES = {
    "anndata",
    "igraph",
    "leidenalg",
    "plotly",
    "scanpy",
    "scipy",
}


def __getattr__(name: str) -> Any:
    """Lazily expose single-cell helpers so the core package avoids scanpy imports."""
    if name not in _OPTIONAL_SINGLE_CELL_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    try:
        module = import_module("glmm.single_cell")
    except ModuleNotFoundError as exc:
        if exc.name in _OPTIONAL_SINGLE_CELL_DEPENDENCIES:
            raise ModuleNotFoundError(
                "Single-cell features require optional dependencies. "
                "Install them with `pip install 'glmm[single-cell]'`."
            ) from exc
        raise

    value = getattr(module, name)
    globals()[name] = value
    return value


__all__ = [
    "__version__",
    "fit_glmm",
    "GLMMFit",
    "FactorGLMM",
    "FullGLMM",
    "FullDGLMM",
    "Poisson",
    "Family",
    "QuadratureFamily",
    "PoissonFamily",
    "BernoulliFamily",
    "BinomialFamily",
    "NegativeBinomialFamily",
    "GammaFamily",
    "GumbelFamily",
    "CanonicalExponentialFamily",
    "get_family",
    "TrainingConfig",
    "set_seeds",
    "LoadingAnchors",
    "LoadingRegularizationConfig",
    "StudentTConfig",
]
