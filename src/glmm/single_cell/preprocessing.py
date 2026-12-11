"""Single-cell preprocessing: prepare AnnData for GLMM and compute offsets.

Reusable for real count matrices (AnnData) and for scripts that load AnnData
then pass Y to Poisson. Use prepare_anndata_for_glmm / preprocess_adata and
offsets_from_count_matrix / calculate_offsets.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import scanpy as sc
import torch
from scipy.sparse import issparse


def _to_dense_tensor(X, dtype=torch.float32):
    if issparse(X):
        return torch.tensor(X.toarray().astype(np.float32), dtype=dtype)
    return torch.tensor(np.asarray(X, dtype=np.float32), dtype=dtype)


@dataclass
class PreprocessingConfig:
    """Configuration for single-cell data preprocessing."""
    min_genes: int = 150
    min_counts: int = 1
    min_cells: int = 3
    max_pct_counts_mt: float = 15.0
    n_top_genes: int = 200
    hvg_flavor: str = "cell_ranger"
    target_sum: float = 1e4


def prepare_anndata_for_glmm(
    adata: sc.AnnData,
    config: Optional[PreprocessingConfig] = None,
) -> Tuple[sc.AnnData, torch.Tensor, torch.Tensor]:
    """Preprocess AnnData for GLMM: QC, HVG selection, return tensors.

    Returns:
        (adata_filtered, Y_hvg, Y_all_genes) where Y_hvg is (N, d) for HVG only,
        Y_all_genes is (N, d_all) before HVG selection (e.g. for offset calculation).
    """
    if config is None:
        config = PreprocessingConfig()

    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True)

    sc.pp.filter_cells(adata, min_genes=config.min_genes)
    sc.pp.filter_genes(adata, min_counts=config.min_counts)
    adata = adata[adata.obs.pct_counts_mt < config.max_pct_counts_mt].copy()
    sc.pp.filter_genes(adata, min_cells=config.min_cells)

    Y_all_genes = _to_dense_tensor(adata.X, dtype=torch.float32)

    sc.pp.highly_variable_genes(
        adata,
        flavor=config.hvg_flavor,
        n_top_genes=config.n_top_genes,
        inplace=True,
    )
    adata = adata[:, adata.var["highly_variable"]].copy()
    Y = _to_dense_tensor(adata.X, dtype=torch.float32)

    return adata, Y, Y_all_genes


def offsets_from_count_matrix(
    Y: torch.Tensor,
    target_sum: float = 1e4,
    center: bool = False,
) -> torch.Tensor:
    """Compute log library-size offsets from a count matrix.

    o_n = log(library_size_n) - log(target_sum). Optionally center.
    """
    lib = Y.sum(dim=1).to(torch.float32).clamp_min(1.0)
    o = torch.log(lib) - np.log(target_sum)
    return o - o.mean() if center else o


# Aliases for backward compatibility and clearer naming in different contexts
preprocess_adata = prepare_anndata_for_glmm
calculate_offsets = offsets_from_count_matrix
