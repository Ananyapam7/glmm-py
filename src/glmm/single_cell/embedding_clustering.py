"""Embedding, clustering, and marker detection for single-cell data.

Analysis = compute things: latent embedding, neighbors/UMAP/Leiden,
optional PCA comparison, optional cell cycle, optional marker detection.
Uses the generic embed_and_cluster from glmm.embedding_clustering.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List
import urllib.request

import numpy as np
import pandas as pd
import scanpy as sc

from glmm.embedding_clustering import (
    embed_and_cluster,
    EmbeddingConfig,
)


@dataclass
class EmbeddingClusteringConfig:
    """Configuration for embedding, neighbors, UMAP, Leiden, and PCA."""
    latent_dim: int = 40
    n_neighbors: int = 10
    n_pcs: int = 50
    leiden_resolution: float = 0.3
    leiden_n_iterations: int = 2
    umap_min_dist: float = 0.3
    pca_svd_solver: str = "arpack"
    random_state: int = 0


def _to_embedding_config(c: EmbeddingClusteringConfig) -> EmbeddingConfig:
    return EmbeddingConfig(
        n_neighbors=c.n_neighbors,
        n_pcs=c.n_pcs,
        leiden_resolution=c.leiden_resolution,
        leiden_n_iterations=c.leiden_n_iterations,
        umap_min_dist=c.umap_min_dist,
        random_state=c.random_state,
    )


def compute_latent_analysis(
    adata: sc.AnnData,
    latent_representation: np.ndarray,
    config: Optional[EmbeddingClusteringConfig] = None,
    key_added: str = "leiden_latent",
) -> sc.AnnData:
    """Embed latent rep, build neighbors/UMAP/Leiden; add results to adata.

    Delegates to generic embed_and_cluster then attaches results to adata.
    """
    if config is None:
        config = EmbeddingClusteringConfig()

    latent = np.asarray(latent_representation, dtype=np.float64)
    embed_config = _to_embedding_config(config)
    result = embed_and_cluster(latent, config=embed_config)

    adata.obsm["X_latent"] = latent
    adata.obsm["X_umap"] = result.umap_2d
    adata.obs[key_added] = pd.Categorical(result.cluster_labels)
    return adata


def compute_pca_analysis(
    adata: sc.AnnData,
    config: Optional[EmbeddingClusteringConfig] = None,
    key_added: str = "leiden_pca",
    run_leiden: bool = True,
) -> sc.AnnData:
    """PCA + neighbors + UMAP; optional Leiden; transfer results into adata.

    Parameters
    ----------
    adata
        AnnData object to which PCA/UMAP (and optionally Leiden) results are attached.
    config
        Embedding/UMAP/Leiden configuration. If None, uses EmbeddingClusteringConfig().
    key_added
        Key in `adata.obs` under which Leiden clusters are stored when run.
    run_leiden
        If True (default), run Leiden clustering and add cluster labels to `adata.obs[key_added]`.
        If False, skip Leiden entirely and only compute PCA + neighbors + UMAP.
    """
    if config is None:
        config = EmbeddingClusteringConfig()

    adata_pca = adata.copy()
    sc.pp.normalize_total(adata_pca, target_sum=1e4)
    sc.pp.log1p(adata_pca)
    adata_pca = adata_pca[adata_pca.obs.total_counts > 0].copy()
    sc.pp.regress_out(adata_pca, ["total_counts", "pct_counts_mt"])
    sc.pp.scale(adata_pca, max_value=10)
    # Clamp n_pcs to what the data can support to avoid sklearn/Scanpy errors.
    # For svd_solver='arpack', n_components must be < min(n_samples, n_features).
    max_n_components = min(
        config.n_pcs,
        max(1, adata_pca.n_obs - 1),
        max(1, adata_pca.n_vars - 1),
    )
    if max_n_components < 1:
        max_n_components = 1
    sc.tl.pca(adata_pca, n_comps=max_n_components, svd_solver=config.pca_svd_solver)
    sc.pp.neighbors(adata_pca, n_neighbors=config.n_neighbors, n_pcs=max_n_components)
    sc.tl.umap(adata_pca, min_dist=config.umap_min_dist)
    if run_leiden:
        sc.tl.leiden(
            adata_pca,
            resolution=config.leiden_resolution,
            flavor="igraph",
            n_iterations=config.leiden_n_iterations,
            directed=False,
            key_added=key_added,
        )

    adata.obsm["X_pca"] = adata_pca.obsm["X_pca"]
    adata.obsm["X_umap_pca"] = adata_pca.obsm["X_umap"]
    if run_leiden:
        adata.obs[key_added] = adata_pca.obs[key_added]
    adata.obsm["X_umap_latent"] = adata.obsm["X_umap"].copy()
    return adata


def compute_true_latent_umap(
    adata: sc.AnnData,
    config: Optional[EmbeddingClusteringConfig] = None,
) -> sc.AnnData:
    """When adata.obsm['X_true_latent'] exists (e.g. synthetic GMM), compute UMAP on it.

    Stores adata.obsm['X_umap_true_latent'] for plotting the true z-space.
    """
    if "X_true_latent" not in adata.obsm:
        return adata
    if config is None:
        config = EmbeddingClusteringConfig()
    z_true = np.asarray(adata.obsm["X_true_latent"], dtype=np.float64)
    embed_config = _to_embedding_config(config)
    result = embed_and_cluster(z_true, config=embed_config)
    adata.obsm["X_umap_true_latent"] = result.umap_2d
    return adata


def detect_marker_genes(
    adata: sc.AnnData,
    cluster_key: str = "leiden_latent",
    n_markers_per_cluster: int = 3,
    method: str = "wilcoxon",
    min_fold_change: float = 1.0,
    pval_cutoff: float = 0.05,
) -> List[str]:
    """Differential expression per cluster; return list of marker gene names."""
    if cluster_key not in adata.obs.columns:
        raise ValueError(f"Cluster key '{cluster_key}' not found in adata.obs")

    if adata.X.max() > 20:
        adata_temp = adata.copy()
        sc.pp.normalize_total(adata_temp, target_sum=1e4)
        sc.pp.log1p(adata_temp)
        adata_for_de = adata_temp
        use_raw = False
    else:
        adata_for_de = adata
        use_raw = False

    sc.tl.rank_genes_groups(
        adata_for_de,
        groupby=cluster_key,
        method=method,
        use_raw=use_raw,
    )
    if adata_for_de is not adata:
        adata.uns["rank_genes_groups"] = adata_for_de.uns["rank_genes_groups"]

    marker_genes = []
    cluster_names = (
        adata.obs[cluster_key].cat.categories
        if hasattr(adata.obs[cluster_key], "cat")
        else adata.obs[cluster_key].unique()
    )
    for cluster in cluster_names:
        cluster_genes = adata.uns["rank_genes_groups"]["names"][cluster][:n_markers_per_cluster]
        if "pvals_adj" in adata.uns["rank_genes_groups"]:
            pvals = adata.uns["rank_genes_groups"]["pvals_adj"][cluster][:n_markers_per_cluster]
            cluster_genes = [g for g, p in zip(cluster_genes, pvals) if p < pval_cutoff]
        marker_genes.extend(cluster_genes)

    unique_markers = []
    seen = set()
    for gene in marker_genes:
        if gene not in seen and gene in adata.var_names:
            unique_markers.append(gene)
            seen.add(gene)
    return unique_markers


def score_cell_cycle(
    adata: sc.AnnData,
    cell_cycle_genes_url: Optional[str] = None,
    cell_cycle_genes_path: Optional[str] = None,
) -> sc.AnnData:
    """Add S-phase and G2/M-phase scores to adata."""
    cc_genes = []
    if cell_cycle_genes_path:
        local_file = Path(cell_cycle_genes_path)
    else:
        possible_paths = [
            Path(__file__).resolve().parent.parent.parent / "data" / "regev_lab_cell_cycle_genes.txt",
            Path("data") / "regev_lab_cell_cycle_genes.txt",
            Path(".") / "data" / "regev_lab_cell_cycle_genes.txt",
        ]
        local_file = None
        for path in possible_paths:
            if path.exists():
                local_file = path
                break

    if local_file and local_file.exists():
        with open(local_file, "r") as f:
            for line in f:
                gene = line.strip()
                if gene:
                    cc_genes.append(gene)
    else:
        if cell_cycle_genes_url is None:
            cell_cycle_genes_url = (
                "https://raw.githubusercontent.com/scverse/scanpy_usage/"
                "refs/heads/master/180209_cell_cycle/data/regev_lab_cell_cycle_genes.txt"
            )
        try:
            with urllib.request.urlopen(cell_cycle_genes_url) as data:
                for line in data:
                    gene = line.decode("utf-8").strip()
                    if gene:
                        cc_genes.append(gene)
        except Exception as e:
            raise RuntimeError(
                "Failed to load cell cycle genes. "
                "Use cell_cycle_genes_path for a local file or check network. "
                f"Error: {e}"
            ) from e

    if not cc_genes:
        raise ValueError("No cell cycle genes found")
    s_genes = cc_genes[:43]
    g2m_genes = cc_genes[43:]
    # Keep only genes present in the dataset; if none, skip scoring gracefully.
    s_genes_valid = [g for g in s_genes if g in adata.var_names]
    g2m_genes_valid = [g for g in g2m_genes if g in adata.var_names]
    if not s_genes_valid or not g2m_genes_valid:
        # Many preprocessed/HVG-filtered datasets will not contain all cell cycle genes.
        # In that case, just skip adding scores instead of raising.
        return adata
    sc.tl.score_genes_cell_cycle(adata, s_genes=s_genes_valid, g2m_genes=g2m_genes_valid)
    return adata


# Backward-compat alias
DownstreamConfig = EmbeddingClusteringConfig
