"""Single-cell pipeline: preprocess → train → analyze → visualize.

Thin high-level API: run_single_cell_pipeline(adata, config=...).
Composable steps are separate functions for interactive or custom use.
"""

from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

import scanpy as sc
import torch

from glmm.models.poisson import Poisson
from glmm.utils.helpers import set_seeds, get_logger
import glmm.utils.io_utils as io_utils

from glmm.single_cell.config import PipelineConfig
from glmm.single_cell.preprocessing import (
    prepare_anndata_for_glmm,
    offsets_from_count_matrix,
)
from glmm.single_cell.embedding_clustering import (
    compute_latent_analysis,
    compute_pca_analysis,
    compute_true_latent_umap,
    score_cell_cycle,
    detect_marker_genes,
)
from glmm.single_cell.sc_plots import (
    create_umap_plots,
    create_comparison_plot,
)
from glmm.single_cell.plotly_plots import (
    create_interactive_marker_plot,
    create_interactive_cluster_plot,
)

logger = get_logger(__name__)


def _log_pipeline_config(config: PipelineConfig) -> None:
    """Write pipeline and scanpy-related config to the training log."""
    p = config.preprocessing
    e = config.embedding_clustering
    v = config.plots
    logger.info("Pipeline config: max_iter=%s, latent_dim=%s, seed=%s, output_dir=%s, run_name=%s, n_top_genes=%s, use_ilrs=%s, run_prefit=%s, enable_realtime_plots=%s",
                config.max_iter, config.latent_dim, config.seed, config.output_dir, config.run_name, config.n_top_genes, config.use_ilrs, config.run_prefit, config.enable_realtime_plots)
    if config.run_prefit:
        logger.info("Prefit (safe init): prefit_steps=%s, prefit_max_genes_for_svd=%s",
                    config.prefit_steps, config.prefit_max_genes_for_svd)
    if config.run_variational_warmup:
        logger.info("Variational warmup: variational_warmup_iterations=%s", config.variational_warmup_iterations)
    logger.info("Preprocessing (scanpy): min_genes=%s, min_counts=%s, min_cells=%s, max_pct_counts_mt=%s, "
                "n_top_genes=%s, hvg_flavor=%s, target_sum=%s",
                p.min_genes, p.min_counts, p.min_cells, p.max_pct_counts_mt,
                p.n_top_genes, p.hvg_flavor, p.target_sum)
    logger.info("Embedding/clustering: n_neighbors=%s, n_pcs=%s, leiden_resolution=%s, leiden_n_iterations=%s, "
                "umap_min_dist=%s, pca_svd_solver=%s, random_state=%s",
                e.n_neighbors, e.n_pcs, e.leiden_resolution, e.leiden_n_iterations,
                e.umap_min_dist, e.pca_svd_solver, e.random_state)
    logger.info("Markers: marker_cluster_key=%s, n_markers_per_cluster=%s, marker_method=%s, "
                "auto_detect_markers=%s, use_detected_markers_only=%s",
                config.marker_cluster_key, config.n_markers_per_cluster, config.marker_method,
                config.auto_detect_markers, config.use_detected_markers_only)
    logger.info("Pipeline flags: compute_pca_comparison=%s, compute_cell_cycle=%s",
                config.compute_pca_comparison, config.compute_cell_cycle)
    logger.info("Plots: figures_dir=%s, dpi=%s, legend_fontsize=%s, ncols=%s, cmap=%s, size_min=%s, size_max=%s",
                v.figures_dir, v.dpi, v.legend_fontsize, v.ncols, v.cmap, v.size_min, v.size_max)


def preprocess_step(
    adata: sc.AnnData,
    config: PipelineConfig,
) -> Tuple[sc.AnnData, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Preprocess AnnData and compute offsets. Returns (adata, Y, Y_all_genes, o_fixed)."""
    if config.n_top_genes is not None:
        config.preprocessing.n_top_genes = config.n_top_genes
    adata, Y, Y_all_genes = prepare_anndata_for_glmm(adata, config.preprocessing)
    o_fixed = offsets_from_count_matrix(
        Y_all_genes,
        target_sum=config.preprocessing.target_sum,
        center=False,
    )
    return adata, Y, Y_all_genes, o_fixed


def train_step(
    adata: sc.AnnData,
    Y: torch.Tensor,
    o_fixed: torch.Tensor,
    config: PipelineConfig,
) -> Poisson:
    """Build Poisson model, train, save params and plots. Returns trained model."""
    N, d = Y.shape
    X = torch.ones((N, 1), dtype=torch.float32, device=Y.device)
    model = Poisson(
        Y=Y,
        X=X,
        r=config.latent_dim,
        output_dir=config.output_dir,
        run_name=config.run_name,
    )
    run_path = Path(model.run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    params_dir = run_path / "params"
    params_dir.mkdir(parents=True, exist_ok=True)

    _log_pipeline_config(config)

    io_utils.save_params_to_directory(params_dir, {"offsets_fixed": o_fixed})

    model.init_model_params(
        o_init=o_fixed,
        learn_offsets=False,
        center_offsets=False,
    )
    model.init_var_params()

    # Use the nested TrainingConfig from PipelineConfig (single source of truth
    # for all training hyperparameters).
    training_config = config.training
    if config.use_ilrs:
        model.train_ilrs(config=training_config)
    else:
        model.train(config=training_config)

    final_param_tensors: Dict[str, Any] = {
        "offsets_final": model.o,
        "variational_means": model.mu_n,
        "variational_log_precisions": model.log_lamda_n,
        "variational_precisions": torch.exp(model.log_lamda_n.detach()),
        "latent_means": getattr(model, "m_n", None),
        "latent_covariances": getattr(model, "S_n", None),
        "fixed_effects": model.B,
        "random_effects": model.R,
        "Y": model.Y,
        "X": model.X,
    }
    io_utils.save_params_to_directory(params_dir, final_param_tensors)
    model.save_compact_summary("summary.json")
    if config.save_full_final_values:
        model.save_final_values("final_values.csv")
    model.save_model_parameters("model_parameters.pkl")
    model.plot_training_history()
    model.compute_elbo()
    return model


def analyze_step(
    adata: sc.AnnData,
    model: Poisson,
    config: PipelineConfig,
) -> sc.AnnData:
    """Embedding + clustering + optional PCA, cell cycle, marker detection. Returns adata."""
    latent = model.m_n.detach().cpu().numpy()
    adata = compute_latent_analysis(
        adata,
        latent,
        config=config.embedding_clustering,
        key_added="leiden_latent",
    )
    if config.compute_pca_comparison:
        adata = compute_pca_analysis(
            adata,
            config=config.embedding_clustering,
            key_added="leiden_pca",
        )
    if "X_true_latent" in adata.obsm:
        adata = compute_true_latent_umap(adata, config=config.embedding_clustering)
    if config.compute_cell_cycle:
        adata = score_cell_cycle(adata)
    if config.auto_detect_markers:
        detected = detect_marker_genes(
            adata,
            cluster_key=config.marker_cluster_key,
            n_markers_per_cluster=config.n_markers_per_cluster,
            method=config.marker_method,
        )
        if detected:
            if config.use_detected_markers_only:
                config.marker_genes = detected
            else:
                config.marker_genes = list(dict.fromkeys(config.marker_genes + detected))
    return adata


def visualize_step(
    adata: sc.AnnData,
    model: Poisson,
    config: PipelineConfig,
    dataset_name: str,
) -> List[str]:
    """Static UMAP + comparison plots. Returns list of saved paths."""
    run_path = Path(model.run_dir)
    scanpy_plots_dir = run_path / "scanpy plots"
    vis = config.plots
    vis.figures_dir = str(scanpy_plots_dir)
    offsets = model.o
    saved = []
    saved.extend(
        create_umap_plots(
            adata,
            umap_key="X_umap_latent",
            cluster_key="leiden_latent",
            offsets=offsets,
            config=vis,
            marker_genes=config.marker_genes,
            dataset_name=dataset_name,
            suffix="_latent",
        )
    )
    if "X_umap_true_latent" in adata.obsm and "true_label" in adata.obs.columns:
        saved.extend(
            create_umap_plots(
                adata,
                umap_key="X_umap_true_latent",
                cluster_key="true_label",
                offsets=offsets,
                config=vis,
                marker_genes=config.marker_genes,
                dataset_name=dataset_name,
                suffix="_true_latent",
            )
        )
    if config.compute_pca_comparison:
        saved.extend(
            create_umap_plots(
                adata,
                umap_key="X_umap_pca",
                cluster_key="leiden_pca",
                offsets=offsets,
                config=vis,
                marker_genes=config.marker_genes,
                dataset_name=dataset_name,
                suffix="_pca",
            )
        )
        comparison_path = scanpy_plots_dir / f"{dataset_name}_clustering_comparison.png"
        saved.append(
            create_comparison_plot(
                adata,
                latent_umap_key="X_umap_latent",
                pca_umap_key="X_umap_pca",
                latent_cluster_key="leiden_latent",
                pca_cluster_key="leiden_pca",
                offsets=offsets,
                output_path=comparison_path,
                config=vis,
                true_latent_umap_key="X_umap_true_latent" if "X_umap_true_latent" in adata.obsm else None,
                true_label_key="true_label",
            )
        )
    return saved


def interactive_plots_step(
    adata: sc.AnnData,
    model: Poisson,
    config: PipelineConfig,
    dataset_name: str,
) -> List[str]:
    """Interactive Plotly plots. Returns list of saved HTML paths."""
    run_path = Path(model.run_dir)
    interactive_dir = run_path / "interactive plots"
    interactive_dir.mkdir(parents=True, exist_ok=True)
    offsets = model.o
    saved = []

    def _add(umap_key: str, cluster_key: str, suffix: str) -> None:
        cluster_path = interactive_dir / f"{dataset_name}{suffix}_clusters_qc.html"
        fig = create_interactive_cluster_plot(
            adata, umap_key=umap_key, cluster_key=cluster_key,
            offsets=offsets, output_path=cluster_path, show=False,
        )
        if fig is not None:
            saved.append(str(cluster_path.resolve()))
        if config.marker_genes:
            marker_path = interactive_dir / f"{dataset_name}{suffix}_markers.html"
            fig = create_interactive_marker_plot(
                adata, umap_key=umap_key, cluster_key=cluster_key,
                marker_genes=config.marker_genes, offsets=offsets,
                output_path=marker_path, show=False,
            )
            if fig is not None:
                saved.append(str(marker_path.resolve()))

    _add("X_umap_latent", "leiden_latent", "_latent")
    if "X_umap_true_latent" in adata.obsm and "true_label" in adata.obs.columns:
        _add("X_umap_true_latent", "true_label", "_true_latent")
    if config.compute_pca_comparison:
        _add("X_umap_pca", "leiden_pca", "_pca")
    return saved


def run_single_cell_pipeline(
    adata: sc.AnnData,
    config: Optional[PipelineConfig] = None,
    dataset_name: str = "pbmc3k",
) -> Dict[str, Any]:
    """Run full pipeline: preprocess → train → analyze → visualize → interactive plots.

    Args:
        adata: Raw AnnData (count matrix).
        config: Pipeline configuration. If None, uses defaults.
        dataset_name: Name for saved outputs.

    Returns:
        Dict with keys: model, adata, saved_files, interactive_files, h5ad_path.
    """
    if config is None:
        config = PipelineConfig()
    set_seeds(config.seed)

    adata, Y, Y_all_genes, o_fixed = preprocess_step(adata, config)
    model = train_step(adata, Y, o_fixed, config)
    adata = analyze_step(adata, model, config)
    saved_files = visualize_step(adata, model, config, dataset_name)
    interactive_files = interactive_plots_step(adata, model, config, dataset_name)

    # Save h5ad with model and downstream results
    h5ad_path = _save_model_h5ad(adata, model, config, dataset_name)

    return {
        "model": model,
        "adata": adata,
        "saved_files": saved_files,
        "interactive_files": interactive_files,
        "h5ad_path": h5ad_path,
    }


def _save_model_h5ad(
    adata: sc.AnnData,
    model: Poisson,
    config: PipelineConfig,
    dataset_name: str,
) -> str:
    """Save adata + model outputs to h5ad in model run_dir."""
    run_path = Path(model.run_dir)
    h5ad_path = run_path / f"{dataset_name}_trained_model.h5ad"
    h5ad_path.parent.mkdir(parents=True, exist_ok=True)
    out = adata.copy()
    out.obsm["X_latent"] = model.m_n.detach().cpu().numpy()
    out.obsm["variational_means"] = model.mu_n.detach().cpu().numpy()
    out.obsm["variational_precisions"] = torch.exp(model.log_lamda_n).detach().cpu().numpy()
    out.obs["offsets"] = model.o.detach().cpu().numpy()
    out.uns["model_parameters"] = {
        "fixed_effects": model.B.detach().cpu().numpy(),
        "random_effects": model.R.detach().cpu().numpy(),
    }
    if model.metrics_tracker and model.tracked_quantities.get("elbo"):
        out.uns["training_metrics"] = {
            "final_elbo": model.tracked_quantities["elbo"][-1],
            "elbo_history": model.tracked_quantities["elbo"],
        }
    out.write(str(h5ad_path))
    return str(h5ad_path.resolve())


class SingleCellPipeline:
    """Thin wrapper: one run() that calls run_single_cell_pipeline."""

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config if config is not None else PipelineConfig()

    def run(
        self,
        adata: sc.AnnData,
        dataset_name: str = "pbmc3k",
    ) -> Dict[str, Any]:
        return run_single_cell_pipeline(adata, config=self.config, dataset_name=dataset_name)
