"""Single-cell pipeline and steps: preprocess → train → analyze → visualize.

High-level API:
    run_single_cell_pipeline(adata, config=...)   # one function
    SingleCellPipeline(config).run(adata, dataset_name=...)

Composable steps (for interactive or custom use):
    preprocess_step, train_step, analyze_step, visualize_step, interactive_plots_step

Config:
    PipelineConfig, PreprocessingConfig, EmbeddingClusteringConfig, PlotConfig

Preprocessing (reusable for AnnData or scripts passing Y to Poisson):
    prepare_anndata_for_glmm, offsets_from_count_matrix
    preprocess_adata, calculate_offsets  # aliases
"""

from glmm.single_cell.config import PipelineConfig
from glmm.single_cell.preprocessing import (
    PreprocessingConfig,
    prepare_anndata_for_glmm,
    offsets_from_count_matrix,
    preprocess_adata,
    calculate_offsets,
)
from glmm.single_cell.embedding_clustering import (
    EmbeddingClusteringConfig,
    DownstreamConfig,
    compute_latent_analysis,
    compute_pca_analysis,
    score_cell_cycle,
    detect_marker_genes,
)
from glmm.single_cell.sc_plots import (
    VisualizationConfig,
    create_umap_plots,
    create_comparison_plot,
)
from glmm.single_cell.plotly_plots import (
    create_interactive_marker_plot,
    create_interactive_cluster_plot,
)
from glmm.single_cell.pipeline import (
    run_single_cell_pipeline,
    SingleCellPipeline,
    preprocess_step,
    train_step,
    analyze_step,
    visualize_step,
    interactive_plots_step,
)

# Backward-compat alias
PlotConfig = VisualizationConfig

# Default marker genes for PBMC
DEFAULT_MARKER_GENES = [
    "IL7R", "CD79A", "MS4A1", "CD14", "CST3", "LYZ",
    "LGALS3", "S100A8", "GNLY", "NKG7", "KLRB1",
    "FCGR3A", "MS4A7", "FCER1A", "CST3", "PPBP",
]

__all__ = [
    "run_single_cell_pipeline",
    "SingleCellPipeline",
    "preprocess_step",
    "train_step",
    "analyze_step",
    "visualize_step",
    "interactive_plots_step",
    "PipelineConfig",
    "PreprocessingConfig",
    "EmbeddingClusteringConfig",
    "DownstreamConfig",
    "PlotConfig",
    "VisualizationConfig",
    "prepare_anndata_for_glmm",
    "offsets_from_count_matrix",
    "preprocess_adata",
    "calculate_offsets",
    "compute_latent_analysis",
    "compute_pca_analysis",
    "score_cell_cycle",
    "detect_marker_genes",
    "create_umap_plots",
    "create_comparison_plot",
    "create_interactive_marker_plot",
    "create_interactive_cluster_plot",
    "DEFAULT_MARKER_GENES",
]
