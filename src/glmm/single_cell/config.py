"""Configuration for the single-cell pipeline and its steps."""

from dataclasses import dataclass, field
from typing import Optional, List

from glmm.single_cell.preprocessing import PreprocessingConfig
from glmm.single_cell.embedding_clustering import EmbeddingClusteringConfig
from glmm.single_cell.sc_plots import VisualizationConfig
from glmm.utils.helpers import TrainingConfig

# Alias for pipeline config field name
PlotConfig = VisualizationConfig


@dataclass
class PipelineConfig:
    """Configuration for the full single-cell pipeline (preprocess → train → analyze → visualize).

    Aggregates preprocessing, training, embedding/clustering, and plot options.
    """
    max_iter: int = 4
    latent_dim: int = 40
    seed: int = 0
    output_dir: Optional[str] = None
    run_name: Optional[str] = None
    n_top_genes: Optional[int] = None

    # Prefit: safe init before main training (GLM B -> Laplace sites -> budgeted R)
    run_prefit: bool = True
    prefit_steps: int = 25
    prefit_max_genes_for_svd: int = 5000

    # Variational warmup: optimize only mu_n, log_lamda_n for N iters (ELBO tracked)
    run_variational_warmup: bool = False
    variational_warmup_iterations: int = 100

    # Training method: if True use ILRS (analytic sites + Adam on B,R,o) with early stopping
    use_ilrs: bool = False

    # Real-time training monitoring
    enable_realtime_plots: bool = False
    plot_update_every: int = 10
    plot_update_every_seconds: Optional[float] = None

    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    embedding_clustering: EmbeddingClusteringConfig = field(default_factory=EmbeddingClusteringConfig)
    plots: PlotConfig = field(default_factory=VisualizationConfig)

    marker_genes: List[str] = field(default_factory=lambda: [
        "IL7R", "CD79A", "MS4A1", "CD14", "CST3", "LYZ",
        "LGALS3", "S100A8", "GNLY", "NKG7", "KLRB1",
        "FCGR3A", "MS4A7", "FCER1A", "CST3", "PPBP",
    ])
    compute_pca_comparison: bool = True
    compute_cell_cycle: bool = True
    auto_detect_markers: bool = False
    marker_cluster_key: str = "leiden_latent"
    n_markers_per_cluster: int = 3
    marker_method: str = "wilcoxon"
    use_detected_markers_only: bool = False
    save_full_final_values: bool = False

    # Training configuration (single source of truth for training/optimizer params).
    # If None, a TrainingConfig is constructed from the high-level pipeline fields.
    training: Optional[TrainingConfig] = None

    def __post_init__(self) -> None:
        """Initialize or sync the nested TrainingConfig from high-level pipeline fields.

        - If training is None, create a TrainingConfig using the pipeline-level
          training knobs (max_iter, prefit, warmup, plotting).
        - If training is provided, we assume the caller controls all training
          hyperparameters and we leave it unchanged.
        """
        if self.training is None:
            self.training = TrainingConfig(
                max_iter=self.max_iter,
                track_histories=False,
                run_prefit=self.run_prefit,
                prefit_steps=self.prefit_steps,
                prefit_max_genes_for_svd=self.prefit_max_genes_for_svd,
                run_variational_warmup=self.run_variational_warmup,
                variational_warmup_iterations=self.variational_warmup_iterations,
                enable_realtime_plots=self.enable_realtime_plots,
                plot_update_every=self.plot_update_every,
                plot_update_every_seconds=self.plot_update_every_seconds,
            )
