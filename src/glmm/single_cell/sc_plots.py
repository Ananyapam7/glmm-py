"""Static single-cell plots: UMAP, comparison (matplotlib/scanpy)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List

import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
import torch


@dataclass
class VisualizationConfig:
    """Configuration for visualization."""
    figures_dir: str = "figures"
    dpi: int = 100
    legend_fontsize: int = 10
    ncols: int = 3
    cmap: str = "plasma"
    size_min: float = 20.0
    size_max: float = 200.0


def normalize_offset_sizes(
    offsets: torch.Tensor,
    size_min: float = 20.0,
    size_max: float = 200.0,
) -> np.ndarray:
    offset_sizes = torch.exp(offsets).detach().cpu().numpy()
    min_offset, max_offset = offset_sizes.min(), offset_sizes.max()
    if max_offset == min_offset:
        return np.full(len(offset_sizes), (size_min + size_max) / 2)
    normalized_sizes = (
        size_min + (offset_sizes - min_offset) / (max_offset - min_offset) * (size_max - size_min)
    )
    return normalized_sizes


def setup_scanpy_figures(
    figures_dir: str,
    dpi: int = 100,
    verbosity: int = 3,
) -> Path:
    figures_path = Path(figures_dir)
    figures_path.mkdir(parents=True, exist_ok=True)
    sc.settings.figdir = str(figures_path)
    sc.settings.verbosity = verbosity
    sc.settings.autoshow = False
    sc.settings.set_figure_params(dpi=dpi, facecolor="white")
    return figures_path


def create_umap_plots(
    adata: sc.AnnData,
    umap_key: str,
    cluster_key: str,
    offsets: torch.Tensor,
    config: Optional[VisualizationConfig] = None,
    marker_genes: Optional[List[str]] = None,
    dataset_name: str = "dataset",
    suffix: str = "",
) -> List[str]:
    if config is None:
        config = VisualizationConfig()
    figures_path = setup_scanpy_figures(config.figures_dir, config.dpi)
    normalized_sizes = normalize_offset_sizes(offsets, config.size_min, config.size_max)
    adata.obsm["X_umap"] = adata.obsm[umap_key].copy()
    saved_files = []
    qc_metrics = [cluster_key]
    metric_types = {cluster_key: "categorical"}
    if "total_counts" in adata.obs.columns:
        log_key = "log_total_counts"
        adata.obs[log_key] = np.log1p(adata.obs["total_counts"])
        qc_metrics.append(log_key)
        metric_types[log_key] = "continuous"
    if "pct_counts_mt" in adata.obs.columns:
        qc_metrics.append("pct_counts_mt")
        metric_types["pct_counts_mt"] = "continuous"
    if "phase" in adata.obs.columns:
        qc_metrics.append("phase")
        metric_types["phase"] = "categorical"
    n_plots = len(qc_metrics)
    n_cols = min(2, n_plots)
    n_rows = (n_plots + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7 * n_cols, 6 * n_rows))
    axes = np.array([axes]) if n_plots == 1 else axes.flatten()
    umap_coords = adata.obsm["X_umap"]
    cluster_colors = plt.cm.tab10
    phase_colors = plt.cm.Set2
    for idx, metric in enumerate(qc_metrics):
        ax = axes[idx]
        metric_type = metric_types.get(metric, "continuous")
        values = adata.obs[metric].values
        if metric_type == "categorical" or metric == "phase":
            unique_values = sorted(np.unique(values))
            colors = phase_colors(np.linspace(0, 1, len(unique_values))) if metric == "phase" else cluster_colors(np.linspace(0, 1, len(unique_values)))
            for val_idx, val in enumerate(unique_values):
                mask = values == val
                ax.scatter(umap_coords[mask, 0], umap_coords[mask, 1], s=normalized_sizes[mask], c=[colors[val_idx]], label=str(val), edgecolors="white", linewidths=0.3, alpha=0.8, rasterized=True)
            title = metric.replace("_", " ").title()
            if metric == "log_total_counts":
                title = "Log(1+Total Counts)"
            ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
            ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=9, framealpha=0.9, title=title[:15])
        else:
            scatter = ax.scatter(umap_coords[:, 0], umap_coords[:, 1], c=values, s=normalized_sizes, cmap="plasma" if metric == "log_total_counts" else "viridis", edgecolors="white", linewidths=0.3, alpha=0.8, rasterized=True)
            title = "Log(1+Total Counts)" if metric == "log_total_counts" else metric.replace("_", " ").title()
            cbar_label = "Log(1+Counts)" if metric == "log_total_counts" else title
            ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
            plt.colorbar(scatter, ax=ax, pad=0.02).set_label(cbar_label, rotation=270, labelpad=18, fontsize=10)
        ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
        ax.set_xlabel("UMAP 1", fontsize=11)
        ax.set_ylabel("UMAP 2", fontsize=11)
        ax.set_frame_on(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=9)
    for idx in range(n_plots, len(axes)):
        axes[idx].set_visible(False)
    plt.tight_layout()
    save_suffix = f"_{dataset_name}{suffix}_qc_phase.png"
    file_path = figures_path / f"umap{save_suffix}"
    fig.savefig(file_path, dpi=config.dpi, bbox_inches="tight")
    plt.close(fig)
    if "log_total_counts" in adata.obs.columns:
        del adata.obs["log_total_counts"]
    saved_files.append(str(file_path.resolve()))
    if marker_genes:
        available_markers = [g for g in marker_genes if g in adata.var_names]
        if available_markers:
            n_genes = len(available_markers)
            n_cols = config.ncols
            n_rows = (n_genes + n_cols - 1) // n_cols
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 6 * n_rows))
            axes = np.array([axes]) if n_genes == 1 else axes.flatten()
            expression_data = adata[:, available_markers].X
            if hasattr(expression_data, "toarray"):
                expression_data = expression_data.toarray()
            for idx, gene in enumerate(available_markers):
                ax = axes[idx]
                gene_idx = available_markers.index(gene)
                expression = expression_data[:, gene_idx]
                log_expression = np.log1p(expression)
                sort_indices = np.argsort(log_expression)
                sorted_umap_coords = adata.obsm["X_umap"][sort_indices]
                sorted_log_expression = log_expression[sort_indices]
                sizes_sorted = normalized_sizes[sort_indices]
                scatter = ax.scatter(sorted_umap_coords[:, 0], sorted_umap_coords[:, 1], c=sorted_log_expression, s=sizes_sorted, cmap=config.cmap, vmin=sorted_log_expression.min(), vmax=sorted_log_expression.max(), edgecolors="white", linewidths=0.5, rasterized=True)
                plt.colorbar(scatter, ax=ax).set_label("Log(1+Expression)", rotation=270, labelpad=15)
                ax.set_title(f"{gene} (log scale)")
                ax.set_xlabel("UMAP 1")
                ax.set_ylabel("UMAP 2")
                ax.set_frame_on(True)
            for idx in range(n_genes, len(axes)):
                axes[idx].set_visible(False)
            plt.tight_layout()
            file_path = figures_path / f"umap_{dataset_name}{suffix}_markers.png"
            fig.savefig(file_path, dpi=config.dpi, bbox_inches="tight")
            plt.close(fig)
            saved_files.append(str(file_path.resolve()))
    return saved_files


def create_umap_plot_by_obs_key(
    adata: sc.AnnData,
    umap_key: str,
    obs_key: str,
    offsets: torch.Tensor,
    output_path: Path,
    config: Optional[VisualizationConfig] = None,
    title: Optional[str] = None,
) -> str:
    """Create a single UMAP figure colored by a categorical obs column (e.g. sample/batch).

    Used for Kang batch1 to plot A, B, C sample labels on latent and PCA UMAPs.
    """
    if config is None:
        config = VisualizationConfig()
    if obs_key not in adata.obs.columns:
        raise ValueError(f"obs key '{obs_key}' not found in adata.obs")
    figures_path = Path(config.figures_dir)
    figures_path.mkdir(parents=True, exist_ok=True)
    normalized_sizes = normalize_offset_sizes(offsets, config.size_min, config.size_max)
    umap_coords = adata.obsm[umap_key]
    values = adata.obs[obs_key].astype(str).values
    unique_vals = sorted(np.unique(values))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(unique_vals), 1)))
    fig, ax = plt.subplots(1, 1, figsize=(7, 6))
    for i, val in enumerate(unique_vals):
        mask = values == val
        ax.scatter(
            umap_coords[mask, 0],
            umap_coords[mask, 1],
            s=normalized_sizes[mask],
            c=[colors[i % len(colors)]],
            label=val,
            edgecolors="white",
            linewidths=0.3,
            alpha=0.8,
            rasterized=True,
        )
    ax.set_title(title or obs_key.replace("_", " ").title(), fontsize=13, fontweight="bold", pad=10)
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=config.legend_fontsize, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
    ax.set_xlabel("UMAP 1", fontsize=11)
    ax.set_ylabel("UMAP 2", fontsize=11)
    ax.set_frame_on(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=config.dpi, bbox_inches="tight")
    plt.close(fig)
    return str(output_path.resolve())


def create_comparison_plot(
    adata: sc.AnnData,
    latent_umap_key: str,
    pca_umap_key: str,
    latent_cluster_key: str,
    pca_cluster_key: str,
    offsets: torch.Tensor,
    output_path: Path,
    config: Optional[VisualizationConfig] = None,
    display: bool = False,
    true_latent_umap_key: Optional[str] = None,
    true_label_key: str = "true_label",
) -> str:
    """Create 2-panel (latent vs PCA) or 5-panel (with true z + true labels on both embeddings).

    With true labels: (1) True z colored by true_label, (2) Our UMAP colored by true_label,
    (3) Our UMAP colored by our clusters, (4) PCA colored by true_label, (5) PCA colored by PCA clusters.
    Panels 2 vs 3 show whether our clusters match the true groups; 4 vs 5 do the same for PCA.
    """
    if config is None:
        config = VisualizationConfig()
    normalized_sizes = normalize_offset_sizes(offsets, config.size_min, config.size_max)
    has_true_latent = (
        true_latent_umap_key is not None
        and true_latent_umap_key in adata.obsm
        and true_label_key in adata.obs.columns
    )
    n_panels = 5 if has_true_latent else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels + 2, 6))
    if n_panels == 2:
        axes = [axes[0], axes[1]]
    panel = 0
    if has_true_latent:
        # Panel 1: True z-space, colored by true labels (reference)
        adata.obsm["X_umap"] = adata.obsm[true_latent_umap_key]
        vals = adata.obs[true_label_key].astype(str).values
        adata.obs["_true_label_str"] = vals
        sc.pl.umap(
            adata,
            color=["_true_label_str"],
            title="True latent (z)\n(true labels)",
            ax=axes[panel],
            show=False,
            frameon=True,
            size=normalized_sizes,
            legend_fontsize=config.legend_fontsize,
        )
        del adata.obs["_true_label_str"]
        panel += 1
        # Panel 2: Our method UMAP, colored by TRUE labels — do true groups separate in our space?
        adata.obsm["X_umap"] = adata.obsm[latent_umap_key]
        vals = adata.obs[true_label_key].astype(str).values
        adata.obs["_true_label_str"] = vals
        sc.pl.umap(
            adata,
            color=["_true_label_str"],
            title="Our Method (Poisson GLMM)\n(true labels)",
            ax=axes[panel],
            show=False,
            frameon=True,
            size=normalized_sizes,
            legend_fontsize=config.legend_fontsize,
        )
        del adata.obs["_true_label_str"]
        panel += 1
    # Our method UMAP, colored by our clusters (Leiden)
    adata.obsm["X_umap"] = adata.obsm[latent_umap_key]
    sc.pl.umap(
        adata,
        color=[latent_cluster_key],
        title="Our Method (Poisson GLMM)\n(our clusters)" if has_true_latent else "Our Method (Poisson GLMM)",
        ax=axes[panel],
        show=False,
        frameon=True,
        size=normalized_sizes,
        legend_fontsize=config.legend_fontsize,
    )
    panel += 1
    # PCA UMAP: first with true labels (when available), then with PCA clusters
    adata.obsm["X_umap"] = adata.obsm[pca_umap_key]
    if has_true_latent:
        vals = adata.obs[true_label_key].astype(str).values
        adata.obs["_true_label_str"] = vals
        sc.pl.umap(
            adata,
            color=["_true_label_str"],
            title="PCA\n(true labels)",
            ax=axes[panel],
            show=False,
            frameon=True,
            size=normalized_sizes,
            legend_fontsize=config.legend_fontsize,
        )
        del adata.obs["_true_label_str"]
        panel += 1
    sc.pl.umap(
        adata,
        color=[pca_cluster_key],
        title="PCA\n(PCA clusters)" if has_true_latent else "PCA",
        ax=axes[panel],
        show=False,
        frameon=True,
        size=normalized_sizes,
        legend_fontsize=config.legend_fontsize,
    )
    adata.obsm["X_umap"] = adata.obsm[latent_umap_key]
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if display:
        plt.show(block=True)
    plt.close(fig)
    return str(output_path.resolve())
