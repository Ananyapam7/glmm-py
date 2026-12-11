"""Interactive Plotly visualization utilities for single-cell RNA-seq analysis."""

from pathlib import Path
from typing import Optional, List, Union
import numpy as np
import pandas as pd
import scanpy as sc
import torch

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


def create_interactive_marker_plot(
    adata: sc.AnnData,
    umap_key: str = "X_umap_latent",
    cluster_key: str = "leiden_latent",
    marker_genes: Optional[List[str]] = None,
    offsets: Optional[torch.Tensor] = None,
    size_min: float = 3.0,
    size_max: float = 15.0,
    output_path: Optional[Union[str, Path]] = None,
    show: bool = True,
    height: int = 600,
    width: int = 1200
) -> Optional[go.Figure]:
    """Create an interactive Plotly plot for marker gene expression on UMAP.
    
    Args:
        adata: AnnData object with UMAP coordinates and expression data
        umap_key: Key in adata.obsm for UMAP coordinates
        cluster_key: Key in adata.obs for cluster labels
        marker_genes: List of marker genes to plot. If None, uses all genes in adata.var_names
        offsets: Optional tensor of offset values for point sizes
        size_min: Minimum point size
        size_max: Maximum point size
        output_path: Path to save HTML file. If None, doesn't save.
        show: Whether to display the plot in browser
        height: Plot height in pixels
        width: Plot width in pixels
        
    Returns:
        Plotly figure object
    """
    if umap_key not in adata.obsm:
        raise ValueError(f"UMAP key '{umap_key}' not found in adata.obsm")
    
    # Get UMAP coordinates
    umap_coords = adata.obsm[umap_key]
    n_cells = umap_coords.shape[0]
    
    # Get cluster labels
    if cluster_key in adata.obs.columns:
        cluster_labels = adata.obs[cluster_key].astype(str)
    else:
        cluster_labels = np.array(['Unknown'] * n_cells)
    
    # Normalize point sizes based on offsets if provided
    if offsets is not None:
        offset_sizes = torch.exp(offsets).detach().cpu().numpy()
        min_offset, max_offset = offset_sizes.min(), offset_sizes.max()
        if max_offset == min_offset:
            point_sizes = np.full(n_cells, (size_min + size_max) / 2)
        else:
            point_sizes = (
                size_min + (offset_sizes - min_offset) / (max_offset - min_offset) * (size_max - size_min)
            )
    else:
        point_sizes = np.full(n_cells, (size_min + size_max) / 2)
    
    # Filter marker genes to those present in dataset
    if marker_genes is None:
        marker_genes = adata.var_names.tolist()
    else:
        marker_genes = [gene for gene in marker_genes if gene in adata.var_names]
    
    if not marker_genes:
        print("Warning: No marker genes found in dataset")
        return None
    
    # Limit to reasonable number for performance
    max_genes = 20
    if len(marker_genes) > max_genes:
        print(f"Warning: Limiting to first {max_genes} marker genes for performance")
        marker_genes = marker_genes[:max_genes]
    
    # Get expression data
    # Use raw counts if available, otherwise use X
    if adata.raw is not None:
        expression_data = adata.raw[:, marker_genes].X
        if hasattr(expression_data, 'toarray'):
            expression_data = expression_data.toarray()
    else:
        expression_data = adata[:, marker_genes].X
        if hasattr(expression_data, 'toarray'):
            expression_data = expression_data.toarray()
    
    # Create subplots - one for each marker gene
    n_genes = len(marker_genes)
    n_cols = min(4, n_genes)
    n_rows = (n_genes + n_cols - 1) // n_cols
    
    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=marker_genes,
        vertical_spacing=0.1,
        horizontal_spacing=0.1
    )
    
    # Create hover text with cell information
    hover_texts = []
    for i in range(n_cells):
        hover_text = (
            f"Cell: {adata.obs_names[i]}<br>"
            f"Cluster: {cluster_labels.iloc[i] if hasattr(cluster_labels, 'iloc') else cluster_labels[i]}<br>"
        )
        if 'total_counts' in adata.obs.columns:
            hover_text += f"Total counts: {adata.obs['total_counts'].iloc[i]:.0f}<br>"
        if 'pct_counts_mt' in adata.obs.columns:
            hover_text += f"MT %: {adata.obs['pct_counts_mt'].iloc[i]:.2f}%<br>"
        hover_texts.append(hover_text)
    
    # Add scatter plots for each marker gene
    for idx, gene in enumerate(marker_genes):
        row = (idx // n_cols) + 1
        col = (idx % n_cols) + 1
        
        # Get expression values for this gene
        gene_idx = marker_genes.index(gene)
        expression = expression_data[:, gene_idx]
        
        # Transform to log scale: log(1 + expression)
        log_expression = np.log1p(expression)
        
        # Sort cells by log expression value in ascending order
        # This ensures cells with strongest expression are plotted last (on top)
        sort_indices = np.argsort(log_expression)
        
        # Apply sorting to all arrays
        sorted_umap_coords = umap_coords[sort_indices]
        sorted_log_expression = log_expression[sort_indices]
        sorted_expression = expression[sort_indices]  # Keep raw for hover text
        sorted_point_sizes = point_sizes[sort_indices]
        sorted_hover_texts = [hover_texts[i] for i in sort_indices]
        
        # Create hover text with gene expression (show both raw and log)
        gene_hover_texts = [
            f"{text}Gene: {gene}<br>Expression: {expr:.2f}<br>Log(1+expr): {log_expr:.2f}"
            for text, expr, log_expr in zip(sorted_hover_texts, sorted_expression, sorted_log_expression)
        ]
        
        # Use uniform Plasma colorscale
        min_log_expr = sorted_log_expression.min()
        max_log_expr = sorted_log_expression.max()
        
        # Create scatter plot
        scatter = go.Scatter(
            x=sorted_umap_coords[:, 0],
            y=sorted_umap_coords[:, 1],
            mode='markers',
            marker=dict(
                size=sorted_point_sizes,
                color=sorted_log_expression,
                colorscale='Plasma',
                cmin=min_log_expr,
                cmax=max_log_expr,
                colorbar=dict(
                    title="Log(1+Expression)",
                    len=0.8 / n_rows,
                    y=1 - (row - 0.5) / n_rows
                ),
                showscale=True,
                line=dict(width=0.5, color='white')
            ),
            text=gene_hover_texts,
            hovertemplate='%{text}<extra></extra>',
            name=gene,
            showlegend=False
        )
        
        fig.add_trace(scatter, row=row, col=col)
    
    # Update layout
    fig.update_layout(
        title_text="Interactive Marker Gene Expression on UMAP",
        height=height * n_rows,
        width=width,
        template="plotly_white",
        hovermode='closest'
    )
    
    # Update axes
    for i in range(1, n_rows + 1):
        for j in range(1, n_cols + 1):
            idx = (i - 1) * n_cols + (j - 1)
            if idx < n_genes:
                fig.update_xaxes(title_text="UMAP 1", row=i, col=j)
                fig.update_yaxes(title_text="UMAP 2", row=i, col=j)
    
    # Save if path provided
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(output_path))
    
    # Show plot
    if show:
        fig.show()
    
    return fig


def create_interactive_cluster_plot(
    adata: sc.AnnData,
    umap_key: str = "X_umap_latent",
    cluster_key: str = "leiden_latent",
    offsets: Optional[torch.Tensor] = None,
    size_min: float = 3.0,
    size_max: float = 15.0,
    output_path: Optional[Union[str, Path]] = None,
    show: bool = True,
    height: int = 800,
    width: int = 1200
) -> Optional[go.Figure]:
    """Create an interactive Plotly plot showing clusters and QC metrics on UMAP.
    
    Args:
        adata: AnnData object with UMAP coordinates
        umap_key: Key in adata.obsm for UMAP coordinates
        cluster_key: Key in adata.obs for cluster labels
        offsets: Optional tensor of offset values for point sizes
        size_min: Minimum point size
        size_max: Maximum point size
        output_path: Path to save HTML file. If None, doesn't save.
        show: Whether to display the plot in browser
        height: Plot height in pixels
        width: Plot width in pixels
        
    Returns:
        Plotly figure object
    """
    if umap_key not in adata.obsm:
        raise ValueError(f"UMAP key '{umap_key}' not found in adata.obsm")
    
    # Get UMAP coordinates
    umap_coords = adata.obsm[umap_key]
    n_cells = umap_coords.shape[0]
    
    # Get cluster labels
    if cluster_key in adata.obs.columns:
        cluster_labels = adata.obs[cluster_key].astype(str)
        unique_clusters = sorted(cluster_labels.unique())
    else:
        cluster_labels = np.array(['Unknown'] * n_cells)
        unique_clusters = ['Unknown']
    
    # Normalize point sizes
    if offsets is not None:
        offset_sizes = torch.exp(offsets).detach().cpu().numpy()
        min_offset, max_offset = offset_sizes.min(), offset_sizes.max()
        if max_offset == min_offset:
            point_sizes = np.full(n_cells, (size_min + size_max) / 2)
        else:
            point_sizes = (
                size_min + (offset_sizes - min_offset) / (max_offset - min_offset) * (size_max - size_min)
            )
    else:
        point_sizes = np.full(n_cells, (size_min + size_max) / 2)
    
    # Create subplots: clusters, total_counts, pct_counts_mt, phase (if available)
    plot_keys = [cluster_key]
    plot_titles = ["Clusters"]
    
    if 'total_counts' in adata.obs.columns:
        plot_keys.append('total_counts')
        plot_titles.append('Total Counts')
    if 'pct_counts_mt' in adata.obs.columns:
        plot_keys.append('pct_counts_mt')
        plot_titles.append('MT %')
    if 'phase' in adata.obs.columns:
        plot_keys.append('phase')
        plot_titles.append('Cell Cycle Phase')
    
    n_plots = len(plot_keys)
    n_cols = min(2, n_plots)
    n_rows = (n_plots + n_cols - 1) // n_cols
    
    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=plot_titles,
        vertical_spacing=0.15,
        horizontal_spacing=0.1
    )
    
    # Create hover text
    hover_texts = []
    for i in range(n_cells):
        hover_text = f"Cell: {adata.obs_names[i]}<br>"
        if cluster_key in adata.obs.columns:
            if hasattr(cluster_labels, 'iloc'):
                hover_text += f"Cluster: {cluster_labels.iloc[i]}<br>"
            else:
                hover_text += f"Cluster: {cluster_labels[i]}<br>"
        if 'total_counts' in adata.obs.columns:
            hover_text += f"Total counts: {adata.obs['total_counts'].iloc[i]:.0f}<br>"
        if 'pct_counts_mt' in adata.obs.columns:
            hover_text += f"MT %: {adata.obs['pct_counts_mt'].iloc[i]:.2f}%<br>"
        if 'phase' in adata.obs.columns:
            hover_text += f"Phase: {adata.obs['phase'].iloc[i]}<br>"
        hover_texts.append(hover_text)
    
    # Add plots
    for idx, (key, title) in enumerate(zip(plot_keys, plot_titles)):
        row = (idx // n_cols) + 1
        col = (idx % n_cols) + 1
        
        if key == cluster_key:
            # Color by cluster - use categorical colors
            if px is None:
                colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                         '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
            else:
                colors = px.colors.qualitative.Set3
            n_colors = len(colors)
            
            for cluster_idx, cluster in enumerate(unique_clusters):
                if hasattr(cluster_labels, 'values'):
                    mask = cluster_labels.values == cluster
                else:
                    mask = cluster_labels == cluster
                cluster_color = colors[cluster_idx % n_colors]
                
                scatter = go.Scatter(
                    x=umap_coords[mask, 0],
                    y=umap_coords[mask, 1],
                    mode='markers',
                    marker=dict(
                        size=point_sizes[mask],
                        color=cluster_color,
                        line=dict(width=0.5, color='white'),
                        opacity=0.8
                    ),
                    text=[hover_texts[i] for i in range(n_cells) if mask[i]],
                    hovertemplate='%{text}<extra></extra>',
                    name=f"Cluster {cluster}",
                    legendgroup=cluster,
                    showlegend=(row == 1 and col == 1)  # Only show legend for first plot
                )
                fig.add_trace(scatter, row=row, col=col)
        else:
            # Check if this is a categorical column (string/object dtype)
            values = adata.obs[key].values
            is_categorical = values.dtype == 'object' or values.dtype.name == 'category'
            
            if is_categorical:
                # Handle categorical values like clusters
                unique_values = sorted(pd.Series(values).unique())
                if px is None:
                    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                             '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
                else:
                    colors = px.colors.qualitative.Set3
                n_colors = len(colors)
                
                for val_idx, val in enumerate(unique_values):
                    mask = values == val
                    val_color = colors[val_idx % n_colors]
                    
                    scatter = go.Scatter(
                        x=umap_coords[mask, 0],
                        y=umap_coords[mask, 1],
                        mode='markers',
                        marker=dict(
                            size=point_sizes[mask],
                            color=val_color,
                            line=dict(width=0.5, color='white'),
                            opacity=0.8
                        ),
                        text=[hover_texts[i] for i in range(n_cells) if mask[i]],
                        hovertemplate='%{text}<extra></extra>',
                        name=str(val),
                        legendgroup=str(val),
                        showlegend=(row == 1 and col == 1)
                    )
                    fig.add_trace(scatter, row=row, col=col)
            else:
                # Color by continuous value
                scatter = go.Scatter(
                    x=umap_coords[:, 0],
                    y=umap_coords[:, 1],
                    mode='markers',
                    marker=dict(
                        size=point_sizes,
                        color=values,
                        colorscale='Viridis',
                        colorbar=dict(
                            title=title,
                            len=0.8 / n_rows,
                            y=1 - (row - 0.5) / n_rows,
                            x=1.18,  # Move colorbar further to the right, after legend
                            xanchor='left',
                            xpad=10  # Add padding from plot edge
                        ),
                        showscale=True,
                        line=dict(width=0.5, color='white')
                    ),
                    text=hover_texts,
                    hovertemplate='%{text}<extra></extra>',
                    showlegend=False
                )
                fig.add_trace(scatter, row=row, col=col)
    
    # Update layout
    fig.update_layout(
        title_text="Interactive UMAP Visualization",
        height=height * n_rows,
        width=width,
        template="plotly_white",
        hovermode='closest',
        legend=dict(
            x=1.05,  # Position legend to the right of plot, before colorbar
            y=1.0,   # Align to top
            xanchor='left',  # Anchor to left edge of legend
            yanchor='top',   # Anchor to top edge of legend
            bgcolor='rgba(255,255,255,0.8)',  # Semi-transparent background
            bordercolor='rgba(0,0,0,0.2)',    # Light border
            borderwidth=1
        ),
        margin=dict(r=280)  # Add right margin to accommodate both legend and colorbar
    )
    
    # Update axes
    for i in range(1, n_rows + 1):
        for j in range(1, n_cols + 1):
            idx = (i - 1) * n_cols + (j - 1)
            if idx < n_plots:
                fig.update_xaxes(title_text="UMAP 1", row=i, col=j)
                fig.update_yaxes(title_text="UMAP 2", row=i, col=j)
    
    # Save if path provided
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(output_path))
    
    # Show plot
    if show:
        fig.show()
    
    return fig

