from pathlib import Path
from typing import Dict, Any, Optional, List, Union, Tuple

import matplotlib.pyplot as plt
import torch


def plot_training_history(tracked_quantities: Dict[str, List[Union[float, torch.Tensor]]], run_dir: str) -> str:
    plt.figure(figsize=(15, 15))

    label_fontsize = 8
    title_fontsize = 10

    plt.subplot(3, 3, 1)
    plt.plot(tracked_quantities['elbo'], 'b-', label='ELBO')
    plt.xlabel('Iteration', fontsize=label_fontsize)
    plt.ylabel('Value', fontsize=label_fontsize)
    plt.title('ELBO', fontsize=title_fontsize)
    plt.legend(fontsize=label_fontsize)
    plt.grid(True)

    plt.subplot(3, 3, 2)
    plt.plot(tracked_quantities['entropy'], 'g-', label='Entropy')
    plt.xlabel('Iteration', fontsize=label_fontsize)
    plt.ylabel('Value', fontsize=label_fontsize)
    plt.title('Entropy', fontsize=title_fontsize)
    plt.legend(fontsize=label_fontsize)
    plt.grid(True)

    plt.subplot(3, 3, 3)
    plt.plot(tracked_quantities['cross_entropy'], 'r-', label='Cross Entropy')
    plt.xlabel('Iteration', fontsize=label_fontsize)
    plt.ylabel('Value', fontsize=label_fontsize)
    plt.title('Cross Entropy', fontsize=title_fontsize)
    plt.legend(fontsize=label_fontsize)
    plt.grid(True)

    plt.subplot(3, 3, 4)
    plt.plot(tracked_quantities['rho'], 'm-', label='Rho')
    plt.xlabel('Iteration', fontsize=label_fontsize)
    plt.ylabel('Value', fontsize=label_fontsize)
    plt.title('Rho', fontsize=title_fontsize)
    plt.legend(fontsize=label_fontsize)
    plt.grid(True)

    plt.subplot(3, 3, 5)
    plt.plot(tracked_quantities['first_term'], 'c-', label='First Term')
    plt.xlabel('Iteration', fontsize=label_fontsize)
    plt.ylabel('Value', fontsize=label_fontsize)
    plt.title('First Term', fontsize=title_fontsize)
    plt.legend(fontsize=label_fontsize)
    plt.grid(True)

    plt.subplot(3, 3, 6)
    plt.plot(tracked_quantities['linear_terms'], 'y-', label='Linear Terms')
    plt.xlabel('Iteration', fontsize=label_fontsize)
    plt.ylabel('Value', fontsize=label_fontsize)
    plt.title('Linear Terms (mean)', fontsize=title_fontsize)
    plt.legend(fontsize=label_fontsize)
    plt.grid(True)

    plt.subplot(3, 3, 7)
    plt.plot(tracked_quantities['bilinear_terms'], 'k-', label='Bilinear Terms')
    plt.xlabel('Iteration', fontsize=label_fontsize)
    plt.ylabel('Value', fontsize=label_fontsize)
    plt.title('Bilinear Terms (mean)', fontsize=title_fontsize)
    plt.legend(fontsize=label_fontsize)
    plt.grid(True)

    plt.tight_layout()
    plots_dir = Path(run_dir) / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    path = plots_dir / 'training_history.png'
    plt.savefig(path)
    plt.close()

    if tracked_quantities.get('gpu_allocated_mb') or tracked_quantities.get('process_rss_mb'):
        plot_memory_history(tracked_quantities, run_dir)

    return str(path.resolve())


def plot_memory_history(
    tracked_quantities: Dict[str, List[Union[float, torch.Tensor]]], run_dir: str
) -> Optional[str]:
    """Plot memory usage over training in a separate figure. Saves to plots/memory_history.png."""
    has_gpu = bool(tracked_quantities.get('gpu_allocated_mb'))
    has_rss = bool(tracked_quantities.get('process_rss_mb'))
    if not has_gpu and not has_rss:
        return None

    n_plots = (1 if has_gpu else 0) + (1 if has_rss else 0)
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 5))
    if n_plots == 1:
        axes = [axes]
    idx = 0

    if has_gpu:
        ax = axes[idx]
        ax.plot(tracked_quantities['gpu_allocated_mb'], 'b-', label='GPU allocated')
        if tracked_quantities.get('gpu_max_allocated_mb'):
            ax.plot(tracked_quantities['gpu_max_allocated_mb'], 'b--', alpha=0.7, label='GPU max')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('MB')
        ax.set_title('GPU memory')
        ax.legend()
        ax.grid(True)
        idx += 1

    if has_rss:
        ax = axes[idx]
        ax.plot(tracked_quantities['process_rss_mb'], 'g-', label='Process RSS')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('MB')
        ax.set_title('Process RSS')
        ax.legend()
        ax.grid(True)

    plt.tight_layout()
    plots_dir = Path(run_dir) / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    path = plots_dir / 'memory_history.png'
    plt.savefig(path)
    plt.close()
    return str(path.resolve())


def plot_count_distribution(
    counts: Union[torch.Tensor, Any],
    output_dir: Union[str, Path],
    *,
    filename: str = "count_distribution.png",
    bins: int = 50,
    log_scale: bool = True,
    figsize: Tuple[int, int] = (10, 6)
) -> str:
    """Plot histogram of count data and save to output_dir."""
    if isinstance(counts, torch.Tensor):
        counts_np = counts.detach().cpu().numpy().flatten()
    else:
        counts_np = torch.as_tensor(counts).detach().cpu().numpy().flatten()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=figsize)
    plt.hist(counts_np, bins=bins, log=log_scale)
    plt.xlabel("Counts")
    plt.ylabel("Frequency" + (" (log scale)" if log_scale else ""))
    plt.title("Distribution of Gene Expression Counts")
    plt.tight_layout()

    path = output_dir / filename
    plt.savefig(path)
    plt.close()
    return str(path.resolve())


def plot_variational_params(
    tracked_quantities: Dict[str, List[Union[float, torch.Tensor]]],
    N: int,
    d: int,
    run_dir: str
) -> Optional[str]:
    # Check if variational parameter histories are available
    if not tracked_quantities.get('mu_n') or not tracked_quantities.get('lambda_n'):
        print("Warning: Variational parameter histories not available (track_histories=False). Skipping plot.")
        return None
    
    plt.figure(figsize=(15, 10))

    label_fontsize = 8
    title_fontsize = 10

    mu_history = torch.stack(tracked_quantities['mu_n']).cpu().numpy()
    lambda_history = torch.stack(tracked_quantities['lambda_n']).cpu().numpy()

    plt.subplot(2, 1, 1)
    for n in range(N):
        for j in range(d):
            plt.plot(mu_history[:, n, j], alpha=0.5)
    plt.xlabel('Iteration', fontsize=label_fontsize)
    plt.ylabel('Value', fontsize=label_fontsize)
    plt.title('Variational Mean (μ)', fontsize=title_fontsize)
    plt.grid(True)

    plt.subplot(2, 1, 2)
    for n in range(N):
        for j in range(d):
            plt.plot(lambda_history[:, n, j], alpha=0.5)
    plt.xlabel('Iteration', fontsize=label_fontsize)
    plt.ylabel('Value', fontsize=label_fontsize)
    plt.title('Variational Precision (λ)', fontsize=title_fontsize)
    plt.grid(True)

    plt.tight_layout()
    # Create plots subdirectory if it doesn't exist
    plots_dir = Path(run_dir) / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    path = plots_dir / 'variational_parameters.png'
    plt.savefig(path)
    plt.close()
    return str(path.resolve())


def plot_model_params(
    tracked_quantities: Dict[str, List[Union[float, torch.Tensor]]],
    d: int,
    Q: int,
    r: int,
    N: int,
    run_dir: str
) -> Optional[str]:
    # Check if model parameter histories are available
    if not tracked_quantities.get('B') or not tracked_quantities.get('R'):
        print("Warning: Model parameter histories not available (track_histories=False). Skipping plot.")
        return None
    
    plt.figure(figsize=(15, 15))

    label_fontsize = 8
    title_fontsize = 10

    B_history = torch.stack(tracked_quantities['B']).cpu().numpy()
    R_history = torch.stack(tracked_quantities['R']).cpu().numpy()

    plt.subplot(3, 1, 1)
    for i in range(d):
        for q in range(Q):
            plt.plot(B_history[:, i, q], label=f'B_{i},{q}', alpha=0.7)
    plt.xlabel('Iteration', fontsize=label_fontsize)
    plt.ylabel('Value', fontsize=label_fontsize)
    plt.title('Fixed Effects (B)', fontsize=title_fontsize)
    plt.grid(True)

    plt.subplot(3, 1, 2)
    for i in range(d):
        for r_idx in range(r):
            plt.plot(R_history[:, i, r_idx], label=f'R_{i},{r_idx}', alpha=0.7)
    plt.xlabel('Iteration', fontsize=label_fontsize)
    plt.ylabel('Value', fontsize=label_fontsize)
    plt.title('Random Effects (R)', fontsize=title_fontsize)
    plt.grid(True)

    if tracked_quantities.get('o'):
        plt.subplot(3, 1, 3)
        o_history = torch.stack(tracked_quantities['o']).cpu().numpy()
        max_n_plot = min(N, 20)
        for n in range(max_n_plot):
            plt.plot(o_history[:, n], label=f'o_{n}', alpha=0.7)
        plt.xlabel('Iteration', fontsize=label_fontsize)
        plt.ylabel('Value', fontsize=label_fontsize)
        plt.title(f'Offsets (o) - showing {max_n_plot}/{N} samples', fontsize=title_fontsize)
        plt.grid(True)

    plt.tight_layout()
    # Create plots subdirectory if it doesn't exist
    plots_dir = Path(run_dir) / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    path = plots_dir / 'model_parameters.png'
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    return str(path.resolve())




