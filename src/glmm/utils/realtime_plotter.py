"""Real-time plotting utilities for monitoring training progress."""

import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Any
import time


class RealTimePlotter:
    """Real-time plotting for monitoring training progress.
    
    This class creates and updates plots in real-time during training,
    allowing users to monitor metrics as they evolve.
    """
    
    def __init__(
        self,
        update_every: int = 10,
        plot_every_n_iter: Optional[int] = None,
        plot_every_n_seconds: Optional[float] = None,
        show_plots: bool = True
    ):
        """Initialize the real-time plotter.
        
        Args:
            update_every: Update plots every N iterations (default: 10)
            plot_every_n_iter: Alternative: update every N iterations
            plot_every_n_seconds: Alternative: update every N seconds (None = disabled)
            show_plots: Whether to display plots (default: True)
        """
        self.update_every = update_every if plot_every_n_iter is None else plot_every_n_iter
        self.plot_update_every_seconds = plot_every_n_seconds
        self.show_plots = show_plots
        self.last_plot_time = time.time()
        
        # Initialize figure and axes if showing plots
        if self.show_plots:
            # Use default matplotlib backend (no need to try multiple backends)
            plt.ion()  # Turn on interactive mode only when showing plots
            self.fig, self.axes = self._create_figure()
            plt.show(block=False)
        else:
            self.fig = None
            self.axes = None
    
    def _create_figure(self):
        """Create figure with subplots for different metrics."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle('Training Progress - Real-Time Monitoring', fontsize=14, fontweight='bold')
        
        # ELBO plot
        axes[0, 0].set_title('ELBO', fontsize=10)
        axes[0, 0].set_xlabel('Iteration')
        axes[0, 0].set_ylabel('ELBO')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Entropy plot
        axes[0, 1].set_title('Entropy', fontsize=10)
        axes[0, 1].set_xlabel('Iteration')
        axes[0, 1].set_ylabel('Entropy')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Cross-Entropy plot
        axes[1, 0].set_title('Cross-Entropy', fontsize=10)
        axes[1, 0].set_xlabel('Iteration')
        axes[1, 0].set_ylabel('Cross-Entropy')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Rho plot
        axes[1, 1].set_title('Rho (Expected Log-Likelihood)', fontsize=10)
        axes[1, 1].set_xlabel('Iteration')
        axes[1, 1].set_ylabel('Rho')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig, axes
    
    def should_update(self, iteration: int) -> bool:
        """Check if plots should be updated.
        
        Args:
            iteration: Current iteration number
            
        Returns:
            True if plots should be updated, False otherwise
        """
        if not self.show_plots:
            return False
        
        # Check iteration-based update
        if iteration % self.update_every == 0:
            return True
        
        # Check time-based update if specified
        if self.plot_update_every_seconds is not None:
            current_time = time.time()
            if current_time - self.last_plot_time >= self.plot_update_every_seconds:
                self.last_plot_time = current_time
                return True
        
        return False
    
    def update_plots(
        self,
        tracked_quantities: Dict[str, List[Any]],
        iteration: int
    ) -> None:
        """Update plots with current training metrics.
        
        Args:
            tracked_quantities: Dictionary of tracked metrics
            iteration: Current iteration number
        """
        if not self.show_plots or self.fig is None:
            return
        
        # Get current data lengths
        elbo_data = tracked_quantities.get('elbo', [])
        entropy_data = tracked_quantities.get('entropy', [])
        cross_entropy_data = tracked_quantities.get('cross_entropy', [])
        rho_data = tracked_quantities.get('rho', [])
        
        if not elbo_data:
            return  # No data yet
        
        # Update ELBO plot
        self.axes[0, 0].clear()
        self.axes[0, 0].plot(elbo_data, 'b-', linewidth=1.5, label='ELBO')
        self.axes[0, 0].set_title(f'ELBO (iter {iteration+1})', fontsize=10)
        self.axes[0, 0].set_xlabel('Iteration')
        self.axes[0, 0].set_ylabel('ELBO')
        self.axes[0, 0].grid(True, alpha=0.3)
        if elbo_data:
            self.axes[0, 0].axhline(y=elbo_data[-1], color='r', linestyle='--', alpha=0.5, label=f'Current: {elbo_data[-1]:.2f}')
        self.axes[0, 0].legend(fontsize=8)
        
        # Update Entropy plot
        self.axes[0, 1].clear()
        if entropy_data:
            self.axes[0, 1].plot(entropy_data, 'g-', linewidth=1.5, label='Entropy')
        self.axes[0, 1].set_title(f'Entropy (iter {iteration+1})', fontsize=10)
        self.axes[0, 1].set_xlabel('Iteration')
        self.axes[0, 1].set_ylabel('Entropy')
        self.axes[0, 1].grid(True, alpha=0.3)
        if entropy_data:
            self.axes[0, 1].axhline(y=entropy_data[-1], color='r', linestyle='--', alpha=0.5, label=f'Current: {entropy_data[-1]:.2f}')
            self.axes[0, 1].legend(fontsize=8)
        
        # Update Cross-Entropy plot
        self.axes[1, 0].clear()
        if cross_entropy_data:
            self.axes[1, 0].plot(cross_entropy_data, 'r-', linewidth=1.5, label='Cross-Entropy')
        self.axes[1, 0].set_title(f'Cross-Entropy (iter {iteration+1})', fontsize=10)
        self.axes[1, 0].set_xlabel('Iteration')
        self.axes[1, 0].set_ylabel('Cross-Entropy')
        self.axes[1, 0].grid(True, alpha=0.3)
        if cross_entropy_data:
            self.axes[1, 0].axhline(y=cross_entropy_data[-1], color='b', linestyle='--', alpha=0.5, label=f'Current: {cross_entropy_data[-1]:.2f}')
            self.axes[1, 0].legend(fontsize=8)
        
        # Update Rho plot
        self.axes[1, 1].clear()
        if rho_data:
            self.axes[1, 1].plot(rho_data, 'm-', linewidth=1.5, label='Rho')
        self.axes[1, 1].set_title(f'Rho (iter {iteration+1})', fontsize=10)
        self.axes[1, 1].set_xlabel('Iteration')
        self.axes[1, 1].set_ylabel('Rho')
        self.axes[1, 1].grid(True, alpha=0.3)
        if rho_data:
            self.axes[1, 1].axhline(y=rho_data[-1], color='r', linestyle='--', alpha=0.5, label=f'Current: {rho_data[-1]:.2f}')
            self.axes[1, 1].legend(fontsize=8)
        
        plt.tight_layout()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
    
    def close(self) -> None:
        """Close the plotting window."""
        if self.fig is not None:
            plt.close(self.fig)
