"""Metrics tracker for model training."""

from typing import Dict, Any, List, Optional
import torch


class MetricsTracker:
    """Tracks training metrics and parameter histories during model training.
    
    This class handles both scalar metrics (ELBO, entropy, etc.) and tensor histories
    (model parameters, variational parameters) with configurable tracking frequency.
    """
    
    def __init__(self, track_every: int = 50) -> None:
        """Initialize the metrics tracker.
        
        Args:
            track_every: Frequency for tracking tensor histories (every N iterations)
        """
        self.track_every = track_every
        self.tracked_quantities: Dict[str, List[Any]] = {
            'elbo': [],
            'entropy': [],
            'cross_entropy': [],
            'rho': [],
            'loading_penalty': [],
            'penalized_objective': [],
            'first_term': [],
            'linear_terms': [],
            'bilinear_terms': [],
            'gpu_allocated_mb': [],
            'gpu_max_allocated_mb': [],
            'process_rss_mb': [],
            'mu_n': [],
            'lambda_n': [],
            'B': [],
            'R': [],
            'o': []
        }
    
    def track_scalar(self, name: str, value: float) -> None:
        """Track a scalar metric value.
        
        Args:
            name: Name of the metric
            value: Scalar value to track
        """
        if name in self.tracked_quantities:
            self.tracked_quantities[name].append(value)
        else:
            self.tracked_quantities[name] = [value]
    
    def track_tensors(
        self,
        iteration: int,
        model: Any,
        track_histories: bool = True
    ) -> None:
        """Track tensor histories if at the tracking frequency.
        
        Args:
            iteration: Current training iteration
            model: Model instance to extract tensors from
            track_histories: Whether to track tensor histories
        """
        if track_histories and iteration % self.track_every == 0:
            if model.mu_n.numel() > 5_000_000:
                return
            self.tracked_quantities['mu_n'].append(model.mu_n.detach().clone())
            self.tracked_quantities['lambda_n'].append(
                torch.exp(model.log_lamda_n).detach().clone()
            )
            self.tracked_quantities['B'].append(model.B.detach().clone())
            self.tracked_quantities['R'].append(model.R.detach().clone())
            self.tracked_quantities['o'].append(model.o.detach().clone())
    
    def track_elbo_components(
        self,
        elbo: float,
        entropy: float,
        cross_entropy: float,
        rho: float
    ) -> None:
        """Track ELBO and its components.
        
        Args:
            elbo: ELBO value
            entropy: Entropy value
            cross_entropy: Cross-entropy value
            rho: Expected log-likelihood value
        """
        self.track_scalar('elbo', elbo)
        self.track_scalar('entropy', entropy)
        self.track_scalar('cross_entropy', cross_entropy)
        self.track_scalar('rho', rho)
    
    def track_conditional_log_prob_components(
        self,
        first_term: float,
        linear_terms_mean: float,
        bilinear_terms_mean: float
    ) -> None:
        """Track components of the conditional log probability.
        
        Args:
            first_term: First term value
            linear_terms_mean: Mean of linear terms
            bilinear_terms_mean: Mean of bilinear terms
        """
        self.track_scalar('first_term', first_term)
        self.track_scalar('linear_terms', linear_terms_mean)
        self.track_scalar('bilinear_terms', bilinear_terms_mean)

    def track_memory(self, stats: Dict[str, float]) -> None:
        """Track memory stats (e.g. from get_memory_stats_mb). Only records keys that exist in tracked_quantities."""
        for name, value in stats.items():
            self.track_scalar(name, float(value))

    def get_final_metrics(self) -> Dict[str, Optional[float]]:
        """Get final training metrics.
        
        Returns:
            Dictionary with final metric values (None if metric not tracked)
        """
        out = {
            'elbo': self.tracked_quantities['elbo'][-1] if self.tracked_quantities['elbo'] else None,
            'entropy': self.tracked_quantities['entropy'][-1] if self.tracked_quantities['entropy'] else None,
            'cross_entropy': self.tracked_quantities['cross_entropy'][-1] if self.tracked_quantities['cross_entropy'] else None,
            'rho': self.tracked_quantities['rho'][-1] if self.tracked_quantities['rho'] else None,
        }
        if self.tracked_quantities['gpu_max_allocated_mb']:
            out['gpu_max_allocated_mb'] = max(self.tracked_quantities['gpu_max_allocated_mb'])
        if self.tracked_quantities['process_rss_mb']:
            out['process_rss_mb'] = self.tracked_quantities['process_rss_mb'][-1]
        return out
    
    def get_elbo_improvement(self) -> Optional[float]:
        """Calculate ELBO improvement from initial to final.
        
        Returns:
            ELBO improvement (final - initial), or None if insufficient data
        """
        if len(self.tracked_quantities['elbo']) < 2:
            return None
        
        initial = self.tracked_quantities['elbo'][0]
        final = self.tracked_quantities['elbo'][-1]
        return final - initial if final is not None else None
