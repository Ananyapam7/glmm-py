"""Logging utilities for training."""

import logging
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)


class TrainingLogger:
    """Handles logging of training configuration, progress, and results.
    
    This class separates logging concerns from computation and training logic.
    """
    
    @staticmethod
    def log_training_config(
        model: Any,
        max_iter: int,
        optimize_variational_only: bool,
        track_histories: bool,
        track_every: int,
        num_checkpoints: int,
        lr_dict: Dict[str, float],
        checkpoint_iterations: list
    ) -> None:
        """Log training configuration details.
        
        Args:
            model: Model instance
            max_iter: Maximum number of iterations
            optimize_variational_only: Whether to optimize only variational parameters
            track_histories: Whether to track tensor histories
            track_every: History tracking frequency
            num_checkpoints: Number of checkpoints
            lr_dict: Learning rate dictionary
            checkpoint_iterations: List of checkpoint iteration numbers
        """
        logger.info("=" * 60)
        logger.info("TRAINING CONFIGURATION")
        logger.info("=" * 60)
        logger.info("Model Configuration:")
        logger.info(f"  - Model class: {model.__class__.__name__}")
        logger.info(f"  - Number of samples (N): {model.N}")
        logger.info(f"  - Number of dimensions (d): {model.d}")
        logger.info(f"  - Number of covariates (Q): {model.Q}")
        logger.info(f"  - Number of random effects (r): {model.r}")
        logger.info(f"  - Device: {model.device}")
        logger.info(f"  - Data type: {model.dtype}")
        logger.info(f"  - Learn offsets: {model.learn_offsets}")
        logger.info(f"  - Center offsets: {model.center_offsets}")
        logger.info("Training Parameters:")
        logger.info(f"  - Max iterations: {max_iter}")
        logger.info(f"  - Optimize variational only: {optimize_variational_only}")
        logger.info(f"  - Track histories: {track_histories}")
        logger.info(f"  - History tracking frequency: every {track_every} iterations")
        logger.info(f"  - Number of checkpoints: {num_checkpoints}")
        logger.info("  - Optimizer: Adam")
        logger.info("Learning Rates:")
        for param_name, lr in lr_dict.items():
            logger.info(f"  - {param_name}: {lr}")
        logger.info(f"Checkpoints: Will save {len(checkpoint_iterations)} checkpoints at iterations: {checkpoint_iterations}")
        logger.info("=" * 60)
    
    @staticmethod
    def log_training_start(start_timestamp: str, resumed: bool = False, start_iter: int = 0) -> None:
        """Log training start information.
        
        Args:
            start_timestamp: Timestamp string
            resumed: Whether training is being resumed from checkpoint
            start_iter: Starting iteration (if resumed)
        """
        if resumed:
            logger.info(f"Training resumed at: {start_timestamp} (starting from iteration {start_iter})")
        else:
            logger.info(f"Training started at: {start_timestamp}")
    
    @staticmethod
    def log_training_summary(
        start_timestamp: str,
        end_timestamp: str,
        total_duration: float,
        max_iter: int,
        final_metrics: Dict[str, Optional[float]],
        elbo_improvement: Optional[float],
        model: Any
    ) -> None:
        """Log training completion summary.
        
        Args:
            start_timestamp: Training start timestamp
            end_timestamp: Training end timestamp
            total_duration: Total training duration in seconds
            max_iter: Maximum number of iterations
            final_metrics: Dictionary of final metric values
            elbo_improvement: ELBO improvement (initial to final)
            model: Model instance for parameter statistics
        """
        logger.info("=" * 60)
        logger.info("TRAINING SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Training started at: {start_timestamp}")
        logger.info(f"Training completed at: {end_timestamp}")
        logger.info(f"Total training time: {total_duration:.2f} seconds ({total_duration/60:.2f} minutes)")
        logger.info(f"Total iterations: {max_iter}")
        
        # Log final metrics
        logger.info("Final Training Metrics:")
        if final_metrics.get('elbo') is not None:
            logger.info(f"  - Final ELBO: {final_metrics['elbo']:.6f}")
        if final_metrics.get('entropy') is not None:
            logger.info(f"  - Final Entropy: {final_metrics['entropy']:.6f}")
        if final_metrics.get('cross_entropy') is not None:
            logger.info(f"  - Final Cross-Entropy: {final_metrics['cross_entropy']:.6f}")
        if final_metrics.get('rho') is not None:
            logger.info(f"  - Final Rho (Expected Log-Likelihood): {final_metrics['rho']:.6f}")
        
        # Log training statistics
        logger.info("Training Statistics:")
        if elbo_improvement is not None:
            initial_elbo = final_metrics.get('elbo', 0) - elbo_improvement
            logger.info(f"  - Initial ELBO: {initial_elbo:.6f}")
            logger.info(f"  - ELBO improvement: {elbo_improvement:.6f}")
        if final_metrics.get('gpu_max_allocated_mb') is not None:
            logger.info(f"  - Peak GPU memory: {final_metrics['gpu_max_allocated_mb']:.1f} MB")
        if final_metrics.get('process_rss_mb') is not None:
            logger.info(f"  - Process RSS (final): {final_metrics['process_rss_mb']:.1f} MB")

        # Log model parameter statistics
        logger.info("Model Parameters Summary:")
        logger.info(f"  - B (fixed effects): shape {model.B.shape}, mean={model.B.mean().item():.6f}, std={model.B.std().item():.6f}")
        logger.info(f"  - R (random effects): shape {model.R.shape}, mean={model.R.mean().item():.6f}, std={model.R.std().item():.6f}")
        logger.info(f"  - o (offsets): shape {model.o.shape}, mean={model.o.mean().item():.6f}, std={model.o.std().item():.6f}")
        logger.info(f"  - mu_n (variational means): shape {model.mu_n.shape}, mean={model.mu_n.mean().item():.6f}, std={model.mu_n.std().item():.6f}")
        logger.info(f"  - log_lamda_n (variational log-precisions): shape {model.log_lamda_n.shape}, mean={model.log_lamda_n.mean().item():.6f}, std={model.log_lamda_n.std().item():.6f}")
        
        logger.info("=" * 60)
