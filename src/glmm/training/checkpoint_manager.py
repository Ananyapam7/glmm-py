"""Checkpoint manager for model training checkpoints."""

from pathlib import Path
from dataclasses import asdict, is_dataclass
from typing import Dict, Any, List, Optional

import torch


class CheckpointManager:
    """Manages saving and loading of training checkpoints.
    
    This class handles the calculation of checkpoint intervals, saving of
    checkpoint state dictionaries, and tracking of checkpoint metadata.
    """
    
    def __init__(
        self,
        run_dir: str,
        timestamp: str,
        num_checkpoints: int = 5
    ) -> None:
        """Initialize the checkpoint manager.
        
        Args:
            run_dir: Directory where checkpoints will be saved
            timestamp: Timestamp string for this training run
            num_checkpoints: Total number of checkpoints to save during training
        """
        self.run_dir = run_dir
        self.timestamp = timestamp
        self.num_checkpoints = num_checkpoints
        self.checkpoint_counter = 0
        self._checkpoint_iterations: Optional[List[int]] = None
        
    def calculate_checkpoint_intervals(self, max_iter: int) -> List[int]:
        """Calculate which iterations to save checkpoints at.
        
        Args:
            max_iter: Maximum number of training iterations
            
        Returns:
            List of iteration indices (0-indexed) where checkpoints should be saved
        """
        checkpoint_iterations: List[int] = []
        
        if self.num_checkpoints == 1:
            # Only save final checkpoint
            checkpoint_iterations = [max_iter - 1]
        else:
            # Calculate evenly spaced checkpoints including final iteration
            # For num_checkpoints=5, save at indices 0, 1, 2, 3, 4 of evenly spaced points
            for i in range(self.num_checkpoints):
                if i == self.num_checkpoints - 1:
                    # Last checkpoint is always at the final iteration
                    checkpoint_iterations.append(max_iter - 1)
                else:
                    # Evenly space the first (num_checkpoints - 1) checkpoints
                    checkpoint_iterations.append(int((i + 1) * (max_iter - 1) / self.num_checkpoints))
        
        # Remove duplicates and sort
        checkpoint_iterations = sorted(set(checkpoint_iterations))
        self._checkpoint_iterations = checkpoint_iterations
        return checkpoint_iterations
    
    def should_save_checkpoint(self, iteration: int) -> bool:
        """Check if a checkpoint should be saved at the current iteration.
        
        Args:
            iteration: Current training iteration (0-indexed)
            
        Returns:
            True if a checkpoint should be saved, False otherwise
        """
        if self._checkpoint_iterations is None:
            raise ValueError("Must call calculate_checkpoint_intervals() first")
        return iteration in self._checkpoint_iterations
    
    def build_checkpoint_state(
        self,
        model: Any,
        iteration: int,
        elbo: torch.Tensor,
        entropy: torch.Tensor,
        cross_entropy: torch.Tensor,
        rho: torch.Tensor,
        optimizer: Optional[torch.optim.Optimizer] = None
    ) -> Dict[str, Any]:
        """Build the checkpoint state dictionary.
        
        Args:
            model: The model instance to extract state from
            iteration: Current training iteration (0-indexed, will be stored as 1-indexed)
            elbo: Current ELBO value
            entropy: Current entropy value
            cross_entropy: Current cross-entropy value
            rho: Current rho (expected conditional log probability) value
            optimizer: PyTorch optimizer (optional, for resume training)
            
        Returns:
            Dictionary containing all checkpoint state information
        """
        checkpoint_state: Dict[str, Any] = {
            'iteration': iteration + 1,  # Store as 1-indexed for user-friendliness
            'timestamp': self.timestamp,
            'model_config': {
                'N': model.N,
                'd': model.d,
                'Q': model.Q,
                'r': model.r,
                'learn_offsets': model.learn_offsets,
                'center_offsets': model.center_offsets,
                'factor_prior': getattr(model, 'factor_prior', 'gaussian'),
                'residual_prior': getattr(model, 'residual_prior', 'gaussian'),
                'loading_regularization': getattr(
                    getattr(model, 'loading_regularization', None), 'kind', 'none'
                ),
                'loading_regularization_config': (
                    asdict(model.loading_regularization)
                    if is_dataclass(getattr(model, 'loading_regularization', None))
                    else None
                ),
                'factor_student_t_config': (
                    asdict(model.student_t_config)
                    if is_dataclass(getattr(model, 'student_t_config', None))
                    else None
                ),
                'residual_student_t_config': (
                    asdict(model.residual_student_t_config)
                    if is_dataclass(getattr(model, 'residual_student_t_config', None))
                    else None
                ),
            },
            'model_state': {
                'B': model.B.detach().clone(),
                'R': model.R.detach().clone(),
                'o': model.o.detach().clone(),
                'mu_n': model.mu_n.detach().clone(),
                'log_lamda_n': model.log_lamda_n.detach().clone(),
            },
            'training_metrics': {
                'elbo': elbo.item(),
                'entropy': entropy.item(),
                'cross_entropy': cross_entropy.item(),
                'rho': rho.item(),
            },
            'data': {
                'Y': model.Y,
                'X': model.X,
                'observed_mask': getattr(
                    model, 'observed_mask', torch.ones_like(model.Y, dtype=torch.bool)
                ),
            }
        }
        for name in (
            "log_D_diag", "mu", "factor_scale_shape", "factor_scale_rate",
            "residual_scale_shape", "residual_scale_rate", "ard_shape_q", "ard_rate_q",
        ):
            if hasattr(model, name):
                checkpoint_state['model_state'][name] = getattr(model, name).detach().clone()
        if optimizer is not None:
            checkpoint_state['optimizer_state'] = optimizer.state_dict()
        return checkpoint_state
    
    def save_checkpoint(
        self,
        checkpoint_state: Dict[str, Any],
        iteration: int
    ) -> str:
        """Save a checkpoint to disk.
        
        Args:
            checkpoint_state: State dictionary to save
            iteration: Current training iteration (0-indexed)
            
        Returns:
            Path to the saved checkpoint file
        """
        # Create checkpoints subdirectory if it doesn't exist
        checkpoint_dir = Path(self.run_dir) / 'checkpoints'
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.checkpoint_counter += 1
        checkpoint_filename = f'model_checkpoint_{self.checkpoint_counter:02d}_iter_{iteration+1:05d}.pt'
        checkpoint_path = checkpoint_dir / checkpoint_filename
        
        torch.save(checkpoint_state, checkpoint_path)
        return str(checkpoint_path.resolve())
    
    def get_checkpoint_info(self) -> Dict[str, Any]:
        """Get information about checkpoint configuration.
        
        Returns:
            Dictionary with checkpoint manager information
        """
        return {
            'num_checkpoints': self.num_checkpoints,
            'checkpoint_iterations': self._checkpoint_iterations,
            'run_dir': self.run_dir,
            'timestamp': self.timestamp
        }
