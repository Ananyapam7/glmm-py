from typing import Optional, Dict, Any, List

import torch

from glmm.utils.helpers import get_logger, TrainingConfig
import glmm.utils.io_utils as io_utils
import glmm.utils.plot_utils as plots
from glmm.training.trainer import Trainer
from glmm.training.metrics_tracker import MetricsTracker

# Set up logger for this module
logger = get_logger(__name__)


class GLMM:
    """Base class for Generalized Linear Mixed Models with variational inference.
    
    This class provides common functionality for GLMM models including:
    - Variational inference with ELBO computation
    - Training with different learning rates per parameter group
    - Model persistence (save/load)
    - Visualization utilities
    
    Subclasses should implement:
    - __init__: Model-specific initialization
    - init_model_params: Model-specific parameter initialization
    - init_var_params: Model-specific variational parameter initialization
    - expCondLogProb: Model-specific expected conditional log probability
    """
    
    # Type annotations for class attributes
    Y: torch.Tensor
    X: torch.Tensor
    N: int
    d: int
    Q: int
    r: int
    device: torch.device
    dtype: torch.dtype
    learn_offsets: bool
    center_offsets: bool
    timestamp: str
    run_dir: str
    metrics_tracker: Optional[MetricsTracker]
    B: torch.Tensor
    R: torch.Tensor
    o: torch.Tensor
    log_lamda_n: torch.Tensor
    mu_n: torch.Tensor
    lamda_n: torch.Tensor
    m_n: torch.Tensor
    S_n: torch.Tensor
    elbo: torch.Tensor
    entropy: torch.Tensor
    cross_entropy: torch.Tensor
    rho: torch.Tensor
    
    @property
    def tracked_quantities(self) -> Dict[str, List[Any]]:
        """Access tracked quantities via metrics_tracker for backward compatibility."""
        if self.metrics_tracker is None:
            return {}
        return self.metrics_tracker.tracked_quantities
        
    def _current_offsets(self) -> torch.Tensor:
        """Return offsets (centered if requested) without modifying gradients."""
        o = self.o
        if self.center_offsets:
            return o - o.mean()
        return o
        
    def compute_elbo(self) -> torch.Tensor:
        """Compute ELBO (optimized: element-wise ops, no full diagonal matrices).
        
        Optimizations:
        1. Avoid creating (N, d, d) diagonal matrices - use element-wise operations
        2. Compute m_n and variance terms without (N, r, d) cache; use smaller intermediates
        
        The linear predictor includes offsets:
        eta_{nd} = X_n^T B_d + R_d^T z_n + o_n
        """
        self.lamda_n = torch.exp(self.log_lamda_n).clamp(min=1e-6, max=1e6)
        row_chunk = min(self.N, int(getattr(self, "row_chunk_size", 64)))
        feature_chunk = min(self.d, int(getattr(self, "rho_chunk_size", 2048)))
        Rt_Lambda_R = torch.empty(self.N, self.r, self.r, dtype=self.dtype, device=self.device)
        for n0 in range(0, self.N, row_chunk):
            n1 = min(self.N, n0 + row_chunk)
            acc = torch.zeros(n1 - n0, self.r, self.r, dtype=self.dtype, device=self.device)
            lam_rows = self.lamda_n[n0:n1, :]
            for j0 in range(0, self.d, feature_chunk):
                j1 = min(self.d, j0 + feature_chunk)
                Rj = self.R[j0:j1, :]
                weighted_R = lam_rows[:, j0:j1].unsqueeze(-1) * Rj.unsqueeze(0)
                acc = acc + torch.matmul(Rj.T.unsqueeze(0), weighted_R)
            Rt_Lambda_R[n0:n1, :, :] = acc

        Rt_Lambda_R_plus_I = Rt_Lambda_R + self._I_r
        self.S_n = torch.linalg.inv(Rt_Lambda_R_plus_I)

        o = self._current_offsets()
        t = torch.zeros(self.N, self.r, dtype=self.dtype, device=self.device)
        for j0 in range(0, self.d, feature_chunk):
            j1 = min(self.d, j0 + feature_chunk)
            nu_chunk = self.mu_n[:, j0:j1] - o[:, None] - torch.matmul(
                self.X, self.B[j0:j1, :].T
            )
            t = t + (self.lamda_n[:, j0:j1] * nu_chunk) @ self.R[j0:j1, :]
        self.m_n = torch.einsum('nrs,ns->nr', self.S_n, t)
        
        # KL divergence terms
        # Optimized trace: sum of diagonal elements
        self.cross_entropy = 0.5 * (torch.sum(torch.diagonal(self.S_n, dim1=1, dim2=2)) + torch.sum(self.m_n**2))
        self.entropy = 0.5 * torch.sum(torch.logdet(self.S_n))

        # Expected conditional log probability (includes offsets)
        self.rho = self.expCondLogProb()

        self.elbo = self.entropy - self.cross_entropy + self.rho
        return self.elbo

    def train(
        self,
        config: Optional[TrainingConfig] = None,
        max_iter: Optional[int] = None,
        lr_dict: Optional[Dict[str, float]] = None,
        optimize_variational_only: Optional[bool] = None,
        track_histories: Optional[bool] = None,
        num_checkpoints: Optional[int] = None,
        track_every: Optional[int] = None,
        resume_from_checkpoint: Optional[str] = None
    ) -> None:
        """Train the model using variational inference with different learning rates for each parameter type
        
        This method supports two usage patterns:
        1. Using TrainingConfig (recommended):
           ```python
           config = TrainingConfig(max_iter=500, lr_R=0.002)
           model.train(config=config)
           ```
        
        2. Using individual parameters (backward compatible):
           ```python
           model.train(max_iter=500, lr_dict={'R': 0.002, ...})
           ```
        
        Args:
            config: TrainingConfig object with all training settings. If provided,
                   other parameters are ignored (except for explicit overrides).
            max_iter: Maximum number of iterations (overrides config if provided)
            lr_dict: Dictionary of learning rates for each parameter type.
                   Keys should be 'R', 'B', 'o', 'log_lamda_n', 'mu_n'.
                   If None, uses default learning rates from config.
            optimize_variational_only: If True, only optimize variational parameters
            track_histories: If True, track vector/tensor histories (B, R, o, mu_n, lambda_n).
                           Scalar histories (elbo, entropy, etc.) are always tracked.
            num_checkpoints: Number of checkpoints to save during training
            track_every: Frequency for tracking tensor histories
            resume_from_checkpoint: Path to checkpoint file to resume from (optional)
        """
        # Determine which config to use
        if config is None:
            # Use individual parameters or defaults
            config = TrainingConfig(
                max_iter=max_iter if max_iter is not None else 1000,
                optimize_variational_only=optimize_variational_only if optimize_variational_only is not None else False,
                track_histories=track_histories if track_histories is not None else True,
                num_checkpoints=num_checkpoints if num_checkpoints is not None else 5,
                track_every=track_every if track_every is not None else 50
            )
            # Override learning rates if provided
            if lr_dict is not None:
                config.lr_R = lr_dict.get('R', config.lr_R)
                config.lr_B = lr_dict.get('B', config.lr_B)
                config.lr_o = lr_dict.get('o', config.lr_o)
                config.lr_log_lamda_n = lr_dict.get('log_lamda_n', config.lr_log_lamda_n)
                config.lr_mu_n = lr_dict.get('mu_n', config.lr_mu_n)
        else:
            # Override config values with provided parameters (if any)
            if max_iter is not None:
                config.max_iter = max_iter
            if optimize_variational_only is not None:
                config.optimize_variational_only = optimize_variational_only
            if track_histories is not None:
                config.track_histories = track_histories
            if num_checkpoints is not None:
                config.num_checkpoints = num_checkpoints
            if track_every is not None:
                config.track_every = track_every
            if lr_dict is not None:
                config.lr_R = lr_dict.get('R', config.lr_R)
                config.lr_B = lr_dict.get('B', config.lr_B)
                config.lr_o = lr_dict.get('o', config.lr_o)
                config.lr_log_lamda_n = lr_dict.get('log_lamda_n', config.lr_log_lamda_n)
                config.lr_mu_n = lr_dict.get('mu_n', config.lr_mu_n)

        # Optional prefit (core methodology): run before main training if model supports it
        if config.run_prefit and hasattr(self, 'run_prefit'):
            self.run_prefit(config)

        # Optional variational warmup: optimize only mu_n, log_lamda_n; ELBO is tracked
        if getattr(config, 'run_variational_warmup', False):
            n_warmup = getattr(config, 'variational_warmup_iterations', 100)
            logger.info(
                "Running variational warmup: %s iterations (optimize_variational_only=True)",
                n_warmup,
            )
            self.metrics_tracker = MetricsTracker(track_every=config.track_every)
            warmup_config = TrainingConfig(
                max_iter=n_warmup,
                optimize_variational_only=True,
                track_every=config.track_every,
                track_histories=config.track_histories,
                num_checkpoints=0,
                use_scheduler=False,
                lr_log_lamda_n=config.lr_log_lamda_n,
                lr_mu_n=config.lr_mu_n,
                optimizer_type=config.optimizer_type,
                optimizer_kwargs=config.optimizer_kwargs,
            )
            warmup_trainer = Trainer(self, warmup_config, metrics_tracker=self.metrics_tracker)
            warmup_trainer.train()

        # Single entry point: Trainer owns optimizer, scheduler, checkpoints, metrics
        trainer = Trainer(
            self,
            config,
            resume_from_checkpoint=resume_from_checkpoint,
            metrics_tracker=getattr(self, 'metrics_tracker', None),
        )
        trainer.train()

    def train_ilrs(
        self,
        config: Optional[TrainingConfig] = None,
        max_iter: Optional[int] = None,
        lr_dict: Optional[Dict[str, float]] = None,
        optimize_variational_only: Optional[bool] = None,
        track_histories: Optional[bool] = None,
        num_checkpoints: Optional[int] = None,
        track_every: Optional[int] = None,
        resume_from_checkpoint: Optional[str] = None,
    ) -> None:
        """Train the model using ILRS. Same config interface and infrastructure as train():
        ELBO tracking, plotting, parameter tracking, checkpoints, logging.
        Uses Trainer.train_ilrs() and train_step_ilrs() for the loop (customize there).
        """
        if config is None:
            config = TrainingConfig(
                max_iter=max_iter if max_iter is not None else 1000,
                optimize_variational_only=optimize_variational_only if optimize_variational_only is not None else False,
                track_histories=track_histories if track_histories is not None else True,
                num_checkpoints=num_checkpoints if num_checkpoints is not None else 5,
                track_every=track_every if track_every is not None else 50,
            )
            if lr_dict is not None:
                config.lr_R = lr_dict.get('R', config.lr_R)
                config.lr_B = lr_dict.get('B', config.lr_B)
                config.lr_o = lr_dict.get('o', config.lr_o)
                config.lr_log_lamda_n = lr_dict.get('log_lamda_n', config.lr_log_lamda_n)
                config.lr_mu_n = lr_dict.get('mu_n', config.lr_mu_n)
        else:
            if max_iter is not None:
                config.max_iter = max_iter
            if optimize_variational_only is not None:
                config.optimize_variational_only = optimize_variational_only
            if track_histories is not None:
                config.track_histories = track_histories
            if num_checkpoints is not None:
                config.num_checkpoints = num_checkpoints
            if track_every is not None:
                config.track_every = track_every
            if lr_dict is not None:
                config.lr_R = lr_dict.get('R', config.lr_R)
                config.lr_B = lr_dict.get('B', config.lr_B)
                config.lr_o = lr_dict.get('o', config.lr_o)
                config.lr_log_lamda_n = lr_dict.get('log_lamda_n', config.lr_log_lamda_n)
                config.lr_mu_n = lr_dict.get('mu_n', config.lr_mu_n)

        if config.run_prefit and hasattr(self, 'run_prefit'):
            self.run_prefit(config)

        if getattr(config, 'run_variational_warmup', False):
            n_warmup = getattr(config, 'variational_warmup_iterations', 100)
            logger.info(
                "Running variational warmup: %s iterations (optimize_variational_only=True)",
                n_warmup,
            )
            self.metrics_tracker = MetricsTracker(track_every=config.track_every)
            warmup_config = TrainingConfig(
                max_iter=n_warmup,
                optimize_variational_only=True,
                track_every=config.track_every,
                track_histories=config.track_histories,
                num_checkpoints=0,
                use_scheduler=False,
                lr_log_lamda_n=config.lr_log_lamda_n,
                lr_mu_n=config.lr_mu_n,
                optimizer_type=config.optimizer_type,
                optimizer_kwargs=config.optimizer_kwargs,
            )
            warmup_trainer = Trainer(self, warmup_config, metrics_tracker=self.metrics_tracker)
            warmup_trainer.train()

        # IRLS: optimizer only (B, R, o); sites updated analytically in train_step_ilrs
        config_ilrs = TrainingConfig.from_dict(
            {**config.to_dict(), "optimize_variational_sites": False}
        )
        trainer = Trainer(
            self,
            config_ilrs,
            resume_from_checkpoint=resume_from_checkpoint,
            metrics_tracker=getattr(self, 'metrics_tracker', None),
        )
        trainer.train_ilrs()

    def save_final_values(self, filename: str = 'final_values.csv') -> str:
        """Save final values to CSV. Wrapper for io_utils.save_final_values."""
        return io_utils.save_final_values(self, filename)
    
    def save_model_parameters(self, filename: str = 'model_parameters.pkl') -> str:
        """Save model parameters to pickle. Wrapper for io_utils.save_model_parameters."""
        return io_utils.save_model_parameters(self, filename)

    def save_compact_summary(self, filename: str = 'summary.json') -> str:
        """Save compact paper-run metrics without dense per-entry outputs."""
        return io_utils.save_compact_summary(self, filename)
    
    def load_model_parameters(self, filename: str) -> Dict[str, Any]:
        """Load model parameters from pickle. Wrapper for io_utils.load_model_parameters."""
        return io_utils.load_model_parameters(filename)
    
    def save_as_h5ad(self, filename: str = 'trained_model.h5ad', 
                     gene_names: Optional[List[str]] = None,
                     cell_names: Optional[List[str]] = None) -> str:
        """Save model to h5ad format. Wrapper for io_utils.save_as_h5ad."""
        return io_utils.save_as_h5ad(self, filename, gene_names, cell_names)
    
    def load_from_h5ad(self, filename: str) -> Any:
        """Load model from h5ad format. Wrapper for io_utils.load_from_h5ad."""
        return io_utils.load_from_h5ad(filename)
    
    def plot_training_history(self) -> Optional[str]:
        """Plot training history. Wrapper for plot_utils.plot_training_history."""
        return plots.plot_training_history(self.tracked_quantities, self.run_dir)
    
    def plot_variational_params(self) -> Optional[str]:
        """Plot variational parameters. Wrapper for plot_utils.plot_variational_params."""
        return plots.plot_variational_params(self.tracked_quantities, self.N, self.d, self.run_dir)
    
    def plot_model_params(self) -> Optional[str]:
        """Plot model parameters. Wrapper for plot_utils.plot_model_params."""
        return plots.plot_model_params(self.tracked_quantities, self.d, self.Q, self.r, self.N, self.run_dir)
