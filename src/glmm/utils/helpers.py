import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, Any, Union

import numpy as np
import torch


def get_memory_stats_mb(device: torch.device) -> Dict[str, float]:
    """Current and peak memory usage in MB for logging.

    On CUDA: returns gpu_allocated_mb and gpu_max_allocated_mb.
    If psutil is available, also returns process_rss_mb (process RSS in MB).

    Args:
        device: Model/tensor device (used for CUDA stats).

    Returns:
        Dict with keys such as 'gpu_allocated_mb', 'gpu_max_allocated_mb', 'process_rss_mb'.
    """
    stats: Dict[str, float] = {}
    if device.type == "cuda":
        stats["gpu_allocated_mb"] = torch.cuda.memory_allocated(device) / (1024**2)
        stats["gpu_max_allocated_mb"] = torch.cuda.max_memory_allocated(device) / (1024**2)
    try:
        import psutil
        proc = psutil.Process()
        stats["process_rss_mb"] = proc.memory_info().rss / (1024**2)
    except Exception:
        pass
    return stats


@dataclass
class TrainingConfig:
    """Unified configuration for training GLMM models.
    
    This config includes all training-related settings: learning rates,
    iteration limits, tracking options, optimizer configuration, and
    learning rate scheduling.
    
    Example with learning rate scheduler:
        ```python
        # StepLR: reduce LR by factor every step_size iterations
        config = TrainingConfig(
            max_iter=5000,
            use_scheduler=True,
            scheduler_type="StepLR",
            scheduler_kwargs={"step_size": 1000, "gamma": 0.5}
        )
        
        # ExponentialLR: multiply LR by gamma every iteration
        config = TrainingConfig(
            use_scheduler=True,
            scheduler_type="ExponentialLR",
            scheduler_kwargs={"gamma": 0.999}
        )
        
        # CosineAnnealingLR: cosine annealing schedule
        config = TrainingConfig(
            max_iter=5000,
            use_scheduler=True,
            scheduler_type="CosineAnnealingLR",
            scheduler_kwargs={"eta_min": 0.001}
        )
        
        # ReduceLROnPlateau: reduce LR when metric plateaus (DEFAULT)
        # This is now the default scheduler - no need to specify if using defaults
        config = TrainingConfig()  # Uses ReduceLROnPlateau with patience=200 by default
        
        # Or customize the patience:
        config = TrainingConfig(
            scheduler_kwargs={"mode": "max", "factor": 0.5, "patience": 500, "min_lr": 0.001}
        )
        ```
    """
    # Learning rates for different parameter groups
    lr_R: float = 0.05
    lr_B: float = 0.05
    lr_o: float = 0.05
    lr_log_lamda_n: float = 0.05
    lr_mu_n: float = 0.05
    
    # Training settings
    max_iter: int = 1000
    optimize_variational_only: bool = False
    track_histories: bool = True
    num_checkpoints: int = 5
    track_every: int = 50

    # Optional prefit (core methodology): prefit B then init R from SVD before main training
    run_prefit: bool = False
    prefit_steps: int = 25
    prefit_max_genes_for_svd: int = 5000
    # Safe initialization (the only scheme; see initialization_theory.tex):
    # rank-0 GLM B -> GLM-anchored Laplace sites -> budget-scaled loadings R.
    init_v_bud: float = 0.25        # per-gene latent-variance budget
    init_kappa: float = 1e2         # spectral budget on R^T Lambda R (=> S_n >= (1+kappa)^-1 I)
    init_m_eta: float = 0.1         # mean-shift budget on |r_d^T m_n|
    init_pearson_clip: float = 10.0
    init_eps_user: float = 1.0

    # Optional variational warmup: optimize only mu_n and log_lamda_n for N iters (ELBO tracked)
    run_variational_warmup: bool = False
    variational_warmup_iterations: int = 100

    # Optimizer settings
    optimizer_type: str = "Adam"  # Options: "Adam", "SGD", "RMSprop", etc.
    optimizer_kwargs: Dict[str, Any] = field(default_factory=dict)
    
    # Real-time plotting settings
    enable_realtime_plots: bool = False  # Enable real-time plotting during training
    plot_update_every: int = 10  # Update plots every N iterations
    plot_update_every_seconds: Optional[float] = None  # Alternative: update every N seconds (None = disabled)

    # Learning rate scheduler settings
    use_scheduler: bool = True  # Enable learning rate scheduling
    scheduler_type: str = "ReduceLROnPlateau"  # Options: "StepLR", "ExponentialLR", "CosineAnnealingLR", "ReduceLROnPlateau", "MultiStepLR"
    scheduler_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        "mode": "max",  # Maximize ELBO
        "factor": 0.5,  # Reduce LR by 50%
        "patience": 200,  # Wait 200 iterations before reducing
        "min_lr": 0.001  # Minimum learning rate
    })  # Scheduler-specific arguments

    # IRLS: when False, optimizer only updates (B, R, o); sites (mu_n, lambda_n) updated analytically
    optimize_variational_sites: bool = True  # Set False by train_ilrs()
    # Analytic site-update mode for train_ilrs(): "irls" (default), "ep", or "natural_grad"
    site_update: str = "irls"
    # IRLS/EP inner loop and damping (used when train_ilrs / update_sites_*)
    ilrs_inner_steps: int = 3  # Number of analytic site updates per outer step
    ilrs_wmin: float = 1e-4
    ilrs_wmax: float = 1e4
    ilrs_mu_min: float = -20.0
    ilrs_mu_max: float = 20.0
    ilrs_alpha: float = 0.5  # Damping: new = (1-alpha)*old + alpha*irls_update
    site_adaptive_damping: bool = False
    site_alpha_min: float = 0.05
    site_alpha_max: float = 1.0
    site_alpha_shrink: float = 0.5
    site_alpha_grow: float = 1.2
    site_acceptance_tol: float = 1e-6
    site_max_backtracks: int = 3
    # Dedicated proximal line-search state for nuclear loading regularization.
    # This is intentionally independent of optimizer parameter-group learning rates.
    prox_step_size: float = 1.0
    prox_backtracking_shrink: float = 0.5
    prox_min_step: float = 1e-8
    prox_max_step: float = 1e6
    prox_max_backtracks: int = 50
    # ILRS early stopping: stop when ELBO does not improve for this many iterations (None = disabled)
    ilrs_early_stopping_patience: Optional[int] = 20
    ilrs_early_stopping_min_delta: float = 1e-2  # Minimum ELBO increase to count as improvement
    ilrs_early_stopping_rel_delta: float = 1e-4  # Relative ELBO increase threshold

    def to_lr_dict(self) -> Dict[str, float]:
        """Convert learning rates to dictionary format.
        
        Returns:
            Dictionary mapping parameter names to learning rates.
        """
        return {
            'R': self.lr_R,
            'B': self.lr_B,
            'o': self.lr_o,
            'log_lamda_n': self.lr_log_lamda_n,
            'mu_n': self.lr_mu_n
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert entire config to dictionary for serialization.
        
        Returns:
            Dictionary representation of the config.
        """
        return {
            'lr_R': self.lr_R,
            'lr_B': self.lr_B,
            'lr_o': self.lr_o,
            'lr_log_lamda_n': self.lr_log_lamda_n,
            'lr_mu_n': self.lr_mu_n,
            'max_iter': self.max_iter,
            'optimize_variational_only': self.optimize_variational_only,
            'track_histories': self.track_histories,
            'num_checkpoints': self.num_checkpoints,
            'track_every': self.track_every,
            'run_prefit': self.run_prefit,
            'prefit_steps': self.prefit_steps,
            'prefit_max_genes_for_svd': self.prefit_max_genes_for_svd,
            'run_variational_warmup': self.run_variational_warmup,
            'variational_warmup_iterations': self.variational_warmup_iterations,
            'optimizer_type': self.optimizer_type,
            'optimizer_kwargs': self.optimizer_kwargs,
            'enable_realtime_plots': self.enable_realtime_plots,
            'plot_update_every': self.plot_update_every,
            'plot_update_every_seconds': self.plot_update_every_seconds,
            'use_scheduler': self.use_scheduler,
            'scheduler_type': self.scheduler_type,
            'scheduler_kwargs': self.scheduler_kwargs,
            'optimize_variational_sites': self.optimize_variational_sites,
            'site_update': self.site_update,
            'ilrs_inner_steps': self.ilrs_inner_steps,
            'ilrs_wmin': self.ilrs_wmin,
            'ilrs_wmax': self.ilrs_wmax,
            'ilrs_mu_min': self.ilrs_mu_min,
            'ilrs_mu_max': self.ilrs_mu_max,
            'ilrs_alpha': self.ilrs_alpha,
            'site_adaptive_damping': self.site_adaptive_damping,
            'site_alpha_min': self.site_alpha_min,
            'site_alpha_max': self.site_alpha_max,
            'site_alpha_shrink': self.site_alpha_shrink,
            'site_alpha_grow': self.site_alpha_grow,
            'site_acceptance_tol': self.site_acceptance_tol,
            'site_max_backtracks': self.site_max_backtracks,
            'prox_step_size': self.prox_step_size,
            'prox_backtracking_shrink': self.prox_backtracking_shrink,
            'prox_min_step': self.prox_min_step,
            'prox_max_step': self.prox_max_step,
            'prox_max_backtracks': self.prox_max_backtracks,
            'ilrs_early_stopping_patience': self.ilrs_early_stopping_patience,
            'ilrs_early_stopping_min_delta': self.ilrs_early_stopping_min_delta,
            'ilrs_early_stopping_rel_delta': self.ilrs_early_stopping_rel_delta,
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'TrainingConfig':
        """Create TrainingConfig from dictionary.

        Args:
            config_dict: Dictionary with config values.
                'elbo_method' is ignored if present (legacy).

        Returns:
            TrainingConfig instance.
        """
        config_dict = {k: v for k, v in config_dict.items() if k != 'elbo_method'}
        return cls(**config_dict)


@dataclass
class ModelConfig:
    """Configuration for GLMM model initialization.
    
    This config centralizes model-specific settings like device,
    data type, output directory, and run naming.
    """
    device: Optional[Union[torch.device, str]] = None
    dtype: torch.dtype = torch.float32
    output_dir: Optional[str] = None
    run_name: Optional[str] = None
    learn_offsets: bool = True
    center_offsets: bool = True
    
    def __post_init__(self):
        """Post-initialization to set default device if not provided."""
        if self.device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        elif isinstance(self.device, str):
            self.device = torch.device(self.device)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary for serialization.
        
        Returns:
            Dictionary representation of the config.
        """
        return {
            'device': str(self.device),
            'dtype': str(self.dtype),
            'output_dir': self.output_dir,
            'run_name': self.run_name,
            'learn_offsets': self.learn_offsets,
            'center_offsets': self.center_offsets
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ModelConfig':
        """Create ModelConfig from dictionary.
        
        Args:
            config_dict: Dictionary with config values.
            
        Returns:
            ModelConfig instance.
        """
        # Convert device string back to torch.device if needed
        if 'device' in config_dict and isinstance(config_dict['device'], str):
            config_dict['device'] = torch.device(config_dict['device'])
        # Convert dtype string back to torch.dtype if needed
        if 'dtype' in config_dict and isinstance(config_dict['dtype'], str):
            config_dict['dtype'] = getattr(torch, config_dict['dtype'])
        return cls(**config_dict)


def setup_output_dir(base_dir: str, run_name: Optional[str] = None) -> str:
    dir_path = Path(base_dir) / run_name if run_name else Path(base_dir)
    dir_path.mkdir(parents=True, exist_ok=True)
    return str(dir_path.resolve())


def get_logger(name: str = __name__, log_file: Optional[str] = None) -> logging.Logger:
    """Get or create a logger with optional file logging.
    
    Args:
        name: Logger name (typically __name__)
        log_file: Optional path to log file. If provided, adds a FileHandler
                 in addition to the StreamHandler.
    
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        # Add console handler
        console_handler = logging.StreamHandler()
        formatter = logging.Formatter('[%(levelname)s] %(message)s')
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        # Add file handler if log_file is provided
        if log_file is not None:
            file_handler = logging.FileHandler(log_file)
            file_formatter = logging.Formatter(
                '[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            file_handler.setFormatter(file_formatter)
            logger.addHandler(file_handler)
        
        logger.setLevel(logging.INFO)
    return logger


def set_seeds(seed: int = 0) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
