import pickle
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Optional, Dict, Any, Union, List, Mapping

import numpy as np
import pandas as pd
import torch


def tensor_to_numpy(arr: Any) -> np.ndarray:
    """Convert torch tensors (or array-like) to numpy arrays on CPU."""
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def _require_scanpy():
    try:
        import scanpy as sc
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "AnnData export/import requires optional single-cell dependencies. "
            "Install them with `pip install 'glmmodels[single-cell]'`."
        ) from exc
    return sc


def _tracked_quantities(model: Any) -> Dict[str, List[Any]]:
    tracked = getattr(model, "tracked_quantities", {})
    return tracked if isinstance(tracked, dict) else {}


def _final_metric(tracked_quantities: Dict[str, List[Any]], name: str) -> Any:
    values = tracked_quantities.get(name, [])
    return values[-1] if values else None


def save_params_to_directory(
    params_dir: Union[str, Path],
    params: Mapping[str, Any]
) -> None:
    """Save a mapping of name -> tensor/array to .npy files inside params_dir."""
    params_dir = Path(params_dir)
    params_dir.mkdir(parents=True, exist_ok=True)
    for name, value in params.items():
        if value is None:
            continue
        np.save(params_dir / f"{name}.npy", tensor_to_numpy(value))


def save_final_values(model: Any, filename: str = 'final_values.csv') -> str:
    """Save the final values of Y, X, mu_n, lambda_n, and offsets to CSV."""
    final_mu = model.mu_n.detach().cpu().numpy()
    final_lambda = torch.exp(model.log_lamda_n).detach().cpu().numpy()
    final_o = model.o.detach().cpu().numpy()

    data = []
    for n in range(model.N):
        row: Dict[str, Any] = {
            'sample_id': n,
            'offset_o': final_o[n],
        }
        for q in range(model.Q):
            row[f'X_{q}'] = model.X[n, q].item()
        for d in range(model.d):
            row[f'Y_{d}'] = model.Y[n, d].item()
        for d in range(model.d):
            row[f'mu_{d}'] = final_mu[n, d]
        for d in range(model.d):
            row[f'lambda_{d}'] = final_lambda[n, d]
        data.append(row)

    df = pd.DataFrame(data)
    csv_path = Path(model.run_dir) / filename
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return str(csv_path.resolve())


def save_model_parameters(model: Any, filename: str = 'model_parameters.pkl') -> str:
    """Serialize core model parameters and data into a pickle file."""
    tracked_quantities = _tracked_quantities(model)
    loading_config = getattr(model, 'loading_regularization', None)
    factor_student_config = getattr(model, 'student_t_config', None)
    residual_student_config = getattr(model, 'residual_student_t_config', None)
    parameters: Dict[str, Any] = {
        'timestamp': model.timestamp,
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
                asdict(loading_config) if is_dataclass(loading_config) else None
            ),
            'factor_student_t_config': (
                asdict(factor_student_config) if is_dataclass(factor_student_config) else None
            ),
            'residual_student_t_config': (
                asdict(residual_student_config) if is_dataclass(residual_student_config) else None
            ),
        },
        'fixed_effects': model.B.detach().cpu().numpy(),
        'random_effects': model.R.detach().cpu().numpy(),
        'offsets': model.o.detach().cpu().numpy(),
        'variational_means': model.mu_n.detach().cpu().numpy(),
        'variational_precisions': torch.exp(model.log_lamda_n).detach().cpu().numpy(),
        'latent_representations': getattr(model, 'm_n', torch.empty(model.N, model.r, device=model.device)).detach().cpu().numpy(),
        'data': {
            'Y': model.Y.detach().cpu().numpy(),
            'X': model.X.detach().cpu().numpy(),
            'observed_mask': getattr(
                model, 'observed_mask', torch.ones_like(model.Y, dtype=torch.bool)
            ).detach().cpu().numpy(),
        },
        'final_metrics': {
            'elbo': _final_metric(tracked_quantities, 'elbo'),
            'entropy': _final_metric(tracked_quantities, 'entropy'),
            'cross_entropy': _final_metric(tracked_quantities, 'cross_entropy'),
            'rho': _final_metric(tracked_quantities, 'rho'),
        },
    }

    if hasattr(model, 'S_n'):
        parameters['covariance_matrices'] = model.S_n.detach().cpu().numpy()
    if hasattr(model, 'log_D_diag'):
        parameters['diagonal_variance'] = torch.exp(model.log_D_diag).detach().cpu().numpy()
    if hasattr(model, 'mu'):
        parameters['prior_mean'] = model.mu.detach().cpu().numpy()
    if hasattr(model, 'S_n_diag'):
        parameters['posterior_marginal_variances'] = model.S_n_diag.detach().cpu().numpy()
    for name in (
        'factor_scale_shape', 'factor_scale_rate', 'residual_scale_shape',
        'residual_scale_rate', 'ard_shape_q', 'ard_rate_q',
    ):
        if hasattr(model, name):
            parameters[name] = getattr(model, name).detach().cpu().numpy()

    pkl_path = Path(model.run_dir) / filename
    pkl_path.parent.mkdir(parents=True, exist_ok=True)
    with open(pkl_path, 'wb') as f:
        pickle.dump(parameters, f)
    return str(pkl_path.resolve())


def save_compact_summary(model: Any, filename: str = "summary.json") -> str:
    """Save compact scalar metrics for large experiment runs.

    Unlike ``save_final_values``, this does not write dense per-observation
    site parameters and is suitable for paper-scale benchmarks.
    """
    if not hasattr(model, "elbo"):
        model.compute_elbo()
    observed_mask = getattr(model, "observed_mask", None)
    if observed_mask is None:
        observed_entries = int(getattr(model, "N") * getattr(model, "d"))
    else:
        observed_entries = float(tensor_to_numpy(observed_mask).sum())
    summary = {
        "model_class": model.__class__.__name__,
        "family": getattr(getattr(model, "family", None), "name", "unknown"),
        "N": int(getattr(model, "N")),
        "d": int(getattr(model, "d")),
        "Q": int(getattr(model, "Q")),
        "r": int(getattr(model, "r")),
        "observed_entries": observed_entries,
        "elbo": float(model.elbo.detach().cpu()),
        "entropy": float(model.entropy.detach().cpu()),
        "cross_entropy": float(model.cross_entropy.detach().cpu()),
        "rho": float(model.rho.detach().cpu()),
        "elbo_per_observed": float(model.elbo.detach().cpu()) / max(observed_entries, 1.0),
    }
    path = Path(model.run_dir) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return str(path.resolve())


def load_model_parameters(filepath: str) -> Dict[str, Any]:
    with open(filepath, 'rb') as f:
        parameters = pickle.load(f)
    return parameters


def load_checkpoint(
    filepath: str,
    device: Optional[Union[torch.device, str]] = None,
    map_location: Optional[Union[str, torch.device]] = None
) -> Dict[str, Any]:
    """Load a model checkpoint saved with torch.save.
    
    Args:
        filepath: Path to the checkpoint file (.pt)
        device: Target device to load tensors to. If None, tensors are loaded to their original device.
        map_location: Device mapping string (e.g., 'cpu', 'cuda:0'). 
                     If None and device is None, loads to original device.
                     This is useful for loading CUDA checkpoints on CPU.
    
    Returns:
        Dictionary containing the checkpoint state with keys:
        - 'iteration': Training iteration number
        - 'timestamp': Run timestamp
        - 'model_config': Model configuration dict
        - 'model_state': Dict of model parameters (B, R, o, mu_n, log_lamda_n)
        - 'training_metrics': Dict of training metrics at checkpoint
        - 'data': Dict containing Y and X data
    """
    if map_location is None and device is not None:
        # Convert torch.device to string format for map_location
        if isinstance(device, torch.device):
            map_location = str(device)
        else:
            map_location = device
    
    checkpoint = torch.load(filepath, map_location=map_location)
    return checkpoint


def load_checkpoint_to_model(
    filepath: str,
    model: Any,
    device: Optional[Union[torch.device, str]] = None,
    optimizer: Optional[torch.optim.Optimizer] = None
) -> Dict[str, Any]:
    """Load a checkpoint and restore model parameters and optionally optimizer state.
    
    Args:
        filepath: Path to the checkpoint file (.pt)
        model: Model instance to restore parameters to
        device: Target device to load tensors to. If None, uses model's device.
        optimizer: PyTorch optimizer to restore state to (optional)
    
    Returns:
        Dictionary containing the checkpoint state with keys:
        - 'iteration': Training iteration number (1-indexed)
        - 'optimizer_state': Optimizer state dict (if available and optimizer provided)
        - Other checkpoint fields
    """
    # Use model's device if device not specified
    target_device = device if device is not None else model.device
    
    checkpoint = load_checkpoint(filepath, device=target_device)
    
    # Restore model parameters
    model.B.data = checkpoint['model_state']['B'].to(model.device)
    model.R.data = checkpoint['model_state']['R'].to(model.device)
    model.o.data = checkpoint['model_state']['o'].to(model.device)
    model.mu_n.data = checkpoint['model_state']['mu_n'].to(model.device)
    model.log_lamda_n.data = checkpoint['model_state']['log_lamda_n'].to(model.device)
    for name in (
        "log_D_diag", "mu", "factor_scale_shape", "factor_scale_rate",
        "residual_scale_shape", "residual_scale_rate", "ard_shape_q", "ard_rate_q",
    ):
        if hasattr(model, name) and name in checkpoint['model_state']:
            getattr(model, name).data = checkpoint['model_state'][name].to(model.device)
    if 'observed_mask' in checkpoint.get('data', {}):
        model.observed_mask = checkpoint['data']['observed_mask'].to(model.device)
    
    # Restore optimizer state if provided
    if optimizer is not None and 'optimizer_state' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state'])
    
    return checkpoint


def save_as_h5ad(
    model: Any,
    filename: str = 'trained_model.h5ad',
    gene_names: Optional[List[str]] = None,
    cell_names: Optional[List[str]] = None
) -> str:
    """Save trained model outputs into an AnnData file."""
    sc = _require_scanpy()
    adata = sc.AnnData(
        X=model.Y.detach().cpu().numpy(),
        obs=pd.DataFrame(index=[f'cell_{i}' for i in range(model.N)]),
        var=pd.DataFrame(index=[f'gene_{i}' for i in range(model.d)]),
    )
    if cell_names is not None:
        adata.obs_names = cell_names
    if gene_names is not None:
        adata.var_names = gene_names

    if hasattr(model, 'm_n'):
        adata.obsm['X_latent'] = model.m_n.detach().cpu().numpy()
    adata.obsm['variational_means'] = model.mu_n.detach().cpu().numpy()
    adata.obsm['variational_precisions'] = torch.exp(model.log_lamda_n).detach().cpu().numpy()
    adata.obs['offsets'] = model.o.detach().cpu().numpy()

    adata.uns['model_parameters'] = {
        'fixed_effects': model.B.detach().cpu().numpy(),
        'random_effects': model.R.detach().cpu().numpy(),
        'model_config': {
            'N': model.N,
            'd': model.d,
            'Q': model.Q,
            'r': model.r,
            'learn_offsets': model.learn_offsets,
            'center_offsets': model.center_offsets,
        },
    }

    tracked_quantities = _tracked_quantities(model)
    if tracked_quantities.get('elbo'):
        adata.uns['training_metrics'] = {
            'final_elbo': tracked_quantities['elbo'][-1],
            'final_entropy': _final_metric(tracked_quantities, 'entropy'),
            'final_cross_entropy': _final_metric(tracked_quantities, 'cross_entropy'),
            'final_rho': _final_metric(tracked_quantities, 'rho'),
            'elbo_history': tracked_quantities.get('elbo', []),
            'entropy_history': tracked_quantities.get('entropy', []),
            'cross_entropy_history': tracked_quantities.get('cross_entropy', []),
            'rho_history': tracked_quantities.get('rho', []),
        }

    adata.uns['model_info'] = {
        'timestamp': model.timestamp,
        'model_type': 'Poisson',
        'description': 'Trained Poisson GLMM with random effects and offsets',
    }

    h5ad_path = Path(model.run_dir) / filename
    h5ad_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write(str(h5ad_path))
    return str(h5ad_path.resolve())


def load_from_h5ad(filepath: str) -> Any:
    """Load an AnnData object from an H5AD file.
    
    Args:
        filepath: Path to the H5AD file
        
    Returns:
        AnnData object loaded from the file
    """
    sc = _require_scanpy()
    return sc.read_h5ad(filepath)
