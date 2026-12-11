"""Trainer class for model training.

The Trainer owns all training machinery: optimizer, scheduler, checkpoint manager,
and metrics tracker. The model only holds parameters and compute_elbo().
Single entry point: model.train(config=...) or trainer = Trainer(model, config); trainer.train().
"""

import time
import logging
from datetime import datetime
from typing import Optional, Dict, Any, List

import numpy as np
import torch
from tqdm import tqdm

from glmm.utils.helpers import TrainingConfig, get_memory_stats_mb
import glmm.utils.io_utils as io_utils
from glmm.training.checkpoint_manager import CheckpointManager
from glmm.training.metrics_tracker import MetricsTracker
from glmm.training.training_logger import TrainingLogger
from glmm.utils.realtime_plotter import RealTimePlotter


logger = logging.getLogger(__name__)


def _create_optimizer(
    param_groups: List[Dict[str, Any]],
    optimizer_type: str = "Adam",
    optimizer_kwargs: Optional[Dict[str, Any]] = None
) -> torch.optim.Optimizer:
    """Create optimizer from param groups and config."""
    if optimizer_kwargs is None:
        optimizer_kwargs = {}
    optimizer_class = getattr(torch.optim, optimizer_type, None)
    if optimizer_class is None:
        raise ValueError(
            f"Unknown optimizer type: {optimizer_type}. "
            "Must be one of: Adam, SGD, RMSprop, etc."
        )
    return optimizer_class(param_groups, **optimizer_kwargs)


def _create_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str = "StepLR",
    scheduler_kwargs: Optional[Dict[str, Any]] = None,
    max_iter: Optional[int] = None
) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
    """Create learning rate scheduler from config."""
    if scheduler_type is None or scheduler_type == "":
        return None
    if scheduler_kwargs is None:
        scheduler_kwargs = {}
    if scheduler_type == "CosineAnnealingLR" and max_iter is not None:
        scheduler_kwargs.setdefault("T_max", max_iter)
    scheduler_class = getattr(torch.optim.lr_scheduler, scheduler_type, None)
    if scheduler_class is None:
        raise ValueError(
            f"Unknown scheduler type: {scheduler_type}. "
            "Must be one of: StepLR, ExponentialLR, CosineAnnealingLR, "
            "ReduceLROnPlateau, MultiStepLR, etc."
        )
    return scheduler_class(optimizer, **scheduler_kwargs)


def _build_param_groups(model: Any, config: TrainingConfig) -> List[Dict[str, Any]]:
    """Build optimizer parameter groups from model and config.
    When optimize_variational_sites is False (IRLS), only (B, R, o) are optimized;
    site params (mu_n, log_lamda_n) are updated analytically in train_step_ilrs.
    """
    lr_dict = config.to_lr_dict()
    param_groups: List[Dict[str, Any]] = []

    if not config.optimize_variational_only:
        proximal = getattr(
            getattr(model, "loading_regularization", None), "kind", "none"
        ) in {"nuclear", "l1", "group_lasso"}
        if not proximal:
            param_groups.append({"params": [model.R], "lr": lr_dict["R"]})
        param_groups.append({"params": [model.B], "lr": lr_dict["B"]})
        covariance_params = []
        if hasattr(model, "log_D_diag"):
            covariance_params.append(model.log_D_diag)
        if hasattr(model, "mu"):
            covariance_params.append(model.mu)
        if covariance_params:
            param_groups.append({"params": covariance_params, "lr": lr_dict["R"]})
        if getattr(model.o, "requires_grad", False):
            param_groups.append({"params": [model.o], "lr": lr_dict["o"]})

    if getattr(config, "optimize_variational_sites", True):
        param_groups.extend([
            {"params": [model.log_lamda_n], "lr": lr_dict["log_lamda_n"]},
            {"params": [model.mu_n], "lr": lr_dict["mu_n"]},
        ])
    return param_groups


class Trainer:
    """Owns training loop, optimizer, scheduler, checkpoints, and metrics.

    Construct with model and TrainingConfig; call train() to run. The model
    only provides parameters and compute_elbo().
    """

    def __init__(
        self,
        model: Any,
        config: TrainingConfig,
        resume_from_checkpoint: Optional[str] = None,
        metrics_tracker: Optional[MetricsTracker] = None,
    ) -> None:
        """Build optimizer, scheduler, checkpoint manager, and metrics tracker from config.

        Args:
            model: Model with parameters and compute_elbo() (e.g. GLMM subclass).
            config: Training configuration (LRs, max_iter, checkpointing, etc.).
            resume_from_checkpoint: Optional path to .pt checkpoint to resume from.
            metrics_tracker: Optional existing tracker to reuse (e.g. from variational warmup).
        """
        self.model = model
        self.config = config
        run_dir = model.run_dir
        timestamp = model.timestamp

        # Parameter groups and optimizer
        param_groups = _build_param_groups(model, config)
        self.optimizer = _create_optimizer(
            param_groups,
            optimizer_type=config.optimizer_type,
            optimizer_kwargs=config.optimizer_kwargs,
        )

        # Scheduler
        self.scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None
        if config.use_scheduler:
            self.scheduler = _create_scheduler(
                optimizer=self.optimizer,
                scheduler_type=config.scheduler_type,
                scheduler_kwargs=config.scheduler_kwargs,
                max_iter=config.max_iter,
            )
            logger.info("Learning rate scheduler enabled: %s", config.scheduler_type)
            if config.scheduler_kwargs:
                logger.info("Scheduler kwargs: %s", config.scheduler_kwargs)

        # Metrics and checkpoints (reuse tracker if provided, e.g. after variational warmup)
        if metrics_tracker is not None:
            self.metrics_tracker = metrics_tracker
        else:
            self.metrics_tracker = MetricsTracker(track_every=config.track_every)
        model.metrics_tracker = self.metrics_tracker

        self.checkpoint_manager = CheckpointManager(
            run_dir=run_dir,
            timestamp=timestamp,
            num_checkpoints=config.num_checkpoints,
        )
        checkpoint_iterations = self.checkpoint_manager.calculate_checkpoint_intervals(
            config.max_iter
        )

        # Resume if requested
        self._start_iter = 0
        if resume_from_checkpoint is not None:
            checkpoint = io_utils.load_checkpoint_to_model(
                resume_from_checkpoint,
                model=model,
                optimizer=self.optimizer,
            )
            self._start_iter = checkpoint["iteration"] - 1
            logger.info("Resuming training from iteration %s", checkpoint["iteration"])

        # Log config
        TrainingLogger.log_training_config(
            model=model,
            max_iter=config.max_iter,
            optimize_variational_only=config.optimize_variational_only,
            track_histories=config.track_histories,
            track_every=config.track_every,
            num_checkpoints=config.num_checkpoints,
            lr_dict=config.to_lr_dict(),
            checkpoint_iterations=checkpoint_iterations,
        )

        self.compute_elbo = model.compute_elbo
        self.prox_backtracking_shrink = float(config.prox_backtracking_shrink)
        self.prox_min_step = float(config.prox_min_step)
        self.prox_max_step = float(config.prox_max_step)
        self.prox_step_size = float(
            getattr(model, "prox_step_size", config.prox_step_size)
        )
        self.prox_previous_accepted_step = getattr(
            model, "prox_previous_accepted_step", None
        )
        if not 0.0 < self.prox_backtracking_shrink < 1.0:
            raise ValueError("prox_backtracking_shrink must be in (0, 1)")
        if not 0.0 < self.prox_min_step <= self.prox_max_step:
            raise ValueError("proximal step bounds must satisfy 0 < min <= max")
        self.prox_step_size = min(
            max(self.prox_step_size, self.prox_min_step), self.prox_max_step
        )

    def _prepare_loading_step(self) -> None:
        if hasattr(self.model, "R"):
            self.model.R.grad = None

    def _proximal_loading_backtracking(self) -> Dict[str, float]:
        """Take an accepted nuclear proximal step while holding q fixed."""
        if self.model.R.grad is None:
            raise RuntimeError("R gradient is required for proximal backtracking")
        if not hasattr(self.model, "fixed_q_smooth_loss"):
            raise RuntimeError("model does not implement frozen-q smooth loss evaluation")

        with torch.no_grad():
            base = self.model.R.detach().clone()
            gradient = self.model.R.grad.detach().clone()
            self.model.R.copy_(base)
            f_base = self.model.fixed_q_smooth_loss().detach()

            if self.prox_previous_accepted_step is None:
                step = self.prox_step_size
            else:
                step = min(
                    self.prox_step_size / self.prox_backtracking_shrink,
                    self.prox_max_step,
                )
            step = min(max(step, self.prox_min_step), self.prox_max_step)
            max_backtracks = int(self.config.prox_max_backtracks)

            accepted = False
            f_trial = torch.full_like(f_base, float("inf"))
            majorizer = torch.full_like(f_base, float("inf"))
            backtracks = 0
            for backtracks in range(max_backtracks + 1):
                self.model.R.copy_(base)
                candidate = self.model.loading_prox_candidate(step, gradient)
                if torch.isfinite(candidate).all():
                    delta = candidate - base
                    self.model.R.copy_(candidate)
                    f_trial = self.model.fixed_q_smooth_loss().detach()
                    majorizer = (
                        f_base
                        + torch.sum(gradient * delta)
                        + torch.sum(delta.square()) / (2.0 * step)
                    )
                    tolerance = 1e-7 * max(
                        1.0, abs(float(f_base.item())), abs(float(majorizer.item()))
                    )
                    accepted = bool(
                        torch.isfinite(f_trial)
                        and float(f_trial.item()) <= float(majorizer.item()) + tolerance
                    )
                if accepted:
                    break
                self.model.R.copy_(base)
                next_step = step * self.prox_backtracking_shrink
                if next_step < self.prox_min_step:
                    break
                step = next_step

            if not accepted:
                self.model.R.copy_(base)
                raise RuntimeError(
                    "nuclear proximal backtracking failed to satisfy the "
                    "fixed-q majorization condition"
                )

            self.prox_previous_accepted_step = step
            self.prox_step_size = step
            self.model.prox_previous_accepted_step = step
            self.model.prox_step_size = step
            self.model.prox_backtracking_shrink = self.prox_backtracking_shrink
            self.model.prox_min_step = self.prox_min_step
            self.model.prox_max_step = self.prox_max_step
            self.model.prox_backtracking_count = backtracks
            self.model.prox_majorization_lhs = f_trial
            self.model.prox_majorization_rhs = majorizer

        return {
            "prox_step_size": step,
            "prox_backtracks": float(backtracks),
            "prox_majorization_lhs": float(f_trial.item()),
            "prox_majorization_rhs": float(majorizer.item()),
        }

    def _finish_loading_step(self) -> Dict[str, float]:
        regularizer = getattr(self.model, "loading_regularization", None)
        kind = getattr(regularizer, "kind", "none")
        diagnostics: Dict[str, float] = {}
        if kind == "nuclear":
            diagnostics = self._proximal_loading_backtracking()
        elif kind in {"l1", "group_lasso"}:
            self.model.apply_loading_prox(self.config.lr_R)
        elif kind == "ard":
            self.model.update_ard()
        if hasattr(self.model, "_apply_loading_anchors"):
            self.model._apply_loading_anchors()
        return diagnostics

    def _is_nuclear_loading_step(self) -> bool:
        regularizer = getattr(self.model, "loading_regularization", None)
        return getattr(regularizer, "kind", "none") == "nuclear"

    def _refresh_fixed_q_objective(self) -> None:
        if hasattr(self.model, "evaluate_elbo_fixed_q"):
            with torch.no_grad():
                self.model.evaluate_elbo_fixed_q()

    def train_step(self, iteration: int, track_histories: bool = True) -> Dict[str, float]:
        """Perform a single training step."""
        self.optimizer.zero_grad()
        self._prepare_loading_step()
        elbo = self.compute_elbo()

        objective_elbo = getattr(self.model, "optimization_elbo", elbo)
        loss = -objective_elbo
        loss.backward()
        if self._is_nuclear_loading_step():
            prox_diagnostics = self._finish_loading_step()
            self.optimizer.step()
            self._refresh_fixed_q_objective()
            elbo = self.model.elbo
        else:
            prox_diagnostics = {}
            self.optimizer.step()
            self._finish_loading_step()

        self.metrics_tracker.track_elbo_components(
            elbo.item(),
            self.model.entropy.item(),
            self.model.cross_entropy.item(),
            self.model.rho.item(),
        )
        if hasattr(self.model, "penalized_objective"):
            self.metrics_tracker.track_scalar(
                "loading_penalty", float(self.model.loading_penalty().detach().item())
            )
            self.metrics_tracker.track_scalar(
                "penalized_objective",
                float(self.model.penalized_objective.detach().item()),
            )
        for name, value in prox_diagnostics.items():
            self.metrics_tracker.track_scalar(name, value)
        self.metrics_tracker.track_tensors(iteration, self.model, track_histories)

        if self.scheduler is not None:
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler_objective = (
                    self.model.penalized_objective
                    if self._is_nuclear_loading_step()
                    else elbo
                )
                self.scheduler.step(float(scheduler_objective.detach().item()))
            else:
                self.scheduler.step()

        memory_stats = get_memory_stats_mb(self.model.device)
        self.metrics_tracker.track_memory(memory_stats)

        out = {
            "elbo": elbo.item(),
            "entropy": self.model.entropy.item(),
            "cross_entropy": self.model.cross_entropy.item(),
            "rho": self.model.rho.item(),
        }
        out.update(prox_diagnostics)
        out.update(memory_stats)
        return out

    def _site_elbo_value(self) -> float:
        with torch.no_grad():
            return float(self.compute_elbo().detach().item())

    def _restore_sites(self, mu_n: torch.Tensor, log_lamda_n: torch.Tensor) -> None:
        with torch.no_grad():
            self.model.mu_n.copy_(mu_n)
            self.model.log_lamda_n.copy_(log_lamda_n)

    def _run_site_update(
        self,
        update_method: Any,
        *,
        wmin: float,
        wmax: float,
        mu_min: float,
        mu_max: float,
        alpha: float,
        XB: Optional[torch.Tensor],
    ) -> None:
        update_method(
            wmin=wmin,
            wmax=wmax,
            mu_min=mu_min,
            mu_max=mu_max,
            alpha=alpha,
            XB=XB,
        )

    def _adaptive_site_update(
        self,
        update_method: Any,
        *,
        wmin: float,
        wmax: float,
        mu_min: float,
        mu_max: float,
        alpha: float,
        XB: Optional[torch.Tensor],
    ) -> tuple[float, bool]:
        config = self.config
        alpha_min = float(getattr(config, "site_alpha_min", 0.05))
        alpha_max = float(getattr(config, "site_alpha_max", 1.0))
        shrink = float(getattr(config, "site_alpha_shrink", 0.5))
        grow = float(getattr(config, "site_alpha_grow", 1.2))
        tol = float(getattr(config, "site_acceptance_tol", 1e-6))
        max_backtracks = int(getattr(config, "site_max_backtracks", 3))

        base_mu = self.model.mu_n.detach().clone()
        base_log_lamda = self.model.log_lamda_n.detach().clone()
        base_elbo = self._site_elbo_value()
        trial_alpha = min(max(alpha, alpha_min), alpha_max)

        for _ in range(max_backtracks + 1):
            self._run_site_update(
                update_method,
                wmin=wmin,
                wmax=wmax,
                mu_min=mu_min,
                mu_max=mu_max,
                alpha=trial_alpha,
                XB=XB,
            )
            trial_elbo = self._site_elbo_value()
            if np.isfinite(trial_elbo) and trial_elbo >= base_elbo - tol:
                if trial_elbo > base_elbo + tol:
                    return min(alpha_max, trial_alpha * grow), True
                return trial_alpha, True
            self._restore_sites(base_mu, base_log_lamda)
            trial_alpha *= shrink
            if trial_alpha < alpha_min:
                break

        self._restore_sites(base_mu, base_log_lamda)
        return alpha_min, False

    def train_step_ilrs(self, iteration: int, track_histories: bool = True) -> Dict[str, float]:
        """Analytic-site step: update sites by IRLS or EP, then backprop only model params."""
        # Ensure site params do NOT require grad during analytic-site training.
        self.model.mu_n.requires_grad_(False)
        self.model.log_lamda_n.requires_grad_(False)

        config = self.config
        site_update = getattr(config, "site_update", "irls").lower()
        if site_update not in {"irls", "ep", "natural_grad"}:
            raise ValueError("site_update must be 'irls', 'ep', or 'natural_grad'")
        inner_steps = getattr(config, "ilrs_inner_steps", 5)
        wmin = getattr(config, "ilrs_wmin", 1e-4)
        wmax = getattr(config, "ilrs_wmax", 1e4)
        mu_min = getattr(config, "ilrs_mu_min", -20.0)
        mu_max = getattr(config, "ilrs_mu_max", 20.0)
        alpha = getattr(config, "ilrs_alpha", 0.5)
        adaptive_damping = bool(getattr(config, "site_adaptive_damping", False))

        # Inner loop: analytic site updates (no autograd). XB = X @ B.T once per outer step.
        update_method_name = {
            "irls": "update_sites_irls",
            "ep": "update_sites_ep",
            "natural_grad": "update_sites_natural_grad",
        }[site_update]
        if hasattr(self.model, update_method_name):
            update_method = getattr(self.model, update_method_name)
            XB = None
            for _ in range(inner_steps):
                if adaptive_damping:
                    alpha, _ = self._adaptive_site_update(
                        update_method,
                        wmin=wmin,
                        wmax=wmax,
                        mu_min=mu_min,
                        mu_max=mu_max,
                        alpha=alpha,
                        XB=XB,
                    )
                else:
                    self._run_site_update(
                        update_method,
                        wmin=wmin,
                        wmax=wmax,
                        mu_min=mu_min,
                        mu_max=mu_max,
                        alpha=alpha,
                        XB=XB,
                    )
            if adaptive_damping:
                config.ilrs_alpha = alpha

        # Outer step: ELBO and backprop only through (B, R, o); optimizer has no site params.
        # FactorGLMM provides a fixed-q path that detaches posterior moments and
        # backprops feature chunks incrementally to avoid retaining a full graph.
        self.optimizer.zero_grad()
        self._prepare_loading_step()
        if hasattr(self.model, "backward_fixed_q_elbo"):
            elbo = self.model.backward_fixed_q_elbo()
        else:
            elbo = self.compute_elbo()
            objective_elbo = getattr(self.model, "optimization_elbo", elbo)
            loss = -objective_elbo
            loss.backward()

        if self._is_nuclear_loading_step():
            prox_diagnostics = self._finish_loading_step()
            self.optimizer.step()
            self._refresh_fixed_q_objective()
            elbo = self.model.elbo
        else:
            prox_diagnostics = {}
            self.optimizer.step()
            self._finish_loading_step()

        self.metrics_tracker.track_elbo_components(
            elbo.item(),
            self.model.entropy.item(),
            self.model.cross_entropy.item(),
            self.model.rho.item(),
        )
        if hasattr(self.model, "penalized_objective"):
            self.metrics_tracker.track_scalar(
                "loading_penalty", float(self.model.loading_penalty().detach().item())
            )
            self.metrics_tracker.track_scalar(
                "penalized_objective",
                float(self.model.penalized_objective.detach().item()),
            )
        for name, value in prox_diagnostics.items():
            self.metrics_tracker.track_scalar(name, value)
        self.metrics_tracker.track_tensors(iteration, self.model, track_histories)

        if self.scheduler is not None:
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler_objective = (
                    self.model.penalized_objective
                    if self._is_nuclear_loading_step()
                    else elbo
                )
                self.scheduler.step(float(scheduler_objective.detach().item()))
            else:
                self.scheduler.step()

        memory_stats = get_memory_stats_mb(self.model.device)
        self.metrics_tracker.track_memory(memory_stats)

        out = {
            "elbo": elbo.item(),
            "entropy": self.model.entropy.item(),
            "cross_entropy": self.model.cross_entropy.item(),
            "rho": self.model.rho.item(),
        }
        out.update(prox_diagnostics)
        out.update(memory_stats)
        return out

    def train_ilrs(self) -> Dict[str, Any]:
        """Run the ILRS training loop. Same infrastructure as train(): ELBO tracking,
        plotting, checkpoints, logging, summary. Uses train_step_ilrs() for each step.
        """
        config = self.config
        max_iter = config.max_iter
        start_iter = self._start_iter

        start_time = time.time()
        start_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if start_iter > 0:
            TrainingLogger.log_training_start(
                start_timestamp, resumed=True, start_iter=start_iter
            )
        else:
            TrainingLogger.log_training_start(start_timestamp)
        logger.info("Training mode: ILRS")

        realtime_plotter = None
        if config.enable_realtime_plots:
            realtime_plotter = RealTimePlotter(
                update_every=config.plot_update_every,
                plot_every_n_seconds=config.plot_update_every_seconds,
                show_plots=True,
            )
            logger.info("Real-time plotting enabled")

        patience = getattr(config, "ilrs_early_stopping_patience", None)
        min_delta = getattr(config, "ilrs_early_stopping_min_delta", 0.0)
        rel_delta = getattr(config, "ilrs_early_stopping_rel_delta", 0.0)
        best_elbo = -float("inf")
        iterations_without_improvement = 0
        stopped_early = False

        pbar = tqdm(
            range(start_iter, max_iter),
            desc="Training (ILRS)",
            initial=start_iter,
            total=max_iter,
        )
        log_every = max(1, max_iter // 20)

        for iteration in pbar:
            metrics = self.train_step_ilrs(iteration, config.track_histories)
            objective = getattr(self.model, "penalized_objective", metrics["elbo"])
            current_elbo = (
                float(objective.detach().item())
                if isinstance(objective, torch.Tensor)
                else float(objective)
            )

            if patience is not None:
                effective_min_delta = min_delta
                if rel_delta and best_elbo != -float("inf"):
                    effective_min_delta = max(
                        effective_min_delta,
                        rel_delta * max(1.0, abs(best_elbo)),
                    )
                if current_elbo > best_elbo + effective_min_delta:
                    best_elbo = current_elbo
                    iterations_without_improvement = 0
                else:
                    iterations_without_improvement += 1
                    if iterations_without_improvement >= patience:
                        stopped_early = True
                        logger.info(
                            "Early stopping at iteration %s: ELBO did not improve for %s iterations (best=%.6f).",
                            iteration + 1, patience, best_elbo,
                        )
                        break

            if realtime_plotter is not None and realtime_plotter.should_update(iteration):
                realtime_plotter.update_plots(
                    self.metrics_tracker.tracked_quantities, iteration
                )

            should_log = (iteration % log_every == 0) or (iteration == max_iter - 1)
            if should_log or self.checkpoint_manager.should_save_checkpoint(iteration):
                fmt = "ILRS Iteration %s/%s: ELBO=%.6f, Entropy=%.6f, CrossEntropy=%.6f, Rho=%.6f"
                args = [
                    iteration + 1, max_iter,
                    metrics["elbo"], metrics["entropy"], metrics["cross_entropy"], metrics["rho"],
                ]
                if "gpu_allocated_mb" in metrics:
                    fmt += " GPU=%.1f MB (max=%.1f MB)"
                    args.extend([metrics["gpu_allocated_mb"], metrics.get("gpu_max_allocated_mb", 0)])
                if "process_rss_mb" in metrics:
                    fmt += " RSS=%.1f MB"
                    args.append(metrics["process_rss_mb"])
                logger.info(fmt, *args)

            if self.checkpoint_manager.should_save_checkpoint(iteration):
                checkpoint_state = self.checkpoint_manager.build_checkpoint_state(
                    model=self.model,
                    iteration=iteration,
                    elbo=self.model.elbo,
                    entropy=self.model.entropy,
                    cross_entropy=self.model.cross_entropy,
                    rho=self.model.rho,
                    optimizer=self.optimizer,
                )
                checkpoint_path = self.checkpoint_manager.save_checkpoint(
                    checkpoint_state, iteration
                )
                logger.info(
                    "Checkpoint %s saved: %s",
                    self.checkpoint_manager.checkpoint_counter,
                    checkpoint_path,
                )
                pbar.set_postfix(
                    {
                        "ELBO": f"{metrics['elbo']:.2f}",
                        "Checkpoint": self.checkpoint_manager.checkpoint_counter,
                    }
                )
            else:
                pbar.set_postfix({"ELBO": f"{metrics['elbo']:.2f}"})

        last_iteration = iteration
        end_time = time.time()
        end_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        total_duration = end_time - start_time

        if realtime_plotter is not None:
            realtime_plotter.update_plots(
                self.metrics_tracker.tracked_quantities, last_iteration
            )
            logger.info(
                "Real-time plots updated. Close the plot window when done viewing."
            )

        final_metrics = self.metrics_tracker.get_final_metrics()
        elbo_improvement = self.metrics_tracker.get_elbo_improvement()
        TrainingLogger.log_training_summary(
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
            total_duration=total_duration,
            max_iter=max_iter,
            final_metrics=final_metrics,
            elbo_improvement=elbo_improvement,
            model=self.model,
        )

        return {
            "start_time": start_time,
            "end_time": end_time,
            "start_timestamp": start_timestamp,
            "end_timestamp": end_timestamp,
            "total_duration": total_duration,
            "max_iter": max_iter,
            "stopped_early": stopped_early,
            "iterations_run": last_iteration + 1,
        }

    def train(self) -> Dict[str, Any]:
        """Run the full training loop. Uses config from constructor."""
        config = self.config
        max_iter = config.max_iter
        start_iter = self._start_iter

        start_time = time.time()
        start_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if start_iter > 0:
            TrainingLogger.log_training_start(
                start_timestamp, resumed=True, start_iter=start_iter
            )
        else:
            TrainingLogger.log_training_start(start_timestamp)

        realtime_plotter = None
        if config.enable_realtime_plots:
            realtime_plotter = RealTimePlotter(
                update_every=config.plot_update_every,
                plot_every_n_seconds=config.plot_update_every_seconds,
                show_plots=True,
            )
            logger.info("Real-time plotting enabled")

        pbar = tqdm(
            range(start_iter, max_iter),
            desc="Training",
            initial=start_iter,
            total=max_iter,
        )
        log_every = max(1, max_iter // 20)

        for iteration in pbar:
            metrics = self.train_step(iteration, config.track_histories)

            if realtime_plotter is not None and realtime_plotter.should_update(iteration):
                realtime_plotter.update_plots(
                    self.metrics_tracker.tracked_quantities, iteration
                )

            should_log = (iteration % log_every == 0) or (iteration == max_iter - 1)
            if should_log or self.checkpoint_manager.should_save_checkpoint(iteration):
                fmt = "Iteration %s/%s: ELBO=%.6f, Entropy=%.6f, CrossEntropy=%.6f, Rho=%.6f"
                args = [
                    iteration + 1, max_iter,
                    metrics["elbo"], metrics["entropy"], metrics["cross_entropy"], metrics["rho"],
                ]
                if "gpu_allocated_mb" in metrics:
                    fmt += " GPU=%.1f MB (max=%.1f MB)"
                    args.extend([metrics["gpu_allocated_mb"], metrics.get("gpu_max_allocated_mb", 0)])
                if "process_rss_mb" in metrics:
                    fmt += " RSS=%.1f MB"
                    args.append(metrics["process_rss_mb"])
                logger.info(fmt, *args)

            if self.checkpoint_manager.should_save_checkpoint(iteration):
                checkpoint_state = self.checkpoint_manager.build_checkpoint_state(
                    model=self.model,
                    iteration=iteration,
                    elbo=self.model.elbo,
                    entropy=self.model.entropy,
                    cross_entropy=self.model.cross_entropy,
                    rho=self.model.rho,
                    optimizer=self.optimizer,
                )
                checkpoint_path = self.checkpoint_manager.save_checkpoint(
                    checkpoint_state, iteration
                )
                logger.info(
                    "Checkpoint %s saved: %s",
                    self.checkpoint_manager.checkpoint_counter,
                    checkpoint_path,
                )
                pbar.set_postfix(
                    {
                        "ELBO": f"{metrics['elbo']:.2f}",
                        "Checkpoint": self.checkpoint_manager.checkpoint_counter,
                    }
                )
            else:
                pbar.set_postfix({"ELBO": f"{metrics['elbo']:.2f}"})

        end_time = time.time()
        end_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        total_duration = end_time - start_time

        if realtime_plotter is not None:
            realtime_plotter.update_plots(
                self.metrics_tracker.tracked_quantities, max_iter - 1
            )
            logger.info(
                "Real-time plots updated. Close the plot window when done viewing."
            )

        final_metrics = self.metrics_tracker.get_final_metrics()
        elbo_improvement = self.metrics_tracker.get_elbo_improvement()
        TrainingLogger.log_training_summary(
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
            total_duration=total_duration,
            max_iter=max_iter,
            final_metrics=final_metrics,
            elbo_improvement=elbo_improvement,
            model=self.model,
        )

        return {
            "start_time": start_time,
            "end_time": end_time,
            "start_timestamp": start_timestamp,
            "end_timestamp": end_timestamp,
            "total_duration": total_duration,
            "max_iter": max_iter,
        }
