# -*- coding: utf-8 -*-
"""RTKOH discrepancy model.

RTKOH enforces identifiability with respect to a random tangent-space law.
For each sampled tangent realization the discrepancy prior is a hard
orthogonal GP.  The likelihood marginalizes these hard-OGP components instead
of conditioning on a path index.
"""
from __future__ import annotations

import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch

from .gp_kernel import (
    KernelConfig,
    as_2d_points,
    as_column,
    covariance_kernel,
    stable_cholesky,
    symmetrize,
)
from .koh_discrepancy import ConditionalGaussian

Tensor = torch.Tensor


@dataclass
class RTKOHState:
    """Diagnostics for one theta under stochastic tangent-space marginalization."""

    theta: Tensor
    log_likelihood: float
    tangent_rank_mean: float
    tangent_rank_min: float
    geometry_condition_number_mean: float
    sigma2_posterior_mean: float
    sigma2_posterior_std: float
    tangent_projection_mc_error: float
    tangent_qmc_rank: float
    tangent_qmc_tail_fraction: float
    log_likelihood_s_prefix_delta: float
    adaptive_loglik_delta: float
    adaptive_tangent_samples: float
    adaptive_sigma2_points: float


@dataclass
class _ThetaEval:
    theta: Tensor
    eta_mean: Tensor
    eta_covariance: Tensor
    residual: Tensor
    jacobian_samples: Tensor
    k_perps: Tensor
    cholesky: Tensor
    component_log_likelihoods: Tensor
    component_weights: Tensor
    component_sigma2: Tensor
    log_likelihood: Tensor
    tangent_ranks: Tensor
    condition_numbers: Tensor
    rank_deficient: Tensor
    delta_mean: Tensor
    delta_covariance_moment: Tensor
    sigma2_posterior_mean: Tensor
    sigma2_posterior_std: Tensor
    tangent_projection_mc_error: Tensor
    tangent_qmc_rank: Tensor
    tangent_qmc_tail_fraction: Tensor
    log_likelihood_s_prefix_delta: Tensor
    adaptive_loglik_delta: Tensor
    adaptive_tangent_samples: Tensor
    adaptive_sigma2_points: Tensor
    downdate_used: Tensor


class RTKOHDiscrepancy:
    """Dense stochastic orthogonal GP discrepancy.

    The orthogonality inner product is defined on a fixed empirical reference
    measure supported by ``projection_points``:

        <f, g>_Z = f(Z)^T W_Z g(Z).

    For every Jacobian draw ``J_s(Z)`` from the emulator posterior, the
    conditional discrepancy covariance is the projected kernel

        K_perp_s = K - h_s H_s^+ h_s^T,

    where ``h_s = K(X, Z) W_Z J_s`` and
    ``H_s = J_s^T W_Z K(Z, Z) W_Z J_s``.  The marginal likelihood is the finite
    mixture over these conditional hard-OGP components.
    """

    GEOMETRY_MODE = "stochastic_identifiability_dense_projected_kernel"

    def __init__(
        self,
        *,
        observation_adapter: Any,
        y_field: Tensor,
        theta_prior: Any,
        projection_points: Optional[Tensor] = None,
        projection_weights: Optional[Tensor] = None,
        kernel: str = "rbf",
        matern_nu: float = 2.5,
        ard: bool = True,
        standardize_discrepancy_inputs: bool = True,
        default_discrepancy_lengthscale: float = 0.5,
        standardize_theta_geometry: bool = True,
        tangent_integration_rule: str = "paired_cubature",
        tangent_projection_max_samples: Optional[int] = None,
        rank_relative_tol: float = 1e-9,
        adaptive_mixture: bool = False,
        adaptive_loglik_tol: float = 0.1,
        theta_eval_workers: int | str | None = "auto",
        theta_eval_min_batch: int = 4,
        discrepancy_anchor_points: Optional[Tensor] = None,
        discrepancy_anchor_nugget: float = 1e-6,
    ) -> None:
        self.adapter = observation_adapter
        self.device = observation_adapter.device
        self.dtype = observation_adapter.dtype
        self.theta_prior = theta_prior
        self.dim_theta = int(theta_prior.dim_theta)
        self.X_field = as_2d_points(observation_adapter.X_obs, dtype=self.dtype, device=self.device)
        self.X_obs = self.X_field
        self.y_field = as_column(y_field, dtype=self.dtype, device=self.device)
        self.n_field = int(self.y_field.shape[0])
        self.n_obs = self.n_field
        if self.n_field != int(observation_adapter.n_obs):
            raise ValueError("y_field length does not match observation adapter")

        self.dim_x = int(self.X_field.shape[1])
        self.kernel_config = KernelConfig(
            kernel=kernel,  # type: ignore[arg-type]
            matern_nu=float(matern_nu),
            ard=bool(ard),
            jitter=1e-8,
        )
        self.ard = bool(ard)
        self.standardize_discrepancy_inputs = bool(standardize_discrepancy_inputs)
        self.default_discrepancy_lengthscale = float(default_discrepancy_lengthscale)
        self.standardize_theta_geometry = bool(standardize_theta_geometry)
        self.theta_scale = theta_prior.characteristic_scales(dtype=self.dtype, device=self.device)
        self.tangent_integration_rule = str(tangent_integration_rule).lower()
        if self.tangent_integration_rule not in {"sobol", "moment_sobol", "paired_cubature"}:
            raise ValueError("tangent_integration_rule must be 'sobol', 'moment_sobol', or 'paired_cubature'")
        self.rank_relative_tol = float(rank_relative_tol)
        self.adaptive_mixture = bool(adaptive_mixture)
        self.adaptive_loglik_tol = float(adaptive_loglik_tol)
        self.tangent_projection_samples: int = 16
        self.tangent_projection_min_samples: int = 8
        self.tangent_projection_max_samples = (
            None if tangent_projection_max_samples is None else max(1, int(tangent_projection_max_samples))
        )
        self.tangent_pilot_samples: int = 20
        self.tangent_pilot_max_doublings: int = 3
        self.tangent_projection_pilot: dict[str, object] = {}
        self.theta_eval_worker_setting = theta_eval_workers
        self.theta_eval_min_batch = max(2, int(theta_eval_min_batch))
        self.theta_eval_workers = self._resolve_theta_eval_workers(theta_eval_workers)
        self._theta_parallel_disabled = False
        self._theta_parallel_failed_reason: Optional[str] = None
        self._cache_lock = threading.RLock()

        self.projection_points: Optional[Tensor] = None
        self.projection_weights: Optional[Tensor] = None
        self.discrepancy_anchor_points: Optional[Tensor] = None
        if discrepancy_anchor_points is not None:
            anchors = as_2d_points(discrepancy_anchor_points, dtype=self.dtype, device=self.device)
            if anchors.shape[1] != self.dim_x:
                raise ValueError("discrepancy_anchor_points dimension must match X_obs")
            self.discrepancy_anchor_points = anchors
        self.discrepancy_anchor_nugget = max(float(discrepancy_anchor_nugget), 0.0)
        self.input_offset: Optional[Tensor] = None
        self.input_scale: Optional[Tensor] = None
        if projection_points is not None:
            self.projection_points = as_2d_points(projection_points, dtype=self.dtype, device=self.device)
            if projection_weights is None:
                self.projection_weights = torch.full(
                    (self.projection_points.shape[0],),
                    1.0 / float(self.projection_points.shape[0]),
                    dtype=self.dtype,
                    device=self.device,
                )
            else:
                weights = torch.as_tensor(projection_weights, dtype=self.dtype, device=self.device).reshape(-1)
                if weights.numel() != int(self.projection_points.shape[0]):
                    raise ValueError("projection_weights length must match projection_points")
                self.projection_weights = weights

        self.obs_noise_var: float = 1e-4
        self.lengthscale: Optional[Tensor] = None
        self.outputscale: Optional[Tensor] = None
        self.sigma2_prior_alpha: float = 3.0
        self.sigma2_prior_beta: Optional[Tensor] = None
        self.sigma2_quadrature_points: int = 9
        self._sigma2_nodes: Optional[Tensor] = None
        self._sigma2_log_weights: Optional[Tensor] = None
        self._sigma2_rule_cache: dict[int, tuple[Tensor, Tensor]] = {}
        self.outputscale_estimated: bool = False
        self.include_emulator_value_uncertainty: bool = True
        self.include_emulator_gradient_uncertainty: bool = True
        self._tangent_draw_seed: Optional[int] = None
        self._tangent_draw_cache: dict[tuple[int, int], Tensor] = {}
        self.jitter: float = 1e-8
        self.is_fitted = False

        self._kernel_blocks: Optional[tuple[Tensor, Tensor, Tensor]] = None
        self._anchor_conditioner: Optional[tuple[Tensor, Tensor]] = None
        self._obs_noise_matrix: Optional[Tensor] = None
        self._eye_cache: dict[int, Tensor] = {}

    def _resolve_theta_eval_workers(self, setting: int | str | None) -> int:
        if torch.device(self.device).type != "cpu":
            return 1
        if setting is None:
            mode = "auto"
        elif isinstance(setting, str):
            mode = setting.strip().lower()
        else:
            workers = int(setting)
            if workers < 1:
                raise ValueError("theta_eval_workers must be positive, 'auto', or None")
            return workers
        if mode in {"serial", "none", "off", "false"}:
            return 1
        if mode != "auto":
            raise ValueError("theta_eval_workers must be positive, 'auto', or 'serial'")
        cpu_count = os.cpu_count() or 1
        if cpu_count <= 2:
            return 1
        return max(1, min(16, cpu_count // 4))

    @property
    def geometry_mode_label(self) -> str:
        return self.GEOMETRY_MODE

    @property
    def geometry_theory_label(self) -> str:
        return "conditional_hard_orthogonality_under_random_tangent_space_law"

    @property
    def weight_dim(self) -> int:
        return int(self.projection_points.shape[0]) if self.projection_points is not None else 0

    def _require_fit(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("RTKOHDiscrepancy.fit() must be called first")

    def _as_theta_batch(self, value: Tensor) -> Tensor:
        theta = torch.as_tensor(value, dtype=self.dtype, device=self.device)
        if theta.ndim == 1:
            theta = theta.reshape(1, -1)
        if theta.ndim != 2 or theta.shape[1] != self.dim_theta:
            raise ValueError(f"theta must have shape [n, {self.dim_theta}]")
        return theta

    def _default_projection_points(self, n_points: int, seed: Optional[int]) -> Tensor:
        n_points = int(n_points)
        if n_points <= 0:
            raise ValueError("n_projection_points must be positive")
        if self.dim_x == 1:
            lower = torch.min(self.X_field[:, 0])
            upper = torch.max(self.X_field[:, 0])
            return torch.linspace(
                float(lower.item()),
                float(upper.item()),
                n_points,
                dtype=self.dtype,
                device=self.device,
            ).reshape(-1, 1)
        generator = torch.Generator(device="cpu")
        if seed is not None:
            generator.manual_seed(int(seed))
        lower = torch.min(self.X_field, dim=0).values
        upper = torch.max(self.X_field, dim=0).values
        unit = torch.rand((n_points, self.dim_x), generator=generator, dtype=self.dtype)
        return lower.reshape(1, -1) + (upper - lower).reshape(1, -1) * unit.to(self.device)

    def _prepare_tangent_draws(self, seed: Optional[int]) -> None:
        with self._cache_lock:
            self._tangent_draw_seed = None if seed is None else int(seed)
            self._tangent_draw_cache.clear()

    def _tangent_draws_for_rank(self, rank: int, n_draws: int) -> Tensor:
        rank = int(rank)
        n_draws = max(1, int(n_draws))
        if rank < 0:
            raise ValueError("rank must be non-negative")
        if rank == 0:
            return torch.empty((n_draws, 0), dtype=self.dtype, device=self.device)
        if self.tangent_integration_rule == "paired_cubature":
            n_draws = self._paired_cubature_node_count(max(n_draws, 2 * rank + 1))
        key = (n_draws, rank)
        with self._cache_lock:
            cached = self._tangent_draw_cache.get(key)
            if cached is not None:
                return cached
            if self.tangent_integration_rule == "paired_cubature":
                draws = self._paired_cubature_standard_normal_draws(rank=rank, n_draws=n_draws)
            else:
                engine = torch.quasirandom.SobolEngine(
                    dimension=rank,
                    scramble=True,
                    seed=self._tangent_draw_seed,
                )
                unit = engine.draw(n_draws).to(dtype=self.dtype, device=self.device)
                eps = torch.finfo(self.dtype).eps
                unit = torch.clamp(unit, min=eps, max=1.0 - eps)
                draws = math.sqrt(2.0) * torch.erfinv(2.0 * unit - 1.0)
                if self.tangent_integration_rule == "moment_sobol" and n_draws > rank:
                    draws = self._moment_correct_standard_normal_draws(draws)
            self._tangent_draw_cache[key] = draws
            return draws

    def _paired_cubature_node_count(self, minimum: int) -> int:
        minimum = max(1, int(minimum))
        if minimum <= 1:
            return 1
        pairs = max(1, math.ceil((minimum - 1) / 2.0))
        return 2 * pairs + 1

    def _paired_cubature_standard_normal_draws(self, *, rank: int, n_draws: int) -> Tensor:
        rank = int(rank)
        n_draws = self._paired_cubature_node_count(n_draws)
        if rank <= 0:
            return torch.empty((n_draws, 0), dtype=self.dtype, device=self.device)
        n_pairs = (n_draws - 1) // 2
        if n_pairs < rank:
            n_pairs = rank
            n_draws = 2 * n_pairs + 1

        eye = torch.eye(rank, dtype=self.dtype, device=self.device)
        directions = eye
        extra = n_pairs - rank
        if extra > 0:
            engine = torch.quasirandom.SobolEngine(
                dimension=rank,
                scramble=True,
                seed=self._tangent_draw_seed,
            )
            unit = engine.draw(extra + 1).to(dtype=self.dtype, device=self.device)[1:]
            eps = torch.finfo(self.dtype).eps
            unit = torch.clamp(unit, min=eps, max=1.0 - eps)
            extra_dirs = math.sqrt(2.0) * torch.erfinv(2.0 * unit - 1.0)
            extra_dirs = extra_dirs / torch.clamp(torch.linalg.norm(extra_dirs, dim=1, keepdim=True), min=1e-30)
            directions = torch.cat([directions, extra_dirs], dim=0)

        draws = torch.zeros((2 * n_pairs + 1, rank), dtype=self.dtype, device=self.device)
        draws[1 : 1 + n_pairs] = directions[:n_pairs]
        draws[1 + n_pairs :] = -directions[:n_pairs]
        return self._moment_correct_standard_normal_draws(draws)

    def _moment_correct_standard_normal_draws(self, draws: Tensor) -> Tensor:
        centered = draws - torch.mean(draws, dim=0, keepdim=True)
        n = int(centered.shape[0])
        covariance = symmetrize(centered.T @ centered / float(n))
        eigvals, eigvecs = torch.linalg.eigh(covariance)
        eigvals = torch.clamp(eigvals, min=torch.finfo(self.dtype).eps)
        whitened = (centered @ eigvecs) * torch.rsqrt(eigvals).reshape(1, -1)
        return whitened @ eigvecs.T

    def _set_projection_measure(
        self,
        *,
        n_projection_points: int,
        projection_points: Optional[Tensor],
        projection_weights: Optional[Tensor],
        seed: Optional[int],
    ) -> None:
        if projection_points is None:
            points = self._default_projection_points(n_projection_points, seed)
        else:
            points = as_2d_points(projection_points, dtype=self.dtype, device=self.device)
        if points.shape[1] != self.dim_x:
            raise ValueError("projection_points dimension must match X_obs")
        if projection_weights is None:
            weights = torch.full(
                (points.shape[0],),
                1.0 / float(points.shape[0]),
                dtype=self.dtype,
                device=self.device,
            )
        else:
            weights = torch.as_tensor(projection_weights, dtype=self.dtype, device=self.device).reshape(-1)
            if weights.numel() != int(points.shape[0]):
                raise ValueError("projection_weights length must match projection_points")
            weights = weights / torch.clamp(torch.sum(weights), min=1e-30)
        self.projection_points = points
        self.projection_weights = weights

    def _set_input_transform(self) -> None:
        assert self.projection_points is not None
        if self.standardize_discrepancy_inputs:
            support_parts = [self.X_field, self.projection_points]
            if self.discrepancy_anchor_points is not None:
                support_parts.append(self.discrepancy_anchor_points)
            support = torch.cat(support_parts, dim=0)
            offset = torch.min(support, dim=0).values
            upper = torch.max(support, dim=0).values
            scale_raw = upper - offset
            scale = torch.where(
                scale_raw > 1e-12,
                scale_raw,
                torch.ones_like(scale_raw),
            )
        else:
            offset = torch.zeros(self.dim_x, dtype=self.dtype, device=self.device)
            scale = torch.ones(self.dim_x, dtype=self.dtype, device=self.device)
        self.input_offset = offset.to(dtype=self.dtype, device=self.device)
        self.input_scale = scale.to(dtype=self.dtype, device=self.device)
        self._anchor_conditioner = None

    def _kernel_points(self, points: Tensor) -> Tensor:
        assert self.input_offset is not None
        assert self.input_scale is not None
        points = as_2d_points(points, dtype=self.dtype, device=self.device)
        return (points - self.input_offset.reshape(1, -1)) / self.input_scale.reshape(1, -1)

    def _correlation_matrix(self, left: Tensor, right: Tensor) -> Tensor:
        assert self.lengthscale is not None
        return covariance_kernel(
            left,
            right,
            lengthscale=self.lengthscale,
            outputscale=1.0,
            config=self.kernel_config,
        ).to(dtype=self.dtype, device=self.device)

    def _anchor_factor(self) -> Optional[tuple[Tensor, Tensor]]:
        if self.discrepancy_anchor_points is None:
            return None
        assert self.lengthscale is not None
        if self._anchor_conditioner is None:
            anchors = self._kernel_points(self.discrepancy_anchor_points)
            k_aa = symmetrize(self._correlation_matrix(anchors, anchors))
            nugget = max(float(self.discrepancy_anchor_nugget), float(self.jitter))
            eye = torch.eye(int(k_aa.shape[0]), dtype=self.dtype, device=self.device)
            chol = stable_cholesky(k_aa + nugget * eye, jitter=self.jitter)
            self._anchor_conditioner = (anchors, chol)
        return self._anchor_conditioner

    def _conditioned_correlation_matrix(self, left: Tensor, right: Tensor) -> Tensor:
        base = self._correlation_matrix(left, right)
        factor = self._anchor_factor()
        if factor is None:
            return base
        anchors, chol = factor
        k_la = self._correlation_matrix(left, anchors)
        k_ar = self._correlation_matrix(anchors, right)
        solved = torch.cholesky_solve(k_ar, chol)
        conditioned = base - k_la @ solved
        if left.shape == right.shape and torch.equal(left, right):
            return symmetrize(conditioned)
        return conditioned

    def _default_lengthscale(self) -> Tensor:
        if self.ard:
            shape = (self.dim_x,)
        else:
            shape = (1,)
        return torch.full(
            shape,
            max(self.default_discrepancy_lengthscale, 1e-12),
            dtype=self.dtype,
            device=self.device,
        )

    def _projection_coverage(self) -> dict[str, object]:
        assert self.projection_points is not None
        x = self._kernel_points(self.X_field)
        z = self._kernel_points(self.projection_points)
        distances = torch.cdist(x, z)
        nearest = torch.min(distances, dim=1).values
        z_min = torch.min(z, dim=0).values
        z_max = torch.max(z, dim=0).values
        outside = torch.any((x < z_min.reshape(1, -1) - 1e-12) | (x > z_max.reshape(1, -1) + 1e-12), dim=1)
        return {
            "max_obs_to_projection_distance": float(torch.max(nearest).detach().cpu().item()),
            "mean_obs_to_projection_distance": float(torch.mean(nearest).detach().cpu().item()),
            "obs_outside_projection_box_fraction": float(torch.mean(outside.to(dtype=self.dtype)).detach().cpu().item()),
            "projection_box_min": z_min.detach().cpu().numpy(),
            "projection_box_max": z_max.detach().cpu().numpy(),
        }

    def _initial_outputscale(self) -> Tensor:
        try:
            theta_mid = self.theta_prior.midpoint(dtype=self.dtype, device=self.device)
            eta_mid = as_column(self.adapter.mean(theta_mid), dtype=self.dtype, device=self.device)
            residual = self.y_field - eta_mid
        except Exception:
            residual = self.y_field - torch.mean(self.y_field)
        value = torch.var(residual.reshape(-1), unbiased=False).clamp_min(1e-6)
        return value.to(dtype=self.dtype, device=self.device).reshape(())

    def _sigma2_quadrature_rule(
        self,
        *,
        alpha: float,
        beta: Tensor,
        n_points: int,
    ) -> tuple[Tensor, Tensor]:
        if n_points <= 0:
            raise ValueError("sigma2_quadrature_points must be positive")
        beta = torch.as_tensor(beta, dtype=self.dtype, device=self.device).reshape(()).clamp_min(1e-30)
        nodes_np, weights_np = np.polynomial.laguerre.laggauss(int(n_points))
        nodes = torch.as_tensor(nodes_np, dtype=self.dtype, device=self.device).reshape(-1)
        weights = torch.as_tensor(weights_np, dtype=self.dtype, device=self.device).reshape(-1)
        log_weights = torch.log(weights) + (float(alpha) - 1.0) * torch.log(nodes) - math.lgamma(float(alpha))
        log_weights = log_weights - torch.logsumexp(log_weights, dim=0)
        return beta / nodes, log_weights

    def _prepare_sigma2_quadrature(
        self,
        *,
        alpha: float,
        beta: Tensor,
        n_points: int,
    ) -> None:
        if alpha <= 1.0:
            raise ValueError("sigma2_prior_alpha must be greater than 1 so the prior mean is finite")
        self.sigma2_prior_alpha = float(alpha)
        self.sigma2_prior_beta = torch.as_tensor(beta, dtype=self.dtype, device=self.device).reshape(()).clamp_min(1e-30)
        self.sigma2_quadrature_points = int(n_points)
        self._sigma2_nodes, self._sigma2_log_weights = self._sigma2_quadrature_rule(
            alpha=self.sigma2_prior_alpha,
            beta=self.sigma2_prior_beta,
            n_points=self.sigma2_quadrature_points,
        )
        self._sigma2_rule_cache = {self.sigma2_quadrature_points: (self._sigma2_nodes, self._sigma2_log_weights)}

    def _set_outputscale_prior(
        self,
        outputscale: Tensor | float,
        *,
        sigma2_prior_alpha: float,
        sigma2_prior_beta: Optional[Tensor | float],
        sigma2_quadrature_points: int,
    ) -> Tensor:
        self.outputscale = torch.as_tensor(outputscale, dtype=self.dtype, device=self.device).reshape(()).clamp_min(1e-12)
        beta = (
            torch.as_tensor(sigma2_prior_beta, dtype=self.dtype, device=self.device).reshape(()).clamp_min(1e-30)
            if sigma2_prior_beta is not None
            else self.outputscale * max(float(sigma2_prior_alpha) - 1.0, 1e-6)
        )
        self._prepare_sigma2_quadrature(
            alpha=float(sigma2_prior_alpha),
            beta=beta,
            n_points=int(sigma2_quadrature_points),
        )
        return self.outputscale

    def _case_level_log_marginal_likelihood(self, theta_samples: Tensor) -> Tensor:
        theta_batch = self._as_theta_batch(theta_samples)
        values = self.observation_log_likelihood(theta_batch).reshape(-1)
        return torch.logsumexp(values, dim=0) - math.log(float(theta_batch.shape[0]))

    def fit_outputscale_empirical_bayes(
        self,
        *,
        theta_samples: Optional[Tensor] = None,
        theta_sample_count: int = 12,
        n_restarts: int = 1,
        adam_steps: int = 40,
        lbfgs_steps: int = 0,
        seed: Optional[int] = None,
    ) -> "RTKOHDiscrepancy":
        """Estimate the case-level outputscale once, then freeze it.

        The objective is the prior-integrated marginal likelihood over a small
        theta sample set, mirroring the OKOH empirical-Bayes pattern while
        keeping the amplitude outside the outer theta loop.
        """
        self._require_fit()
        if self.sigma2_prior_beta is None:
            raise RuntimeError("sigma2 prior must be initialized before outputscale estimation")
        if theta_samples is None:
            theta_samples = self.sample_base_prior(int(theta_sample_count), seed=seed)
        theta_samples = self._as_theta_batch(theta_samples)
        if theta_samples.shape[0] <= 0:
            raise ValueError("theta_samples must contain at least one sample")
        if n_restarts <= 0:
            raise ValueError("n_restarts must be positive")

        init_outputscale = self.outputscale if self.outputscale is not None else self._initial_outputscale()
        init_outputscale = torch.as_tensor(init_outputscale, dtype=self.dtype, device=self.device).reshape(()).clamp_min(1e-12)
        alpha = float(self.sigma2_prior_alpha)
        if alpha <= 1.0:
            raise RuntimeError("sigma2_prior_alpha must exceed 1 for empirical-Bayes outputscale estimation")

        best_value: Optional[float] = None
        best_outputscale: Optional[Tensor] = None

        for restart in range(int(n_restarts)):
            if restart == 0:
                log_outputscale_init = torch.log(init_outputscale.unsqueeze(0))
            else:
                log_outputscale_init = torch.log(init_outputscale.unsqueeze(0)) + 0.5 * torch.randn(
                    1,
                    dtype=self.dtype,
                    device=self.device,
                )

            log_outputscale = torch.nn.Parameter(log_outputscale_init.clone())
            parameters = [log_outputscale]
            optimizer = torch.optim.Adam(parameters, lr=0.05)
            for _ in range(int(adam_steps)):
                optimizer.zero_grad()
                candidate_outputscale = torch.exp(log_outputscale[0]).clamp_min(1e-12)
                self._set_outputscale_prior(
                    candidate_outputscale,
                    sigma2_prior_alpha=alpha,
                    sigma2_prior_beta=None,
                    sigma2_quadrature_points=int(self.sigma2_quadrature_points),
                )
                objective = -self._case_level_log_marginal_likelihood(theta_samples)
                objective.backward()
                optimizer.step()

            if lbfgs_steps > 0:
                optimizer_lbfgs = torch.optim.LBFGS(
                    parameters,
                    lr=0.5,
                    max_iter=int(lbfgs_steps),
                    line_search_fn="strong_wolfe",
                )

                def closure() -> Tensor:
                    optimizer_lbfgs.zero_grad()
                    candidate_outputscale = torch.exp(log_outputscale[0]).clamp_min(1e-12)
                    self._set_outputscale_prior(
                        candidate_outputscale,
                        sigma2_prior_alpha=alpha,
                        sigma2_prior_beta=None,
                        sigma2_quadrature_points=int(self.sigma2_quadrature_points),
                    )
                    objective_inner = -self._case_level_log_marginal_likelihood(theta_samples)
                    objective_inner.backward()
                    return objective_inner

                try:
                    optimizer_lbfgs.step(closure)
                except RuntimeError:
                    pass

            current_outputscale = torch.exp(log_outputscale.detach()[0]).clamp_min(1e-12)
            self._set_outputscale_prior(
                current_outputscale,
                sigma2_prior_alpha=alpha,
                sigma2_prior_beta=None,
                sigma2_quadrature_points=int(self.sigma2_quadrature_points),
            )
            current_value = float(self._case_level_log_marginal_likelihood(theta_samples).detach().cpu().item())
            if best_value is None or current_value > best_value:
                best_value = current_value
                best_outputscale = current_outputscale.detach().clone()

        if best_outputscale is None or best_value is None:
            raise RuntimeError("failed to estimate RTKOH outputscale")

        self._set_outputscale_prior(
            best_outputscale,
            sigma2_prior_alpha=alpha,
            sigma2_prior_beta=None,
            sigma2_quadrature_points=int(self.sigma2_quadrature_points),
        )
        self.outputscale_estimated = True
        return self

    def fit(
        self,
        *,
        obs_noise_var: float = 0.01,
        n_projection_points: Optional[int] = None,
        projection_points: Optional[Tensor] = None,
        projection_weights: Optional[Tensor] = None,
        n_quadrature: Optional[int] = None,
        quadrature_points: Optional[Tensor] = None,
        quadrature_weights: Optional[Tensor] = None,
        discrepancy_lengthscale: Optional[Tensor | float] = None,
        discrepancy_outputscale: Optional[Tensor | float] = None,
        sigma2_prior_alpha: float = 3.0,
        sigma2_prior_beta: Optional[Tensor | float] = None,
        sigma2_quadrature_points: int = 9,
        tangent_projection_samples: Optional[int] = None,
        include_emulator_value_uncertainty: bool = True,
        include_emulator_gradient_uncertainty: bool = True,
        adaptive_mixture: Optional[bool] = None,
        adaptive_loglik_tol: Optional[float] = None,
        jitter: float = 1e-8,
        seed: Optional[int] = None,
        verbose: bool = True,
    ) -> "RTKOHDiscrepancy":
        del verbose
        self.obs_noise_var = float(obs_noise_var)
        self._obs_noise_matrix = None
        self._eye_cache = {}
        self.include_emulator_value_uncertainty = bool(include_emulator_value_uncertainty)
        self.include_emulator_gradient_uncertainty = bool(include_emulator_gradient_uncertainty)
        if tangent_projection_samples is not None:
            self.tangent_projection_samples = max(1, int(tangent_projection_samples))
        if adaptive_mixture is not None:
            self.adaptive_mixture = bool(adaptive_mixture)
        if adaptive_loglik_tol is not None:
            self.adaptive_loglik_tol = float(adaptive_loglik_tol)
        self.jitter = float(jitter)

        if projection_points is None and quadrature_points is not None:
            projection_points = quadrature_points
        if projection_weights is None and quadrature_weights is not None:
            projection_weights = quadrature_weights
        if n_projection_points is None:
            n_projection_points = int(n_quadrature) if n_quadrature is not None else max(64, 4 * self.n_field)
        self._set_projection_measure(
            n_projection_points=int(n_projection_points),
            projection_points=projection_points,
            projection_weights=projection_weights,
            seed=None if seed is None else int(seed) + 31,
        )
        assert self.projection_points is not None
        self._set_input_transform()

        if discrepancy_lengthscale is None:
            lengthscale = self._default_lengthscale()
        else:
            lengthscale = torch.as_tensor(discrepancy_lengthscale, dtype=self.dtype, device=self.device).reshape(-1)
            if self.ard and lengthscale.numel() == 1:
                lengthscale = lengthscale.repeat(self.dim_x)
        self.lengthscale = torch.clamp(lengthscale.to(dtype=self.dtype, device=self.device), min=1e-12)
        if discrepancy_outputscale is None:
            if sigma2_prior_beta is None:
                initial_outputscale = self._initial_outputscale()
            else:
                beta = torch.as_tensor(sigma2_prior_beta, dtype=self.dtype, device=self.device).reshape(()).clamp_min(1e-30)
                initial_outputscale = beta / max(float(sigma2_prior_alpha) - 1.0, 1e-6)
        else:
            initial_outputscale = torch.as_tensor(discrepancy_outputscale, dtype=self.dtype, device=self.device).reshape(()).clamp_min(1e-12)
        self.outputscale_estimated = False
        self._set_outputscale_prior(
            initial_outputscale,
            sigma2_prior_alpha=float(sigma2_prior_alpha),
            sigma2_prior_beta=sigma2_prior_beta,
            sigma2_quadrature_points=int(sigma2_quadrature_points),
        )
        self._kernel_blocks = None
        self._prepare_tangent_draws(None if seed is None else int(seed) + 97)
        self.is_fitted = True
        try:
            self._pilot_tangent_projection_samples(seed=None if seed is None else int(seed) + 307)
            if discrepancy_outputscale is None and sigma2_prior_beta is None:
                self.fit_outputscale_empirical_bayes(
                    # This EB step only sets the case-level prior mean for
                    # sigma_delta^2.  Keep it deliberately light because each
                    # objective evaluation calls the full theta-local geometry
                    # likelihood.
                    theta_sample_count=max(12, 3 * self.dim_theta),
                    n_restarts=1,
                    adam_steps=40,
                    lbfgs_steps=0,
                    seed=None if seed is None else int(seed) + 211,
                )
        except Exception:
            self.is_fitted = False
            raise
        return self

    def _eye(self, n: int) -> Tensor:
        n = int(n)
        with self._cache_lock:
            cached = self._eye_cache.get(n)
            if cached is None:
                cached = torch.eye(n, dtype=self.dtype, device=self.device)
                self._eye_cache[n] = cached
            return cached

    def _observation_noise_matrix(self) -> Tensor:
        with self._cache_lock:
            if self._obs_noise_matrix is None:
                self._obs_noise_matrix = self.obs_noise_var * self._eye(self.n_field)
            return self._obs_noise_matrix

    def _sigma2_rule(self, n_points: int) -> tuple[Tensor, Tensor]:
        assert self.sigma2_prior_beta is not None
        n_points = int(n_points)
        with self._cache_lock:
            cached = self._sigma2_rule_cache.get(n_points)
            if cached is None:
                cached = self._sigma2_quadrature_rule(
                    alpha=self.sigma2_prior_alpha,
                    beta=self.sigma2_prior_beta,
                    n_points=n_points,
                )
                self._sigma2_rule_cache[n_points] = cached
            return cached

    def _adaptive_prefixes(self, max_count: int, candidates: tuple[int, ...]) -> list[int]:
        max_count = int(max_count)
        if max_count <= 0:
            return []
        if not self.adaptive_mixture:
            return [max_count]
        values = sorted({max(1, min(max_count, int(item))) for item in candidates if int(item) > 0})
        if max_count not in values:
            values.append(max_count)
        return values

    def _adaptive_budget_sequence(self, *, n_geom: int, n_sigma: int) -> list[tuple[int, int]]:
        if int(n_geom) <= 0 or int(n_sigma) <= 0:
            raise RuntimeError("invalid mixture budget")
        return [(int(n_geom), int(n_sigma))]

    def _tangent_node_count_from_minimum(self, minimum: int) -> int:
        minimum = max(1, int(minimum))
        if self.tangent_integration_rule == "paired_cubature":
            return self._paired_cubature_node_count(minimum)
        return minimum

    def _cap_tangent_node_count(self, count: int) -> int:
        count = max(1, int(count))
        if self.tangent_projection_max_samples is None:
            return count
        cap = max(1, int(self.tangent_projection_max_samples))
        if self.tangent_integration_rule == "paired_cubature" and cap > 1 and cap % 2 == 0:
            cap -= 1
        return max(1, min(count, cap))

    def _estimate_jacobian_rank(self, theta: Tensor) -> int:
        _, _, _, jac_cov, _ = self._geometry_posterior(theta)
        _, _, rank, _, _ = self._low_rank_jacobian_sampler(jac_cov)
        return int(rank.detach().cpu().item())

    def _pilot_tangent_projection_samples(self, *, seed: Optional[int]) -> None:
        if not self.include_emulator_gradient_uncertainty:
            self.tangent_projection_samples = 1
            self.tangent_projection_pilot = {
                "enabled": False,
                "reason": "emulator_gradient_uncertainty_disabled",
                "selected_samples": 1,
                "max_rank": 0,
            }
            return

        n_pilot = max(1, int(self.tangent_pilot_samples))
        theta_pilot = self.sample_base_prior(n_pilot, seed=seed)
        ranks = [self._estimate_jacobian_rank(theta_pilot[i]) for i in range(theta_pilot.shape[0])]
        max_rank = max(ranks) if ranks else 0
        if max_rank <= 0:
            selected = 1
        else:
            baseline = max(
                int(self.tangent_projection_min_samples),
                int(self.tangent_projection_samples),
                2 * int(max_rank) + 1,
            )
            selected = self._tangent_node_count_from_minimum(baseline)
        selected = self._cap_tangent_node_count(selected)

        diagnostics: dict[str, object] = {
            "enabled": bool(self.adaptive_mixture),
            "pilot_samples": int(n_pilot),
            "rank_values": ranks,
            "max_rank": int(max_rank),
            "baseline_samples": int(selected),
            "selected_samples": int(selected),
            "max_samples": None if self.tangent_projection_max_samples is None else int(self.tangent_projection_max_samples),
            "loglik_tol": float(self.adaptive_loglik_tol),
            "converged": False,
            "candidate_samples": [],
            "candidate_loglik": [],
            "candidate_delta": [],
            "selected_delta": math.nan,
        }

        if max_rank <= 0 or not self.adaptive_mixture:
            self.tangent_projection_samples = int(selected)
            diagnostics["converged"] = True
            self.tangent_projection_pilot = diagnostics
            return

        candidates: list[int] = []
        if self.tangent_integration_rule == "paired_cubature":
            pairs = max(1, (int(selected) - 1) // 2)
            for _ in range(max(0, int(self.tangent_pilot_max_doublings)) + 1):
                capped = self._cap_tangent_node_count(2 * pairs + 1)
                candidates.append(capped)
                if self.tangent_projection_max_samples is not None and capped < 2 * pairs + 1:
                    break
                pairs *= 2
        else:
            count = int(selected)
            for _ in range(max(0, int(self.tangent_pilot_max_doublings)) + 1):
                capped = self._cap_tangent_node_count(count)
                candidates.append(capped)
                if self.tangent_projection_max_samples is not None and capped < count:
                    break
                count *= 2
        candidates = sorted(set(int(item) for item in candidates if int(item) > 0))

        previous: Optional[Tensor] = None
        best = int(candidates[-1])
        original = int(self.tangent_projection_samples)
        try:
            for candidate in candidates:
                self.tangent_projection_samples = int(candidate)
                values = self.observation_log_likelihood(theta_pilot).reshape(-1).detach()
                diagnostics["candidate_samples"].append(int(candidate))  # type: ignore[index]
                diagnostics["candidate_loglik"].append(values.detach().cpu().tolist())  # type: ignore[index]
                if previous is not None:
                    delta = torch.max(torch.abs(values - previous))
                    delta_float = float(delta.detach().cpu().item())
                    diagnostics["candidate_delta"].append(delta_float)  # type: ignore[index]
                    diagnostics["selected_delta"] = delta_float
                    if delta_float <= float(self.adaptive_loglik_tol):
                        best = int(candidate)
                        diagnostics["converged"] = True
                        break
                previous = values
        finally:
            self.tangent_projection_samples = original

        self.tangent_projection_samples = int(best)
        diagnostics["selected_samples"] = int(best)
        self.tangent_projection_pilot = diagnostics

    def sample_base_prior(self, n_samples: int, seed: Optional[int] = None) -> Tensor:
        if seed is not None:
            torch.manual_seed(seed)
        return self.theta_prior.sample_torch(n_samples, dtype=self.dtype, device=self.device)

    def log_base_prior(self, z: Tensor) -> Tensor:
        return self.theta_prior.log_prob_torch(self._as_theta_batch(z)).reshape(-1, 1)

    def _kernel_matrices(self) -> tuple[Tensor, Tensor, Tensor]:
        self._require_fit()
        assert self.projection_points is not None
        assert self.lengthscale is not None
        with self._cache_lock:
            if self._kernel_blocks is None:
                x_field = self._kernel_points(self.X_field)
                z_proj = self._kernel_points(self.projection_points)
                r_xx = self._conditioned_correlation_matrix(x_field, x_field)
                r_xz = self._conditioned_correlation_matrix(x_field, z_proj)
                r_zz = self._conditioned_correlation_matrix(z_proj, z_proj)
                self._kernel_blocks = (symmetrize(r_xx), r_xz, symmetrize(r_zz))
            return self._kernel_blocks

    def _projected_covariance_from_kernel_blocks(
        self,
        *,
        r_ee: Tensor,
        r_ez: Tensor,
        r_zz: Tensor,
        jacobian_samples: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        assert self.projection_weights is not None
        n_components = int(jacobian_samples.shape[0])

        # Empirical inner product: h = K(X,Z) W J and H = J^T W K(Z,Z) W J.
        weights = self.projection_weights.reshape(1, -1, 1)
        weighted_j = weights * jacobian_samples
        h = torch.matmul(r_ez.reshape(1, r_ez.shape[0], r_ez.shape[1]), weighted_j)
        r_weighted_j = torch.matmul(r_zz.reshape(1, r_zz.shape[0], r_zz.shape[1]), weighted_j)
        hessian = torch.bmm(weighted_j.transpose(1, 2), r_weighted_j)
        hessian = symmetrize(hessian)
        correction, ranks, condition, deficient, low_rank_factor = self._schur_correction_batch(h, hessian)
        k_perps = symmetrize(r_ee.reshape(1, r_ee.shape[0], r_ee.shape[1]) - correction)
        k_perps = self._clip_psd_batch(k_perps)
        if n_components == 1:
            k_perps = k_perps.reshape(1, r_ee.shape[0], r_ee.shape[1])
        return k_perps, ranks, condition, deficient

    def _projected_covariance_low_rank_from_kernel_blocks(
        self,
        *,
        r_ez: Tensor,
        r_zz: Tensor,
        jacobian_samples: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        assert self.projection_weights is not None
        weights = self.projection_weights.reshape(1, -1, 1)
        weighted_j = weights * jacobian_samples
        h = torch.matmul(r_ez.reshape(1, r_ez.shape[0], r_ez.shape[1]), weighted_j)
        r_weighted_j = torch.matmul(r_zz.reshape(1, r_zz.shape[0], r_zz.shape[1]), weighted_j)
        hessian = symmetrize(torch.bmm(weighted_j.transpose(1, 2), r_weighted_j))
        _, ranks, condition, deficient, low_rank_factor = self._schur_correction_batch(h, hessian)
        return low_rank_factor, ranks, condition, deficient

    def _geometry_posterior(self, theta: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        self._require_fit()
        assert self.projection_points is not None
        posterior = self.adapter.geometry_posterior(
            theta.reshape(1, -1),
            jacobian_points=self.projection_points,
            include_value_noise=False,
        )
        eta_mean = as_column(posterior.value_mean, dtype=self.dtype, device=self.device)
        eta_cov = symmetrize(posterior.value_covariance.to(dtype=self.dtype, device=self.device))
        value_jac_cov = posterior.value_jacobian_covariance.to(dtype=self.dtype, device=self.device)
        jac_mean = posterior.jacobian_mean.to(dtype=self.dtype, device=self.device)
        n_proj = int(self.projection_points.shape[0])
        if jac_mean.shape != (n_proj, self.dim_theta):
            raise RuntimeError(
                "Jacobian mean shape mismatch: "
                f"expected {(n_proj, self.dim_theta)}, got {tuple(jac_mean.shape)}"
            )
        jac_cov = symmetrize(posterior.jacobian_covariance.to(dtype=self.dtype, device=self.device))
        expected_cov_shape = (n_proj * self.dim_theta, n_proj * self.dim_theta)
        if jac_cov.shape != expected_cov_shape:
            raise RuntimeError(f"Jacobian covariance shape mismatch: expected {expected_cov_shape}, got {tuple(jac_cov.shape)}")
        if value_jac_cov.shape != (self.n_field, n_proj * self.dim_theta):
            raise RuntimeError(
                "Value-Jacobian covariance shape mismatch: "
                f"expected {(self.n_field, n_proj * self.dim_theta)}, got {tuple(value_jac_cov.shape)}"
            )

        if self.standardize_theta_geometry:
            scale = self.theta_scale.reshape(1, -1)
            jac_mean = jac_mean * scale
            scale_vec = scale.repeat(n_proj, 1).reshape(-1)
            jac_cov = jac_cov * torch.outer(scale_vec, scale_vec)
            value_jac_cov = value_jac_cov * scale_vec.reshape(1, -1)
        if not self.include_emulator_value_uncertainty:
            eta_cov = torch.zeros_like(eta_cov)
            value_jac_cov = torch.zeros_like(value_jac_cov)
        if not self.include_emulator_gradient_uncertainty:
            jac_cov = torch.zeros_like(jac_cov)
            value_jac_cov = torch.zeros_like(value_jac_cov)
        return eta_mean, eta_cov, jac_mean, jac_cov, value_jac_cov

    def _psd_factor_pinv_rank(self, matrix: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        matrix = symmetrize(matrix)
        eigvals, eigvecs = torch.linalg.eigh(matrix)
        eigvals = torch.clamp(eigvals, min=0.0)
        max_val = torch.max(eigvals).clamp_min(torch.finfo(self.dtype).eps)
        tol = torch.clamp(max_val, min=1.0) * self.rank_relative_tol
        keep = eigvals > tol
        sqrt_vals = torch.where(keep, torch.sqrt(eigvals), torch.zeros_like(eigvals))
        inv_vals = torch.where(keep, 1.0 / torch.clamp(eigvals, min=torch.finfo(self.dtype).tiny), torch.zeros_like(eigvals))
        factor = eigvecs * sqrt_vals.reshape(1, -1)
        pinv = torch.matmul(eigvecs * inv_vals.reshape(1, -1), eigvecs.T)
        rank = torch.sum(keep).to(dtype=self.dtype)
        return factor, symmetrize(pinv), rank

    def _low_rank_jacobian_sampler(
        self,
        jac_cov: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        matrix = symmetrize(jac_cov)
        eigvals, eigvecs = torch.linalg.eigh(matrix)
        eigvals = torch.clamp(eigvals, min=0.0)
        order = torch.argsort(eigvals, descending=True)
        eigvals = eigvals.index_select(0, order)
        eigvecs = eigvecs.index_select(1, order)
        max_val = torch.max(eigvals).clamp_min(torch.finfo(self.dtype).eps)
        tol = torch.clamp(max_val, min=1.0) * self.rank_relative_tol
        positive = eigvals > tol
        positive_vals = eigvals[positive]
        numerical_rank = torch.sum(positive).to(dtype=self.dtype)
        if positive_vals.numel() == 0:
            factor = torch.zeros((eigvecs.shape[0], 0), dtype=self.dtype, device=self.device)
            pinv = torch.zeros((eigvecs.shape[0], eigvecs.shape[0]), dtype=self.dtype, device=self.device)
            tail_fraction = torch.zeros((), dtype=self.dtype, device=self.device)
            return factor, symmetrize(pinv), numerical_rank, numerical_rank, tail_fraction

        sqrt_vals = torch.sqrt(positive_vals)
        factor = eigvecs[:, positive] * sqrt_vals.reshape(1, -1)
        inv_vals = 1.0 / torch.clamp(positive_vals, min=torch.finfo(self.dtype).tiny)
        pinv = torch.matmul(eigvecs[:, positive] * inv_vals.reshape(1, -1), eigvecs[:, positive].T)
        tail_fraction = torch.zeros((), dtype=self.dtype, device=self.device)
        return factor, symmetrize(pinv), numerical_rank, numerical_rank, tail_fraction

    def _jacobian_samples(self, jac_mean: Tensor, jac_cov: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        assert self.projection_points is not None
        n_proj = int(self.projection_points.shape[0])
        if self.include_emulator_gradient_uncertainty:
            factor, jac_pinv, jac_rank, qmc_rank, tail_fraction = self._low_rank_jacobian_sampler(jac_cov)
            rank_int = int(jac_rank.detach().cpu().item())
            n_draws = max(1, int(self.tangent_projection_samples))
            draws = self._tangent_draws_for_rank(rank_int, n_draws)
            if factor.shape[1] > 0:
                samples = jac_mean.reshape(1, -1) + draws @ factor.T
            else:
                samples = jac_mean.reshape(1, -1).expand(n_draws, -1)
        else:
            samples = jac_mean.reshape(1, -1).expand(1, -1)
            jac_pinv = torch.zeros_like(jac_cov)
            jac_rank = torch.zeros((), dtype=self.dtype, device=self.device)
            qmc_rank = torch.zeros((), dtype=self.dtype, device=self.device)
            tail_fraction = torch.zeros((), dtype=self.dtype, device=self.device)
        return samples.reshape(samples.shape[0], n_proj, self.dim_theta), jac_pinv, jac_rank, qmc_rank, tail_fraction

    def _condition_values_on_jacobian(
        self,
        *,
        value_mean: Tensor,
        value_cov: Tensor,
        value_jac_cov: Tensor,
        jac_mean: Tensor,
        jac_cov: Tensor,
        jacobian_samples: Tensor,
        jac_pinv_override: Optional[Tensor] = None,
        jac_rank_override: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        q_mean = jac_mean.reshape(-1)
        samples_flat = jacobian_samples.reshape(jacobian_samples.shape[0], -1)
        if value_jac_cov.shape[1] != q_mean.numel():
            raise RuntimeError("value-Jacobian covariance dimension does not match Jacobian samples")
        if self.include_emulator_gradient_uncertainty:
            if jac_pinv_override is None or jac_rank_override is None:
                _, jac_pinv, jac_rank = self._psd_factor_pinv_rank(jac_cov)
            else:
                jac_pinv = jac_pinv_override
                jac_rank = jac_rank_override
            gain = value_jac_cov @ jac_pinv
            offsets = samples_flat - q_mean.reshape(1, -1)
            conditioned_means = value_mean.reshape(1, -1) + offsets @ gain.T
            conditioned_cov = symmetrize(value_cov - gain @ value_jac_cov.T)
        else:
            jac_pinv = torch.zeros_like(jac_cov)
            jac_rank = torch.zeros((), dtype=self.dtype, device=self.device)
            conditioned_means = value_mean.reshape(1, -1).expand(jacobian_samples.shape[0], -1)
            conditioned_cov = value_cov
        if not self.include_emulator_value_uncertainty:
            conditioned_cov = torch.zeros_like(conditioned_cov)
        return conditioned_means, symmetrize(conditioned_cov), jac_pinv, jac_rank

    def _psd_pinv_rank_batch(self, matrices: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        matrices = symmetrize(matrices)
        eigvals, eigvecs = torch.linalg.eigh(matrices)
        eigvals = torch.clamp(eigvals, min=0.0)
        max_vals = torch.max(eigvals, dim=-1).values
        tol = torch.clamp(max_vals, min=1.0).reshape(-1, 1) * self.rank_relative_tol
        keep = eigvals > tol
        inv_vals = torch.where(keep, 1.0 / torch.clamp(eigvals, min=torch.finfo(self.dtype).tiny), torch.zeros_like(eigvals))
        pinv = torch.matmul(eigvecs * inv_vals.unsqueeze(-2), eigvecs.transpose(-1, -2))
        ranks = torch.sum(keep, dim=-1).to(dtype=self.dtype)
        positive_min = torch.where(keep, eigvals, torch.full_like(eigvals, torch.inf)).min(dim=-1).values
        condition = max_vals / torch.clamp(positive_min, min=torch.finfo(self.dtype).eps)
        condition = torch.where(ranks > 0, condition, torch.full_like(condition, torch.inf))
        deficient = ranks < float(matrices.shape[-1])
        return symmetrize(pinv), ranks, condition, deficient

    def _schur_correction_batch(self, h: Tensor, hessian: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        hessian = symmetrize(hessian)
        eigvals, eigvecs = torch.linalg.eigh(hessian)
        eigvals = torch.clamp(eigvals, min=0.0)
        max_vals = torch.max(eigvals, dim=-1).values
        tol = torch.clamp(max_vals, min=1.0).reshape(-1, 1) * self.rank_relative_tol
        keep = eigvals > tol
        inv_sqrt = torch.where(
            keep,
            torch.rsqrt(torch.clamp(eigvals, min=torch.finfo(self.dtype).tiny)),
            torch.zeros_like(eigvals),
        )
        weighted_vecs = eigvecs * inv_sqrt.unsqueeze(-2)
        projected = torch.bmm(h, weighted_vecs)
        correction = torch.bmm(projected, projected.transpose(1, 2))
        ranks = torch.sum(keep, dim=-1).to(dtype=self.dtype)
        positive_min = torch.where(keep, eigvals, torch.full_like(eigvals, torch.inf)).min(dim=-1).values
        condition = max_vals / torch.clamp(positive_min, min=torch.finfo(self.dtype).eps)
        condition = torch.where(ranks > 0, condition, torch.full_like(condition, torch.inf))
        deficient = ranks < float(hessian.shape[-1])
        return symmetrize(correction), ranks, condition, deficient, projected

    def _clip_psd_batch(self, matrices: Tensor) -> Tensor:
        matrices = symmetrize(matrices)
        eigvals, eigvecs = torch.linalg.eigh(matrices)
        eigvals = torch.clamp(eigvals, min=0.0)
        return symmetrize(torch.matmul(eigvecs * eigvals.unsqueeze(-2), eigvecs.transpose(-1, -2)))

    def _projected_covariance_batch(
        self,
        eval_points: Tensor,
        jacobian_samples: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        self._require_fit()
        assert self.projection_points is not None
        assert self.projection_weights is not None
        assert self.lengthscale is not None
        eval_points = as_2d_points(eval_points, dtype=self.dtype, device=self.device)
        eval_kernel_points = self._kernel_points(eval_points)
        projection_kernel_points = self._kernel_points(self.projection_points)
        r_ee = self._conditioned_correlation_matrix(eval_kernel_points, eval_kernel_points)
        r_ez = self._conditioned_correlation_matrix(eval_kernel_points, projection_kernel_points)
        del projection_kernel_points
        _, _, r_zz = self._kernel_matrices()
        return self._projected_covariance_from_kernel_blocks(
            r_ee=symmetrize(r_ee),
            r_ez=r_ez,
            r_zz=r_zz,
            jacobian_samples=jacobian_samples,
        )

    def _projected_observation_covariance_batch(
        self,
        jacobian_samples: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        r_xx, r_xz, r_zz = self._kernel_matrices()
        return self._projected_covariance_from_kernel_blocks(
            r_ee=r_xx,
            r_ez=r_xz,
            r_zz=r_zz,
            jacobian_samples=jacobian_samples,
        )

    def _projected_observation_low_rank_batch(
        self,
        jacobian_samples: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        r_xx, r_xz, r_zz = self._kernel_matrices()
        factors, ranks, condition, deficient = self._projected_covariance_low_rank_from_kernel_blocks(
            r_ez=r_xz,
            r_zz=r_zz,
            jacobian_samples=jacobian_samples,
        )
        return r_xx, factors, ranks, condition, deficient

    def _batched_cholesky(self, matrices: Tensor) -> Tensor:
        matrices = symmetrize(matrices)
        identity = self._eye(int(matrices.shape[-1])).reshape(1, matrices.shape[-1], matrices.shape[-1])
        try:
            return torch.linalg.cholesky(matrices + self.jitter * identity)
        except RuntimeError:
            rows = [stable_cholesky(matrices[i], jitter=self.jitter) for i in range(matrices.shape[0])]
            return torch.stack(rows, dim=0)

    def _component_gaussian_terms(self, residual: Tensor, covariances: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        chols = self._batched_cholesky(covariances)
        if residual.ndim == 1:
            residual_vec = residual.reshape(1, -1, 1).expand(covariances.shape[0], -1, -1)
        elif residual.ndim == 2 and residual.shape[1] == 1:
            residual_vec = residual.reshape(1, -1, 1).expand(covariances.shape[0], -1, -1)
        elif residual.ndim == 2:
            residual_vec = residual.reshape(residual.shape[0], residual.shape[1], 1)
        elif residual.ndim == 3:
            residual_vec = residual
        else:
            raise ValueError("residual must have shape [n], [n,1], [batch,n], or [batch,n,1]")
        if residual_vec.shape[0] != covariances.shape[0]:
            if residual_vec.shape[0] == 1:
                residual_vec = residual_vec.expand(covariances.shape[0], -1, -1)
            else:
                raise ValueError("residual batch dimension must match covariance batch dimension")
        alphas = torch.cholesky_solve(residual_vec, chols)
        quadratic = torch.sum(residual_vec * alphas, dim=(1, 2))
        logdet = 2.0 * torch.sum(torch.log(torch.diagonal(chols, dim1=-2, dim2=-1)), dim=1)
        log_likes = -0.5 * (self.n_field * math.log(2.0 * math.pi) + logdet + quadratic)
        return log_likes, chols, alphas, logdet

    def _component_gaussian_terms_low_rank_downdate(
        self,
        *,
        residuals: Tensor,
        base_covariance: Tensor,
        base_kernel: Tensor,
        low_rank_factors: Tensor,
        sigma2_nodes: Tensor,
    ) -> tuple[Tensor, bool]:
        """Gaussian log terms for B_t - sigma2_t Q_s Q_s^T without S*T Cholesky."""
        g_count = int(residuals.shape[0])
        n_sigma = int(sigma2_nodes.numel())
        n_obs = int(base_covariance.shape[0])
        rank = int(low_rank_factors.shape[-1])
        base_covs = symmetrize(
            base_covariance.reshape(1, n_obs, n_obs)
            + sigma2_nodes.reshape(n_sigma, 1, 1) * base_kernel.reshape(1, n_obs, n_obs)
        )
        base_chols = self._batched_cholesky(base_covs)
        base_logdet = 2.0 * torch.sum(torch.log(torch.diagonal(base_chols, dim1=-2, dim2=-1)), dim=1)

        if n_obs <= 96:
            if rank == 0:
                residual_grid = residuals.reshape(1, g_count, n_obs, 1).expand(n_sigma, -1, -1, -1)
                chols_grid = base_chols.reshape(n_sigma, 1, n_obs, n_obs).expand(-1, g_count, -1, -1)
                alphas = torch.cholesky_solve(
                    residual_grid.reshape(n_sigma * g_count, n_obs, 1),
                    chols_grid.reshape(n_sigma * g_count, n_obs, n_obs),
                ).reshape(n_sigma, g_count, n_obs, 1)
                quadratic = torch.sum(residual_grid * alphas, dim=(2, 3))
                log_likes = -0.5 * (
                    self.n_field * math.log(2.0 * math.pi)
                    + base_logdet.reshape(n_sigma, 1)
                    + quadratic
                )
                return log_likes.transpose(0, 1).reshape(g_count * n_sigma), True

            sqrt_sigma = torch.sqrt(torch.clamp(sigma2_nodes, min=0.0)).reshape(n_sigma, 1, 1, 1)
            u = sqrt_sigma * low_rank_factors.reshape(1, g_count, n_obs, rank)
            chols_grid = base_chols.reshape(n_sigma, 1, n_obs, n_obs).expand(-1, g_count, -1, -1)
            flat_chols = chols_grid.reshape(n_sigma * g_count, n_obs, n_obs)
            flat_u = u.reshape(n_sigma * g_count, n_obs, rank)
            b_inv_u = torch.cholesky_solve(flat_u, flat_chols).reshape(n_sigma, g_count, n_obs, rank)
            identity_rank = torch.eye(rank, dtype=self.dtype, device=self.device).reshape(1, 1, rank, rank)
            middle = symmetrize(identity_rank - torch.einsum("tgnr,tgnq->tgrq", u, b_inv_u))
            try:
                middle_chols = torch.linalg.cholesky(middle.reshape(n_sigma * g_count, rank, rank)).reshape(
                    n_sigma, g_count, rank, rank
                )
            except RuntimeError:
                correction = torch.bmm(low_rank_factors, low_rank_factors.transpose(1, 2))
                k_perps = symmetrize(base_kernel.reshape(1, n_obs, n_obs) - correction)
                covs = symmetrize(
                    base_covariance.reshape(1, 1, n_obs, n_obs)
                    + sigma2_nodes.reshape(1, n_sigma, 1, 1) * k_perps.reshape(g_count, 1, n_obs, n_obs)
                )
                residuals_flat = (
                    residuals.reshape(g_count, 1, n_obs)
                    .expand(-1, n_sigma, -1)
                    .reshape(g_count * n_sigma, n_obs)
                )
                log_likes, _, _, _ = self._component_gaussian_terms(
                    residuals_flat,
                    covs.reshape(g_count * n_sigma, n_obs, n_obs),
                )
                return log_likes, False
            middle_logdet = 2.0 * torch.sum(torch.log(torch.diagonal(middle_chols, dim1=-2, dim2=-1)), dim=2)

            residual_grid = residuals.reshape(1, g_count, n_obs, 1).expand(n_sigma, -1, -1, -1)
            b_inv_r = torch.cholesky_solve(
                residual_grid.reshape(n_sigma * g_count, n_obs, 1),
                flat_chols,
            ).reshape(n_sigma, g_count, n_obs, 1)
            base_quadratic = torch.sum(residual_grid * b_inv_r, dim=(2, 3))
            v = torch.einsum("tgnr,tgnq->tgrq", u, b_inv_r)
            middle_solve = torch.cholesky_solve(
                v.reshape(n_sigma * g_count, rank, 1),
                middle_chols.reshape(n_sigma * g_count, rank, rank),
            ).reshape(n_sigma, g_count, rank, 1)
            correction_quadratic = torch.sum(v * middle_solve, dim=(2, 3))
            quadratic = base_quadratic + correction_quadratic
            logdet = base_logdet.reshape(n_sigma, 1) + middle_logdet
            log_likes = -0.5 * (self.n_field * math.log(2.0 * math.pi) + logdet + quadratic)
            return log_likes.transpose(0, 1).reshape(g_count * n_sigma), True

        log_like_columns: list[Tensor] = []
        residual_rhs = residuals.T.contiguous()
        if rank == 0:
            for t in range(n_sigma):
                alpha = torch.cholesky_solve(residual_rhs, base_chols[t]).T.reshape(g_count, n_obs, 1)
                quadratic = torch.sum(residuals.reshape(g_count, n_obs, 1) * alpha, dim=(1, 2))
                log_likes_t = -0.5 * (
                    self.n_field * math.log(2.0 * math.pi)
                    + base_logdet[t]
                    + quadratic
                )
                log_like_columns.append(log_likes_t)
            return torch.stack(log_like_columns, dim=1).reshape(g_count * n_sigma), True

        identity_rank = torch.eye(rank, dtype=self.dtype, device=self.device).reshape(1, rank, rank)
        residual_3d = residuals.reshape(g_count, n_obs, 1)
        for t in range(n_sigma):
            chol_t = base_chols[t]
            u_t = torch.sqrt(torch.clamp(sigma2_nodes[t], min=0.0)) * low_rank_factors
            rhs_u = u_t.permute(1, 0, 2).reshape(n_obs, g_count * rank).contiguous()
            b_inv_u = torch.cholesky_solve(rhs_u, chol_t).reshape(n_obs, g_count, rank).permute(1, 0, 2)
            middle = symmetrize(identity_rank - torch.einsum("gnr,gnq->grq", u_t, b_inv_u))
            try:
                middle_chols = torch.linalg.cholesky(middle)
            except RuntimeError:
                correction = torch.bmm(low_rank_factors, low_rank_factors.transpose(1, 2))
                k_perps = symmetrize(base_kernel.reshape(1, n_obs, n_obs) - correction)
                covs = symmetrize(
                    base_covariance.reshape(1, 1, n_obs, n_obs)
                    + sigma2_nodes.reshape(1, n_sigma, 1, 1) * k_perps.reshape(g_count, 1, n_obs, n_obs)
                )
                residuals_flat = (
                    residuals.reshape(g_count, 1, n_obs)
                    .expand(-1, n_sigma, -1)
                    .reshape(g_count * n_sigma, n_obs)
                )
                log_likes, _, _, _ = self._component_gaussian_terms(
                    residuals_flat,
                    covs.reshape(g_count * n_sigma, n_obs, n_obs),
                )
                return log_likes, False

            b_inv_r = torch.cholesky_solve(residual_rhs, chol_t).T.reshape(g_count, n_obs, 1)
            base_quadratic = torch.sum(residual_3d * b_inv_r, dim=(1, 2))
            v = torch.einsum("gnr,gnq->grq", u_t, b_inv_r)
            middle_solve = torch.cholesky_solve(v, middle_chols)
            correction_quadratic = torch.sum(v * middle_solve, dim=(1, 2))
            middle_logdet = 2.0 * torch.sum(torch.log(torch.diagonal(middle_chols, dim1=-2, dim2=-1)), dim=1)
            logdet = base_logdet[t] + middle_logdet
            quadratic = base_quadratic + correction_quadratic
            log_likes_t = -0.5 * (self.n_field * math.log(2.0 * math.pi) + logdet + quadratic)
            log_like_columns.append(log_likes_t)

        return torch.stack(log_like_columns, dim=1).reshape(g_count * n_sigma), True

    def _evaluate_theta(self, theta: Tensor, *, include_posterior_moments: bool = True) -> _ThetaEval:
        self._require_fit()
        assert self._sigma2_nodes is not None
        assert self._sigma2_log_weights is not None
        theta = self._as_theta_batch(theta)[0]
        eta_mean, eta_cov, jac_mean, jac_cov, value_jac_cov = self._geometry_posterior(theta)
        jac_samples, jac_pinv, jac_rank, qmc_rank, qmc_tail_fraction = self._jacobian_samples(jac_mean, jac_cov)
        eta_means, eta_cov_cond, _, _ = self._condition_values_on_jacobian(
            value_mean=eta_mean,
            value_cov=eta_cov,
            value_jac_cov=value_jac_cov,
            jac_mean=jac_mean,
            jac_cov=jac_cov,
            jacobian_samples=jac_samples,
            jac_pinv_override=jac_pinv,
            jac_rank_override=jac_rank,
        )
        use_low_rank_downdate = not include_posterior_moments
        downdate_used = torch.as_tensor(False, dtype=torch.bool, device=self.device)
        if use_low_rank_downdate:
            base_kernel_unit, low_rank_factors, ranks, condition, deficient = self._projected_observation_low_rank_batch(jac_samples)
            k_perps_unit = torch.empty((0, self.n_field, self.n_field), dtype=self.dtype, device=self.device)
        else:
            k_perps_unit, ranks, condition, deficient = self._projected_observation_covariance_batch(jac_samples)
            base_kernel_unit = torch.empty((self.n_field, self.n_field), dtype=self.dtype, device=self.device)
            low_rank_factors = torch.empty((0, self.n_field, self.dim_theta), dtype=self.dtype, device=self.device)

        n_geom = int(jac_samples.shape[0])
        n_sigma = int(self._sigma2_nodes.numel())
        residuals = self.y_field.reshape(1, self.n_field) - eta_means
        budget_sequence = self._adaptive_budget_sequence(n_geom=n_geom, n_sigma=n_sigma)
        selected_budget = budget_sequence[-1]
        selected_nodes = self._sigma2_nodes
        selected_log_weights = self._sigma2_log_weights
        selected_eta_means = eta_means
        selected_k_perps = k_perps_unit
        selected_component_log_likes = None
        selected_component_weights = None
        selected_component_sigma2 = None
        selected_chols = torch.empty((0, self.n_field, self.n_field), dtype=self.dtype, device=self.device)
        selected_alphas = torch.empty((0, self.n_field, 1), dtype=self.dtype, device=self.device)
        log_like = torch.full((), -torch.inf, dtype=self.dtype, device=self.device)
        previous_log_like: Optional[Tensor] = None
        pilot_delta = self.tangent_projection_pilot.get("selected_delta", math.nan)
        adaptive_loglik_delta = torch.as_tensor(float(pilot_delta), dtype=self.dtype, device=self.device)

        for g_count, s_count in budget_sequence:
            selected_budget = (g_count, s_count)
            selected_nodes, selected_log_weights = self._sigma2_rule(s_count)
            selected_eta_means = eta_means[:g_count]
            base_cov = symmetrize(self._observation_noise_matrix() + eta_cov_cond[: self.n_field, : self.n_field])
            residuals_slice = residuals[:g_count]
            if use_low_rank_downdate:
                component_log_likes, used_downdate = self._component_gaussian_terms_low_rank_downdate(
                    residuals=residuals_slice,
                    base_covariance=base_cov,
                    base_kernel=base_kernel_unit,
                    low_rank_factors=low_rank_factors[:g_count],
                    sigma2_nodes=selected_nodes,
                )
                downdate_used = torch.as_tensor(bool(used_downdate), dtype=torch.bool, device=self.device)
                chols = selected_chols
                alphas = selected_alphas
            else:
                selected_k_perps = k_perps_unit[:g_count]
                covs = symmetrize(
                    base_cov.reshape(1, 1, self.n_field, self.n_field)
                    + selected_nodes.reshape(1, s_count, 1, 1)
                    * selected_k_perps.reshape(g_count, 1, self.n_field, self.n_field)
                )
                covs_flat = covs.reshape(g_count * s_count, self.n_field, self.n_field)
                residuals_flat = (
                    residuals_slice.reshape(g_count, 1, self.n_field)
                    .expand(-1, s_count, -1)
                    .reshape(g_count * s_count, self.n_field)
                )
                component_log_likes, chols, alphas, _ = self._component_gaussian_terms(residuals_flat, covs_flat)
            log_geom_weights = torch.full((g_count, 1), -math.log(float(g_count)), dtype=self.dtype, device=self.device)
            log_weights_prior = (log_geom_weights + selected_log_weights.reshape(1, s_count)).reshape(-1)
            log_terms = component_log_likes + log_weights_prior
            current_log_like = torch.logsumexp(log_terms, dim=0)
            if previous_log_like is not None:
                adaptive_loglik_delta = torch.abs(current_log_like - previous_log_like)
                if self.adaptive_mixture and float(adaptive_loglik_delta.detach().cpu().item()) <= self.adaptive_loglik_tol:
                    log_like = current_log_like
                    selected_component_log_likes = component_log_likes
                    selected_component_weights = torch.exp(log_terms - log_like)
                    selected_component_sigma2 = selected_nodes.reshape(1, s_count).expand(g_count, -1).reshape(-1)
                    if not use_low_rank_downdate:
                        selected_chols = chols
                        selected_alphas = alphas
                    break
            previous_log_like = current_log_like
            log_like = current_log_like
            selected_component_log_likes = component_log_likes
            selected_component_weights = torch.exp(log_terms - log_like)
            selected_component_sigma2 = selected_nodes.reshape(1, s_count).expand(g_count, -1).reshape(-1)
            if not use_low_rank_downdate:
                selected_chols = chols
                selected_alphas = alphas

        assert selected_component_log_likes is not None
        assert selected_component_weights is not None
        assert selected_component_sigma2 is not None
        assert selected_chols is not None
        assert selected_alphas is not None
        n_geom = int(selected_budget[0])
        n_sigma = int(selected_budget[1])
        jac_samples = jac_samples[:n_geom]
        k_perps_unit = selected_k_perps
        eta_means = selected_eta_means
        residuals = residuals[:n_geom]
        ranks = ranks[:n_geom]
        condition = condition[:n_geom]
        deficient = deficient[:n_geom]
        component_log_likes = selected_component_log_likes
        component_weights = selected_component_weights
        component_sigma2 = selected_component_sigma2
        chols = selected_chols
        alphas = selected_alphas
        log_like_s_prefix_delta = torch.full((), torch.nan, dtype=self.dtype, device=self.device)
        if n_geom >= 2:
            half = max(1, n_geom // 2)
            like_grid = component_log_likes.reshape(n_geom, n_sigma)
            half_terms = like_grid[:half] - math.log(float(half)) + selected_log_weights.reshape(1, n_sigma)
            half_log_like = torch.logsumexp(half_terms.reshape(-1), dim=0)
            log_like_s_prefix_delta = torch.abs(log_like - half_log_like)

        if include_posterior_moments:
            k_unit_flat = k_perps_unit.reshape(n_geom, 1, self.n_field, self.n_field).expand(-1, n_sigma, -1, -1)
            k_delta = component_sigma2.reshape(-1, 1, 1) * k_unit_flat.reshape(n_geom * n_sigma, self.n_field, self.n_field)
            delta_means = torch.bmm(k_delta, alphas).squeeze(-1)
            delta_mean = torch.sum(component_weights.reshape(-1, 1) * delta_means, dim=0).reshape(-1, 1)
            solved_k = torch.cholesky_solve(k_delta.transpose(1, 2), chols)
            delta_covs = symmetrize(k_delta - torch.bmm(k_delta, solved_k))
            second = torch.sum(
                component_weights.reshape(-1, 1, 1) * (delta_covs + delta_means.unsqueeze(-1) * delta_means.unsqueeze(-2)),
                dim=0,
            )
            delta_cov_moment = symmetrize(second - delta_mean @ delta_mean.T)
        else:
            delta_mean = torch.empty((self.n_field, 1), dtype=self.dtype, device=self.device)
            delta_cov_moment = torch.empty((self.n_field, self.n_field), dtype=self.dtype, device=self.device)

        sigma2_mean = torch.sum(component_weights * component_sigma2)
        sigma2_second = torch.sum(component_weights * component_sigma2.square())
        sigma2_std = torch.sqrt(torch.clamp(sigma2_second - sigma2_mean.square(), min=0.0))
        if jac_samples.shape[0] > 1:
            centered = jac_samples.reshape(jac_samples.shape[0], -1) - jac_samples.reshape(jac_samples.shape[0], -1).mean(dim=0)
            tangent_mc_error = torch.sqrt(torch.mean(centered.square()) / float(jac_samples.shape[0]))
        else:
            tangent_mc_error = torch.zeros((), dtype=self.dtype, device=self.device)

        return _ThetaEval(
            theta=theta,
            eta_mean=eta_mean,
            eta_covariance=eta_cov_cond,
            residual=residuals.reshape(n_geom, self.n_field, 1),
            jacobian_samples=jac_samples,
            k_perps=k_perps_unit,
            cholesky=chols,
            component_log_likelihoods=component_log_likes,
            component_weights=component_weights,
            component_sigma2=component_sigma2,
            log_likelihood=log_like.reshape(()),
            tangent_ranks=ranks,
            condition_numbers=condition,
            rank_deficient=deficient,
            delta_mean=delta_mean,
            delta_covariance_moment=delta_cov_moment,
            sigma2_posterior_mean=sigma2_mean.reshape(()),
            sigma2_posterior_std=sigma2_std.reshape(()),
            tangent_projection_mc_error=tangent_mc_error.reshape(()),
            tangent_qmc_rank=qmc_rank.reshape(()),
            tangent_qmc_tail_fraction=qmc_tail_fraction.reshape(()),
            log_likelihood_s_prefix_delta=log_like_s_prefix_delta.reshape(()),
            adaptive_loglik_delta=adaptive_loglik_delta.reshape(()),
            adaptive_tangent_samples=torch.as_tensor(float(n_geom), dtype=self.dtype, device=self.device),
            adaptive_sigma2_points=torch.as_tensor(float(n_sigma), dtype=self.dtype, device=self.device),
            downdate_used=downdate_used.to(dtype=self.dtype).reshape(()),
        )

    def _theta_parallel_available(self) -> bool:
        return (
            torch.device(self.device).type == "cpu"
            and int(self.theta_eval_workers) > 1
            and not self._theta_parallel_disabled
        )

    def _prewarm_theta_parallel_caches(self) -> None:
        self._kernel_matrices()
        self._observation_noise_matrix()
        self._eye(self.n_field)
        n_sigma = int(self._sigma2_nodes.numel()) if self._sigma2_nodes is not None else int(self.sigma2_quadrature_points)
        for _, s_count in self._adaptive_budget_sequence(n_geom=1, n_sigma=n_sigma):
            self._sigma2_rule(s_count)

    def _evaluate_theta_log_likelihood(self, theta: Tensor) -> Tensor:
        return self._evaluate_theta(theta, include_posterior_moments=False).log_likelihood

    def _evaluate_unique_log_likelihoods_serial(self, unique_theta: Tensor) -> Tensor:
        return torch.stack([self._evaluate_theta_log_likelihood(row) for row in unique_theta])

    def _evaluate_unique_log_likelihoods(self, unique_theta: Tensor) -> Tensor:
        n_unique = int(unique_theta.shape[0])
        if n_unique == 0:
            return torch.empty((0,), dtype=self.dtype, device=self.device)
        if n_unique < self.theta_eval_min_batch or not self._theta_parallel_available():
            return self._evaluate_unique_log_likelihoods_serial(unique_theta)

        first_value = self._evaluate_theta_log_likelihood(unique_theta[0])
        if n_unique == 1:
            return first_value.reshape(1)

        self._prewarm_theta_parallel_caches()
        workers = min(int(self.theta_eval_workers), n_unique - 1)
        rows = [unique_theta[i].detach().clone() for i in range(1, n_unique)]
        try:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="rtkoh-theta") as pool:
                rest_values = list(pool.map(self._evaluate_theta_log_likelihood, rows))
        except Exception as exc:
            self._theta_parallel_disabled = True
            self._theta_parallel_failed_reason = f"{type(exc).__name__}: {exc}"
            rest_values = [self._evaluate_theta_log_likelihood(row) for row in unique_theta[1:]]
        return torch.stack([first_value, *rest_values])

    def observation_log_likelihood(self, theta: Tensor) -> Tensor:
        theta_batch = self._as_theta_batch(theta)
        if theta_batch.shape[0] <= 1:
            item = self._evaluate_theta(theta_batch[0], include_posterior_moments=False)
            return item.log_likelihood.reshape(1, 1)
        unique_theta, inverse = torch.unique(theta_batch, dim=0, return_inverse=True)
        unique_values = self._evaluate_unique_log_likelihoods(unique_theta)
        values = unique_values.index_select(0, inverse)
        return values.reshape(-1, 1)

    def log_target_factor(self, z: Tensor) -> Tensor:
        return self.observation_log_likelihood(z)

    def _pseudo_marginal_auxiliary_dim(self) -> int:
        self._require_fit()
        assert self.projection_points is not None
        return int(self.projection_points.shape[0]) * self.dim_theta

    def _sample_sigma2_prior(self, shape: tuple[int, ...]) -> Tensor:
        self._require_fit()
        assert self.sigma2_prior_beta is not None
        concentration = torch.as_tensor(
            float(self.sigma2_prior_alpha),
            dtype=self.dtype,
            device=self.device,
        )
        rate = self.sigma2_prior_beta.to(dtype=self.dtype, device=self.device)
        gamma = torch.distributions.Gamma(concentration, rate).sample(shape)
        return torch.reciprocal(gamma.to(dtype=self.dtype, device=self.device).clamp_min(1e-30))

    def _sigma2_latent_from_value(self, sigma2: Tensor) -> Tensor:
        self._require_fit()
        assert self.sigma2_prior_beta is not None
        from scipy import stats as scipy_stats

        sigma2_np = torch.as_tensor(sigma2, dtype=torch.float64, device="cpu").detach().numpy()
        sigma2_np = np.asarray(sigma2_np, dtype=np.float64)
        sigma2_np = np.clip(sigma2_np, 1e-30, np.inf)
        beta = float(self.sigma2_prior_beta.detach().cpu().item())
        u_np = scipy_stats.invgamma.cdf(sigma2_np, a=float(self.sigma2_prior_alpha), scale=beta)
        u_np = np.clip(u_np, 1e-12, 1.0 - 1e-12)
        latent_np = scipy_stats.norm.ppf(u_np)
        return torch.as_tensor(latent_np, dtype=self.dtype, device=self.device)

    def _sigma2_value_from_latent(self, latent: Tensor) -> Tensor:
        self._require_fit()
        assert self.sigma2_prior_beta is not None
        from scipy import stats as scipy_stats

        latent_np = torch.as_tensor(latent, dtype=torch.float64, device="cpu").detach().numpy()
        latent_np = np.asarray(latent_np, dtype=np.float64)
        u_np = scipy_stats.norm.cdf(latent_np)
        u_np = np.clip(u_np, 1e-12, 1.0 - 1e-12)
        beta = float(self.sigma2_prior_beta.detach().cpu().item())
        sigma2_np = scipy_stats.invgamma.ppf(u_np, a=float(self.sigma2_prior_alpha), scale=beta)
        sigma2_np = np.asarray(sigma2_np, dtype=np.float64)
        sigma2_np = np.clip(sigma2_np, 1e-30, np.inf)
        return torch.as_tensor(sigma2_np, dtype=self.dtype, device=self.device)

    def sample_pseudo_marginal_auxiliary(
        self,
        n_particles: int,
        *,
        n_likelihood_samples: int = 16,
    ) -> dict[str, Tensor]:
        """Sample auxiliary variables for an unbiased RTKOH likelihood estimate.

        ``geometry_standard_normal`` drives exact Gaussian draws from
        ``p(J | theta, D_sim)`` after the theta-dependent posterior factor is
        applied.  ``sigma2_standard_normal`` is a correlated latent base draw
        that is pushed through the inverse-gamma prior quantile map, so the
        induced ``sigma2`` samples still have the exact discrepancy-amplitude
        prior while remaining reversible under the auxiliary refresh kernel.
        """
        n_particles = int(n_particles)
        n_likelihood_samples = int(n_likelihood_samples)
        if n_particles <= 0:
            raise ValueError("n_particles must be positive")
        if n_likelihood_samples <= 0:
            raise ValueError("n_likelihood_samples must be positive")
        dim_aux = self._pseudo_marginal_auxiliary_dim()
        geometry = torch.randn(
            n_particles,
            n_likelihood_samples,
            dim_aux,
            dtype=self.dtype,
            device=self.device,
        )
        sigma2_standard_normal = torch.randn(
            n_particles,
            n_likelihood_samples,
            dtype=self.dtype,
            device=self.device,
        )
        sigma2 = self._sigma2_value_from_latent(sigma2_standard_normal)
        return {
            "geometry_standard_normal": geometry,
            "sigma2_standard_normal": sigma2_standard_normal,
            "sigma2": sigma2,
        }

    def propose_pseudo_marginal_auxiliary(
        self,
        auxiliary: dict[str, Tensor],
        *,
        correlation: float = 0.99,
    ) -> dict[str, Tensor]:
        """Refresh pseudo-marginal auxiliaries with a reversible kernel.

        The geometry seed uses a Crank-Nicolson kernel reversible with respect
        to the standard normal law.  The sigma2 latent seed is updated by the
        same Crank-Nicolson kernel in the standard-normal latent space and is
        then mapped back through the inverse-gamma prior quantile map.
        """
        if "geometry_standard_normal" not in auxiliary or "sigma2" not in auxiliary:
            raise KeyError("auxiliary must contain geometry_standard_normal and sigma2")
        geometry = torch.as_tensor(
            auxiliary["geometry_standard_normal"],
            dtype=self.dtype,
            device=self.device,
        )
        sigma2_latent_source = auxiliary.get("sigma2_standard_normal", None)
        if sigma2_latent_source is None:
            sigma2_latent = self._sigma2_latent_from_value(auxiliary["sigma2"])
        else:
            sigma2_latent = torch.as_tensor(
                sigma2_latent_source,
                dtype=self.dtype,
                device=self.device,
            )
        rho = min(max(float(correlation), 0.0), 0.999999)
        innovation = torch.randn_like(geometry)
        proposed_geometry = rho * geometry + math.sqrt(max(0.0, 1.0 - rho * rho)) * innovation
        sigma2_innovation = torch.randn_like(sigma2_latent)
        proposed_sigma2_latent = rho * sigma2_latent + math.sqrt(max(0.0, 1.0 - rho * rho)) * sigma2_innovation
        proposed_sigma2 = self._sigma2_value_from_latent(proposed_sigma2_latent)
        return {
            "geometry_standard_normal": proposed_geometry,
            "sigma2_standard_normal": proposed_sigma2_latent,
            "sigma2": proposed_sigma2,
        }

    def _pseudo_marginal_log_likelihood_one(
        self,
        theta: Tensor,
        geometry_standard_normal: Tensor,
        sigma2: Tensor,
    ) -> Tensor:
        self._require_fit()
        assert self.projection_points is not None
        theta = self._as_theta_batch(theta)[0]
        geometry_standard_normal = torch.as_tensor(
            geometry_standard_normal,
            dtype=self.dtype,
            device=self.device,
        )
        if geometry_standard_normal.ndim == 1:
            geometry_standard_normal = geometry_standard_normal.reshape(1, -1)
        if geometry_standard_normal.ndim != 2:
            raise ValueError("geometry_standard_normal must have shape [M, dim_aux]")
        n_likelihood_samples = int(geometry_standard_normal.shape[0])
        expected_dim = self._pseudo_marginal_auxiliary_dim()
        if int(geometry_standard_normal.shape[1]) != expected_dim:
            raise ValueError(
                "geometry_standard_normal dimension mismatch: "
                f"expected {expected_dim}, got {int(geometry_standard_normal.shape[1])}"
            )
        sigma2 = torch.as_tensor(sigma2, dtype=self.dtype, device=self.device).reshape(-1)
        if sigma2.numel() == 1 and n_likelihood_samples > 1:
            sigma2 = sigma2.expand(n_likelihood_samples)
        if int(sigma2.numel()) != n_likelihood_samples:
            raise ValueError("sigma2 must have one value per likelihood sample")

        eta_mean, eta_cov, jac_mean, jac_cov, value_jac_cov = self._geometry_posterior(theta)
        if self.include_emulator_gradient_uncertainty:
            jac_factor, jac_pinv, jac_rank = self._psd_factor_pinv_rank(jac_cov)
            samples_flat = jac_mean.reshape(1, -1) + geometry_standard_normal @ jac_factor.T
        else:
            jac_pinv = torch.zeros_like(jac_cov)
            jac_rank = torch.zeros((), dtype=self.dtype, device=self.device)
            samples_flat = jac_mean.reshape(1, -1).expand(n_likelihood_samples, -1)
        jacobian_samples = samples_flat.reshape(n_likelihood_samples, self.projection_points.shape[0], self.dim_theta)
        eta_means, eta_cov_cond, _, _ = self._condition_values_on_jacobian(
            value_mean=eta_mean,
            value_cov=eta_cov,
            value_jac_cov=value_jac_cov,
            jac_mean=jac_mean,
            jac_cov=jac_cov,
            jacobian_samples=jacobian_samples,
            jac_pinv_override=jac_pinv,
            jac_rank_override=jac_rank,
        )
        k_perps_unit, _, _, _ = self._projected_observation_covariance_batch(jacobian_samples)
        base_covariance = symmetrize(self._observation_noise_matrix() + eta_cov_cond)
        covariances = symmetrize(
            base_covariance.reshape(1, self.n_field, self.n_field)
            + sigma2.reshape(-1, 1, 1) * k_perps_unit
        )
        residuals = self.y_field.reshape(1, self.n_field) - eta_means
        component_log_likelihoods, _, _, _ = self._component_gaussian_terms(residuals, covariances)
        return torch.logsumexp(component_log_likelihoods, dim=0) - math.log(float(n_likelihood_samples))

    def pseudo_marginal_observation_log_likelihood(
        self,
        theta: Tensor,
        auxiliary: dict[str, Tensor],
    ) -> Tensor:
        """Return log of a positive unbiased likelihood estimator.

        The returned value is a log estimator, not the deterministic finite
        logsumexp quadrature used by ``observation_log_likelihood``.
        """
        theta_batch = self._as_theta_batch(theta)
        geometry = torch.as_tensor(
            auxiliary["geometry_standard_normal"],
            dtype=self.dtype,
            device=self.device,
        )
        sigma2 = torch.as_tensor(auxiliary["sigma2"], dtype=self.dtype, device=self.device)
        if theta_batch.shape[0] == 1 and geometry.ndim == 2:
            geometry = geometry.reshape(1, geometry.shape[0], geometry.shape[1])
        if theta_batch.shape[0] == 1 and sigma2.ndim == 1:
            sigma2 = sigma2.reshape(1, sigma2.shape[0])
        if geometry.ndim != 3:
            raise ValueError("geometry_standard_normal must have shape [N, M, dim_aux]")
        if sigma2.ndim != 2:
            raise ValueError("sigma2 must have shape [N, M]")
        if int(geometry.shape[0]) != int(theta_batch.shape[0]) or int(sigma2.shape[0]) != int(theta_batch.shape[0]):
            raise ValueError("auxiliary leading dimension must match theta batch size")
        values = [
            self._pseudo_marginal_log_likelihood_one(theta_batch[i], geometry[i], sigma2[i])
            for i in range(theta_batch.shape[0])
        ]
        return torch.stack(values).reshape(-1, 1)

    def pseudo_marginal_log_target_factor(
        self,
        z: Tensor,
        auxiliary: dict[str, Tensor],
    ) -> Tensor:
        return self.pseudo_marginal_observation_log_likelihood(z, auxiliary)

    def components(self, z: Tensor, *, include_delta: bool = True) -> dict[str, Tensor]:
        theta_batch = self._as_theta_batch(z)
        if theta_batch.shape[0] > 1:
            unique_theta, inverse = torch.unique(theta_batch, dim=0, return_inverse=True)
        else:
            unique_theta = theta_batch
            inverse = torch.zeros(1, dtype=torch.long, device=self.device)
        evals = [self._evaluate_theta(row, include_posterior_moments=include_delta) for row in unique_theta]

        def gather(values: list[Tensor]) -> Tensor:
            return torch.stack(values).index_select(0, inverse).reshape(theta_batch.shape[0], -1)

        log_like = gather([item.log_likelihood for item in evals])
        ranks = gather([torch.mean(item.tangent_ranks) for item in evals])
        rank_min = gather([torch.min(item.tangent_ranks) for item in evals])
        conds = gather([torch.mean(item.condition_numbers) for item in evals])
        deficient = gather([torch.mean(item.rank_deficient.to(dtype=self.dtype)) for item in evals])
        mc_error = gather([item.tangent_projection_mc_error for item in evals])
        qmc_rank = gather([item.tangent_qmc_rank for item in evals])
        qmc_tail = gather([item.tangent_qmc_tail_fraction for item in evals])
        s_prefix_delta = gather([item.log_likelihood_s_prefix_delta for item in evals])
        adaptive_loglik_delta = gather([item.adaptive_loglik_delta for item in evals])
        adaptive_tangent_samples = gather([item.adaptive_tangent_samples for item in evals])
        adaptive_sigma2_points = gather([item.adaptive_sigma2_points for item in evals])
        downdate_used = gather([item.downdate_used for item in evals])
        sigma2_mean = gather([item.sigma2_posterior_mean for item in evals])
        sigma2_std = gather([item.sigma2_posterior_std for item in evals])
        if include_delta:
            delta_mean = torch.stack([item.delta_mean.reshape(-1) for item in evals], dim=0).index_select(0, inverse)
        else:
            delta_mean = torch.empty((theta_batch.shape[0], self.n_field), dtype=self.dtype, device=self.device)
        base = self.log_base_prior(theta_batch)
        n = theta_batch.shape[0]
        assert self.lengthscale is not None
        assert self.outputscale is not None
        return {
            "theta": theta_batch,
            "lengthscale": self.lengthscale.reshape(1, -1).expand(n, -1),
            "outputscale": self.outputscale.reshape(1, 1).expand(n, -1),
            "sigma2_posterior_mean": sigma2_mean,
            "sigma2_posterior_std": sigma2_std,
            "delta_mean": delta_mean,
            "w": delta_mean,
            "observation_log_likelihood": log_like,
            "log_target_factor": log_like,
            "base_prior_log_prob": base,
            "log_posterior": base + log_like,
            "tangent_rank": ranks,
            "tangent_rank_min": rank_min,
            "geometry_condition_number": conds,
            "rank_deficient_fraction": deficient,
            "tangent_projection_mc_error": mc_error,
            "tangent_qmc_rank": qmc_rank,
            "tangent_qmc_tail_fraction": qmc_tail,
            "log_likelihood_s_prefix_delta": s_prefix_delta,
            "adaptive_loglik_delta": adaptive_loglik_delta,
            "adaptive_tangent_samples": adaptive_tangent_samples,
            "adaptive_sigma2_points": adaptive_sigma2_points,
            "low_rank_downdate_used": downdate_used,
            "geometry_component_count": adaptive_tangent_samples,
        }

    def physical_weights_from_state(self, z: Tensor) -> Tensor:
        theta_batch = self._as_theta_batch(z)
        return self.components(theta_batch)["delta_mean"]

    def _joint_geometry_posterior(
        self,
        theta: Tensor,
        X_target: Tensor,
        *,
        prediction_indices: Optional[Any] = None,
        prediction_matrix: Optional[Tensor] = None,
        target_use_full_field: bool = False,
        interpolation_method: str = "linear",
        allow_extrapolation: bool = False,
    ):
        assert self.projection_points is not None
        posterior, n_target = self.adapter.joint_geometry_posterior(
            theta.reshape(1, -1),
            X_target=X_target,
            jacobian_points=self.projection_points,
            target_observation_indices=prediction_indices,
            target_observation_matrix=prediction_matrix,
            target_use_full_field=target_use_full_field,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
            include_value_noise=False,
        )
        return posterior, n_target

    def predict_total_state_terms(
        self,
        X_target: Tensor,
        z: Tensor,
        *,
        prediction_indices: Optional[Any] = None,
        prediction_matrix: Optional[Tensor] = None,
        target_use_full_field: bool = False,
        interpolation_method: str = "linear",
        allow_extrapolation: bool = False,
    ) -> tuple[Tensor, Tensor]:
        self._require_fit()
        assert self._sigma2_nodes is not None
        assert self._sigma2_log_weights is not None
        theta = self._as_theta_batch(z)[0]
        X_target = as_2d_points(X_target, dtype=self.dtype, device=self.device)
        posterior, n_target = self._joint_geometry_posterior(
            theta,
            X_target,
            prediction_indices=prediction_indices,
            prediction_matrix=prediction_matrix,
            target_use_full_field=target_use_full_field,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        n_total = self.n_field + int(n_target)
        value_mean = as_column(posterior.value_mean, dtype=self.dtype, device=self.device)
        value_cov = symmetrize(posterior.value_covariance.to(dtype=self.dtype, device=self.device))
        value_jac_cov = posterior.value_jacobian_covariance.to(dtype=self.dtype, device=self.device)
        jac_mean = posterior.jacobian_mean.to(dtype=self.dtype, device=self.device)
        jac_cov = symmetrize(posterior.jacobian_covariance.to(dtype=self.dtype, device=self.device))

        assert self.projection_points is not None
        n_proj = int(self.projection_points.shape[0])
        if jac_mean.shape != (n_proj, self.dim_theta):
            raise RuntimeError(
                "joint geometry posterior Jacobian shape mismatch: "
                f"expected {(n_proj, self.dim_theta)}, got {tuple(jac_mean.shape)}"
            )
        if value_jac_cov.shape != (n_total, n_proj * self.dim_theta):
            raise RuntimeError("joint value-Jacobian covariance shape mismatch")
        if self.standardize_theta_geometry:
            scale = self.theta_scale.reshape(1, -1)
            jac_mean = jac_mean * scale
            scale_vec = scale.repeat(n_proj, 1).reshape(-1)
            jac_cov = jac_cov * torch.outer(scale_vec, scale_vec)
            value_jac_cov = value_jac_cov * scale_vec.reshape(1, -1)
        if not self.include_emulator_value_uncertainty:
            value_cov = torch.zeros_like(value_cov)
            value_jac_cov = torch.zeros_like(value_jac_cov)
        if not self.include_emulator_gradient_uncertainty:
            jac_cov = torch.zeros_like(jac_cov)
            value_jac_cov = torch.zeros_like(value_jac_cov)

        jac_samples, jac_pinv, jac_rank, _, _ = self._jacobian_samples(jac_mean, jac_cov)
        value_means, value_cov_cond, _, _ = self._condition_values_on_jacobian(
            value_mean=value_mean,
            value_cov=value_cov,
            value_jac_cov=value_jac_cov,
            jac_mean=jac_mean,
            jac_cov=jac_cov,
            jacobian_samples=jac_samples,
            jac_pinv_override=jac_pinv,
            jac_rank_override=jac_rank,
        )
        eta_mean_obs = value_means[:, : self.n_field]
        eta_mean_target = value_means[:, self.n_field : self.n_field + n_target]
        eta_cov_oo = value_cov_cond[: self.n_field, : self.n_field]
        eta_cov_to = value_cov_cond[self.n_field : self.n_field + n_target, : self.n_field]
        eta_cov_tt = value_cov_cond[self.n_field : self.n_field + n_target, self.n_field : self.n_field + n_target]

        all_points = torch.cat([self.X_field, X_target], dim=0)
        k_all_unit, _, _, _ = self._projected_covariance_batch(all_points, jac_samples)
        k_oo_unit = k_all_unit[:, : self.n_field, : self.n_field]
        k_to_unit = k_all_unit[:, self.n_field : self.n_field + n_target, : self.n_field]
        k_tt_unit = k_all_unit[:, self.n_field : self.n_field + n_target, self.n_field : self.n_field + n_target]

        n_geom = int(jac_samples.shape[0])
        n_sigma = int(self._sigma2_nodes.numel())
        obs_base = symmetrize(self._observation_noise_matrix() + eta_cov_oo)
        obs_covs = symmetrize(
            obs_base.reshape(1, 1, self.n_field, self.n_field)
            + self._sigma2_nodes.reshape(1, n_sigma, 1, 1)
            * k_oo_unit.reshape(n_geom, 1, self.n_field, self.n_field)
        )
        obs_covs_flat = obs_covs.reshape(n_geom * n_sigma, self.n_field, self.n_field)
        residuals = self.y_field.reshape(1, self.n_field) - eta_mean_obs
        residuals_flat = residuals.reshape(n_geom, 1, self.n_field).expand(-1, n_sigma, -1).reshape(n_geom * n_sigma, self.n_field)
        log_likes, chols, alphas, _ = self._component_gaussian_terms(residuals_flat, obs_covs_flat)
        log_geom_weights = torch.full((n_geom, 1), -math.log(float(n_geom)), dtype=self.dtype, device=self.device)
        log_terms = log_likes + (log_geom_weights + self._sigma2_log_weights.reshape(1, n_sigma)).reshape(-1)
        weights = torch.exp(log_terms - torch.logsumexp(log_terms, dim=0))

        sigma2 = self._sigma2_nodes.reshape(1, n_sigma, 1, 1)
        cross = eta_cov_to.reshape(1, 1, n_target, self.n_field) + sigma2 * k_to_unit.reshape(n_geom, 1, n_target, self.n_field)
        target_prior = symmetrize(
            eta_cov_tt.reshape(1, 1, n_target, n_target) + sigma2 * k_tt_unit.reshape(n_geom, 1, n_target, n_target)
        )
        cross_flat = cross.reshape(n_geom * n_sigma, n_target, self.n_field)
        target_prior_flat = target_prior.reshape(n_geom * n_sigma, n_target, n_target)
        eta_target_flat = eta_mean_target.reshape(n_geom, 1, n_target, 1).expand(-1, n_sigma, -1, -1).reshape(n_geom * n_sigma, n_target, 1)
        means = eta_target_flat + torch.bmm(cross_flat, alphas)
        solved = torch.cholesky_solve(cross_flat.transpose(1, 2), chols)
        covs = symmetrize(target_prior_flat - torch.bmm(cross_flat, solved))
        variances = torch.diagonal(covs, dim1=-2, dim2=-1).clamp_min(0.0).reshape(-1, n_target, 1)
        total_mean = torch.sum(weights.reshape(-1, 1, 1) * means, dim=0)
        second = torch.sum(weights.reshape(-1, 1, 1) * (variances + means.square()), dim=0)
        total_var = torch.clamp(second - total_mean.square(), min=0.0)
        return total_mean, total_var

    def posterior_discrepancy_mixture(self, X_new: Tensor, theta: Tensor) -> dict[str, Tensor]:
        """Return Gaussian mixture terms for p(delta(X_new) | y, theta)."""
        self._require_fit()
        assert self._sigma2_nodes is not None
        assert self._sigma2_log_weights is not None
        theta = self._as_theta_batch(theta)[0]
        X_new = as_2d_points(X_new, dtype=self.dtype, device=self.device)

        eta_mean, eta_cov, jac_mean, jac_cov, value_jac_cov = self._geometry_posterior(theta)
        jac_samples, jac_pinv, jac_rank, _, _ = self._jacobian_samples(jac_mean, jac_cov)
        eta_means, eta_cov_cond, _, _ = self._condition_values_on_jacobian(
            value_mean=eta_mean,
            value_cov=eta_cov,
            value_jac_cov=value_jac_cov,
            jac_mean=jac_mean,
            jac_cov=jac_cov,
            jacobian_samples=jac_samples,
            jac_pinv_override=jac_pinv,
            jac_rank_override=jac_rank,
        )

        n_new = int(X_new.shape[0])
        n_geom = int(jac_samples.shape[0])
        n_sigma = int(self._sigma2_nodes.numel())
        all_points = torch.cat([self.X_field, X_new], dim=0)
        k_all_unit, _, _, _ = self._projected_covariance_batch(all_points, jac_samples)
        k_oo_unit = k_all_unit[:, : self.n_field, : self.n_field]
        k_no_unit = k_all_unit[:, self.n_field : self.n_field + n_new, : self.n_field]
        k_nn_unit = k_all_unit[:, self.n_field : self.n_field + n_new, self.n_field : self.n_field + n_new]

        obs_base = symmetrize(self._observation_noise_matrix() + eta_cov_cond)
        sigma2 = self._sigma2_nodes.reshape(1, n_sigma, 1, 1)
        obs_covs = symmetrize(
            obs_base.reshape(1, 1, self.n_field, self.n_field)
            + sigma2 * k_oo_unit.reshape(n_geom, 1, self.n_field, self.n_field)
        )
        obs_covs_flat = obs_covs.reshape(n_geom * n_sigma, self.n_field, self.n_field)
        residuals = self.y_field.reshape(1, self.n_field) - eta_means
        residuals_flat = residuals.reshape(n_geom, 1, self.n_field).expand(-1, n_sigma, -1).reshape(n_geom * n_sigma, self.n_field)
        log_likes, chols, alphas, _ = self._component_gaussian_terms(residuals_flat, obs_covs_flat)

        log_geom_weights = torch.full((n_geom, 1), -math.log(float(n_geom)), dtype=self.dtype, device=self.device)
        log_terms = log_likes + (log_geom_weights + self._sigma2_log_weights.reshape(1, n_sigma)).reshape(-1)
        weights = torch.exp(log_terms - torch.logsumexp(log_terms, dim=0))

        cross = sigma2 * k_no_unit.reshape(n_geom, 1, n_new, self.n_field)
        prior = sigma2 * k_nn_unit.reshape(n_geom, 1, n_new, n_new)
        cross_flat = cross.reshape(n_geom * n_sigma, n_new, self.n_field)
        prior_flat = prior.reshape(n_geom * n_sigma, n_new, n_new)
        means = torch.bmm(cross_flat, alphas)
        solved = torch.cholesky_solve(cross_flat.transpose(1, 2), chols)
        covs = symmetrize(prior_flat - torch.bmm(cross_flat, solved))
        return {
            "weights": weights,
            "means": means,
            "covariances": covs,
            "sigma2": self._sigma2_nodes.reshape(1, n_sigma).expand(n_geom, -1).reshape(-1),
            "geometry_index": torch.arange(n_geom, dtype=torch.long, device=self.device).reshape(n_geom, 1).expand(-1, n_sigma).reshape(-1),
            "sigma2_index": torch.arange(n_sigma, dtype=torch.long, device=self.device).reshape(1, n_sigma).expand(n_geom, -1).reshape(-1),
        }

    def posterior_discrepancy(self, X_new: Tensor, theta: Tensor) -> ConditionalGaussian:
        """Return moment-matched p(delta(X_new) | y, theta) under the RTKOH mixture prior."""
        mixture = self.posterior_discrepancy_mixture(X_new, theta)
        weights = mixture["weights"]
        means = mixture["means"]
        covs = mixture["covariances"]

        mean = torch.sum(weights.reshape(-1, 1, 1) * means, dim=0)
        second = torch.sum(weights.reshape(-1, 1, 1) * (covs + means @ means.transpose(1, 2)), dim=0)
        covariance = symmetrize(second - mean @ mean.T)
        return ConditionalGaussian(mean=mean, covariance=covariance)

    def predict_total_state_terms_batch(
        self,
        X_target: Tensor,
        z: Tensor,
        *,
        prediction_indices: Optional[Any] = None,
        prediction_matrix: Optional[Tensor] = None,
        target_use_full_field: bool = False,
        interpolation_method: str = "linear",
        allow_extrapolation: bool = False,
    ) -> tuple[Tensor, Tensor]:
        theta_batch = self._as_theta_batch(z)
        if theta_batch.shape[0] > 1:
            unique_theta, inverse = torch.unique(theta_batch, dim=0, return_inverse=True)
        else:
            unique_theta = theta_batch
            inverse = torch.zeros(1, dtype=torch.long, device=self.device)
        means = []
        variances = []
        for row in unique_theta:
            mean, var = self.predict_total_state_terms(
                X_target,
                row,
                prediction_indices=prediction_indices,
                prediction_matrix=prediction_matrix,
                target_use_full_field=target_use_full_field,
                interpolation_method=interpolation_method,
                allow_extrapolation=allow_extrapolation,
            )
            means.append(mean)
            variances.append(var)
        mean_stack = torch.stack(means, dim=0).index_select(0, inverse)
        var_stack = torch.stack(variances, dim=0).index_select(0, inverse)
        return mean_stack, var_stack

    def update_geometry_from_posterior(
        self,
        samples: Tensor,
        *,
        max_samples: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> dict[str, object]:
        del seed
        theta = self._as_theta_batch(samples)
        if max_samples is not None and theta.shape[0] > int(max_samples):
            idx = torch.linspace(0, theta.shape[0] - 1, steps=int(max_samples), device=self.device).round().to(torch.long)
            theta = theta.index_select(0, idx)
        comps = self.components(theta, include_delta=False)
        return {
            "geometry_mode": self.geometry_mode_label,
            "geometry_theory": self.geometry_theory_label,
            "orthogonality": "conditional hard OGP under T_theta ~ Pi_theta",
            "outer_state": "theta_only",
            "random_geometry_marginalized": True,
            "geometry_component_count_mean": float(torch.mean(comps["adaptive_tangent_samples"]).detach().cpu().item()),
            "sigma2_quadrature_points": int(self.sigma2_quadrature_points),
            "adaptive_mixture": bool(self.adaptive_mixture),
            "adaptive_loglik_tol": float(self.adaptive_loglik_tol),
            "sigma2_prior_alpha": float(self.sigma2_prior_alpha),
            "sigma2_prior_beta": float(self.sigma2_prior_beta.detach().cpu().item()) if self.sigma2_prior_beta is not None else None,
            "projection_measure": "fixed empirical measure on projection_points",
            "input_standardization": bool(self.standardize_discrepancy_inputs),
            "input_offset": self.input_offset.detach().cpu().numpy() if self.input_offset is not None else None,
            "input_scale": self.input_scale.detach().cpu().numpy() if self.input_scale is not None else None,
            "projection_coverage": self._projection_coverage(),
            "geometry_component_rule": (
                "fit_stage_pilot_selected_global_paired_gaussian_cubature"
                if self.adaptive_mixture
                else "fixed_tangent_projection_samples"
            ),
            "tangent_projection_samples": int(self.tangent_projection_samples),
            "tangent_integration_rule": self.tangent_integration_rule,
            "projection_points": int(self.weight_dim),
            "sample_count": int(theta.shape[0]),
            "mean_tangent_rank": float(torch.mean(comps["tangent_rank"]).detach().cpu().item()),
            "mean_tangent_projection_mc_error": float(torch.mean(comps["tangent_projection_mc_error"]).detach().cpu().item()),
            "mean_tangent_qmc_rank": float(torch.mean(comps["tangent_qmc_rank"]).detach().cpu().item()),
            "mean_tangent_qmc_tail_fraction": float(torch.mean(comps["tangent_qmc_tail_fraction"]).detach().cpu().item()),
            "mean_log_likelihood_s_prefix_delta": float(torch.nanmean(comps["log_likelihood_s_prefix_delta"]).detach().cpu().item()),
            "mean_adaptive_loglik_delta": float(torch.nanmean(comps["adaptive_loglik_delta"]).detach().cpu().item()),
            "mean_adaptive_tangent_samples": float(torch.mean(comps["adaptive_tangent_samples"]).detach().cpu().item()),
            "mean_adaptive_sigma2_points": float(torch.mean(comps["adaptive_sigma2_points"]).detach().cpu().item()),
            "mean_low_rank_downdate_used": float(torch.mean(comps["low_rank_downdate_used"]).detach().cpu().item()),
            "tangent_projection_pilot": dict(self.tangent_projection_pilot),
            "theta_eval_workers": int(self.theta_eval_workers),
            "theta_eval_min_batch": int(self.theta_eval_min_batch),
            "theta_eval_parallel_enabled": bool(self._theta_parallel_available()),
            "theta_eval_parallel_failed_reason": self._theta_parallel_failed_reason,
        }

    def hyperparameters(self) -> dict[str, object]:
        self._require_fit()
        assert self.lengthscale is not None
        assert self.outputscale is not None
        return {
            "model": "RTKOH",
            "geometry_mode": self.geometry_mode_label,
            "geometry_theory": self.geometry_theory_label,
            "kernel": self.kernel_config.kernel,
            "matern_nu": float(self.kernel_config.matern_nu),
            "ard": bool(self.ard),
            "lengthscale": self.lengthscale.detach().cpu().numpy(),
            "lengthscale_coordinate_system": "unit_box" if self.standardize_discrepancy_inputs else "physical",
            "default_discrepancy_lengthscale": float(self.default_discrepancy_lengthscale),
            "input_standardization": {
                "enabled": bool(self.standardize_discrepancy_inputs),
                "offset": self.input_offset.detach().cpu().numpy() if self.input_offset is not None else None,
                "scale": self.input_scale.detach().cpu().numpy() if self.input_scale is not None else None,
            },
            "projection_coverage": self._projection_coverage(),
            "geometry_component_rule": (
                "fit_stage_pilot_selected_global_paired_gaussian_cubature"
                if self.adaptive_mixture
                else "fixed_tangent_projection_samples"
            ),
            "tangent_projection_samples": int(self.tangent_projection_samples),
            "tangent_integration_rule": self.tangent_integration_rule,
            "outputscale": float(self.outputscale.detach().cpu().item()),
            "outputscale_semantics": "inverse-gamma prior mean for sigma_delta2",
            "outputscale_estimated": bool(self.outputscale_estimated),
            "sigma2_prior_alpha": float(self.sigma2_prior_alpha),
            "sigma2_prior_beta": float(self.sigma2_prior_beta.detach().cpu().item()) if self.sigma2_prior_beta is not None else None,
            "sigma2_quadrature_points": int(self.sigma2_quadrature_points),
            "adaptive_mixture": bool(self.adaptive_mixture),
            "adaptive_loglik_tol": float(self.adaptive_loglik_tol),
            "tangent_projection_pilot": dict(self.tangent_projection_pilot),
            "obs_noise_var": float(self.obs_noise_var),
            "discrepancy_anchor_points": (
                0 if self.discrepancy_anchor_points is None else int(self.discrepancy_anchor_points.shape[0])
            ),
            "discrepancy_anchor_nugget": float(self.discrepancy_anchor_nugget),
            "projection_points": int(self.weight_dim),
            "include_emulator_value_uncertainty": bool(self.include_emulator_value_uncertainty),
            "include_emulator_gradient_uncertainty": bool(self.include_emulator_gradient_uncertainty),
            "likelihood_acceleration": "low_rank_downdate_for_theta_likelihood",
            "theta_eval_workers": int(self.theta_eval_workers),
            "theta_eval_worker_setting": self.theta_eval_worker_setting,
            "theta_eval_min_batch": int(self.theta_eval_min_batch),
            "theta_eval_parallel_enabled": bool(self._theta_parallel_available()),
            "theta_eval_parallel_failed_reason": self._theta_parallel_failed_reason,
        }

    def method_report(self) -> dict[str, object]:
        return {
            "method": "RTKOH",
            "definition": "stochastic_identifiability_constraint",
            "prior": "mixture_of_conditional_hard_orthogonal_GPs",
            "outer_inference_target": "p(theta | y)",
            "pathwise_or_slice_mixture": False,
            "geometry_marginalization": "finite_mixture_over_random_tangent_spaces",
            "geometry_component_rule": (
                "fit_stage_pilot_selected_global_paired_gaussian_cubature"
                if self.adaptive_mixture
                else "fixed_tangent_projection_samples"
            ),
            "tangent_projection_samples": int(self.tangent_projection_samples),
            "adaptive_mixture": bool(self.adaptive_mixture),
            "tangent_integration_rule": self.tangent_integration_rule,
            "tangent_projection_pilot": dict(self.tangent_projection_pilot),
            "outputscale_estimated": bool(self.outputscale_estimated),
            "likelihood_acceleration": "shared_base_cholesky_plus_low_rank_downdate",
            "theta_eval_parallel": "cpu_threaded_unique_theta" if self._theta_parallel_available() else "serial",
            "theta_eval_workers": int(self.theta_eval_workers),
        }

    def get_state(self, theta: Tensor) -> RTKOHState:
        item = self._evaluate_theta(
            torch.as_tensor(theta, dtype=self.dtype, device=self.device).reshape(-1),
            include_posterior_moments=False,
        )
        return RTKOHState(
            theta=item.theta.detach().clone(),
            log_likelihood=float(item.log_likelihood.detach().cpu().item()),
            tangent_rank_mean=float(torch.mean(item.tangent_ranks).detach().cpu().item()),
            tangent_rank_min=float(torch.min(item.tangent_ranks).detach().cpu().item()),
            geometry_condition_number_mean=float(torch.mean(item.condition_numbers).detach().cpu().item()),
            sigma2_posterior_mean=float(item.sigma2_posterior_mean.detach().cpu().item()),
            sigma2_posterior_std=float(item.sigma2_posterior_std.detach().cpu().item()),
            tangent_projection_mc_error=float(item.tangent_projection_mc_error.detach().cpu().item()),
            tangent_qmc_rank=float(item.tangent_qmc_rank.detach().cpu().item()),
            tangent_qmc_tail_fraction=float(item.tangent_qmc_tail_fraction.detach().cpu().item()),
            log_likelihood_s_prefix_delta=float(item.log_likelihood_s_prefix_delta.detach().cpu().item()),
            adaptive_loglik_delta=float(item.adaptive_loglik_delta.detach().cpu().item()),
            adaptive_tangent_samples=float(item.adaptive_tangent_samples.detach().cpu().item()),
            adaptive_sigma2_points=float(item.adaptive_sigma2_points.detach().cpu().item()),
        )
