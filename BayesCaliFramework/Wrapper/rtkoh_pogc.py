# -*- coding: utf-8 -*-
"""POGC-RTKOH wrapper.

This wrapper is intentionally separate from finite-mixture RTKOH.  POGC uses a
single Gaussian closure covariance for the random tangent law and samples the
discrepancy amplitude as part of the outer posterior:

    state = [theta, log(sigma_delta^2)].
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
import torch

from BayesCaliFramework.Discrepancy import RTKOHGaussianClosureDiscrepancy
from BayesCaliFramework.Discrepancy.gp_kernel import as_2d_points
from BayesCaliFramework.Inference import (
    PriorConfig,
    RTKOHPOGCCalibrator,
    RTKOHPOGCLikelihood,
    RTKOHPOGCParameterPrior,
    SimulatorObservationAdapter,
    ThetaPrior,
)
from BayesCaliFramework.Simulator.gp_training import FieldEmulator, ScalarEmulator

Tensor = torch.Tensor


@dataclass
class _POGCPredictionTarget:
    X: Tensor
    observation_indices: Optional[Tensor] = None
    observation_matrix: Optional[Tensor] = None
    use_full_field: bool = False


class RTKOHPOGC:
    """Probabilistic orthogonal Gaussian-closure RTKOH."""

    def __init__(
        self,
        *,
        emulator: ScalarEmulator | FieldEmulator,
        theta_prior: ThetaPrior | Sequence[PriorConfig] | Sequence[tuple[float, float]],
        y_field: Tensor,
        X_obs: Optional[Tensor] = None,
        H_obs: Optional[Tensor] = None,
        X_field: Optional[Tensor] = None,
        obs_noise_var: float = 0.01,
        observation_indices: Optional[Sequence[int] | Tensor] = None,
        observation_matrix: Optional[Tensor] = None,
        discrepancy_kernel: str = "rbf",
        discrepancy_matern_nu: float = 2.5,
        discrepancy_ard: bool = True,
        standardize_discrepancy_inputs: bool = True,
        default_discrepancy_lengthscale: float = 0.5,
        standardize_theta_geometry: bool = True,
        tangent_integration_rule: str = "paired_cubature",
        geometry_closure: str = "auto",
        geometry_active_rank: Optional[int] = None,
        adaptive_mixture: bool = True,
        adaptive_loglik_tol: float = 0.1,
        theta_eval_workers: int | str | None = "auto",
        theta_eval_min_batch: int = 4,
        discrepancy_anchor_points: Optional[Tensor] = None,
        discrepancy_anchor_nugget: float = 1e-6,
        sigma_delta2_bounds: Optional[tuple[float, float]] = None,
        scale_prior: str = "pc",
        scale_prior_pilot_samples: int = 128,
        scale_prior_elite_fraction: float = 0.2,
        scale_prior_geometry_samples: int = 16,
        scale_prior_tail_probability: float = 0.1,
        scale_prior_tail_scale: float = 1.0,
    ) -> None:
        self.emulator = emulator
        self.device = emulator.device
        self.dtype = emulator.dtype
        self.theta_prior = self._build_prior(theta_prior)
        self.y_field = torch.as_tensor(y_field, dtype=self.dtype, device=self.device)
        if self.y_field.ndim == 1:
            self.y_field = self.y_field.unsqueeze(-1)

        if X_obs is None and X_field is not None:
            X_obs = X_field
        if H_obs is None and observation_matrix is not None:
            H_obs = observation_matrix
        if X_obs is None:
            raise ValueError("POGC-RTKOH requires physical observation coordinates X_obs")

        self.X_obs = torch.as_tensor(X_obs, dtype=self.dtype, device=self.device)
        if self.X_obs.ndim == 1:
            self.X_obs = self.X_obs.reshape(-1, 1)
        self.X_field = self.X_obs
        self.H_obs = None if H_obs is None else torch.as_tensor(H_obs, dtype=self.dtype, device=self.device)
        self.observation_matrix = self.H_obs
        self.obs_noise_var = float(obs_noise_var)
        self.observation_indices = observation_indices
        self.discrepancy_kernel = discrepancy_kernel
        self.discrepancy_matern_nu = float(discrepancy_matern_nu)
        self.discrepancy_ard = bool(discrepancy_ard)
        self.standardize_discrepancy_inputs = bool(standardize_discrepancy_inputs)
        self.default_discrepancy_lengthscale = float(default_discrepancy_lengthscale)
        self.standardize_theta_geometry = bool(standardize_theta_geometry)
        self.tangent_integration_rule = str(tangent_integration_rule)
        self.geometry_closure = str(geometry_closure)
        self.geometry_active_rank = None if geometry_active_rank is None else max(1, int(geometry_active_rank))
        self.adaptive_mixture = bool(adaptive_mixture)
        self.adaptive_loglik_tol = float(adaptive_loglik_tol)
        self.theta_eval_workers = theta_eval_workers
        self.theta_eval_min_batch = max(2, int(theta_eval_min_batch))
        self.discrepancy_anchor_points = (
            None
            if discrepancy_anchor_points is None
            else torch.as_tensor(discrepancy_anchor_points, dtype=self.dtype, device=self.device)
        )
        self.discrepancy_anchor_nugget = max(float(discrepancy_anchor_nugget), 0.0)
        self.sigma_delta2_bounds = sigma_delta2_bounds
        self.scale_prior = str(scale_prior)
        self.scale_prior_pilot_samples = max(8, int(scale_prior_pilot_samples))
        self.scale_prior_elite_fraction = float(scale_prior_elite_fraction)
        self.scale_prior_geometry_samples = max(1, int(scale_prior_geometry_samples))
        self.scale_prior_tail_probability = float(scale_prior_tail_probability)
        self.scale_prior_tail_scale = float(scale_prior_tail_scale)

        self.observation_adapter = SimulatorObservationAdapter(
            emulator=self.emulator,
            X_obs=self.X_obs,
            H_obs=self.H_obs,
            observation_indices=self.observation_indices,
        )
        self.X_obs = self.observation_adapter.X_obs
        self.X_field = self.X_obs
        self.H_obs = self.observation_adapter.H_obs
        self.observation_matrix = self.H_obs

        self.discrepancy: Optional[RTKOHGaussianClosureDiscrepancy] = None
        self.parameter_prior: Optional[RTKOHPOGCParameterPrior] = None
        self.likelihood: Optional[RTKOHPOGCLikelihood] = None
        self.calibrator: Optional[RTKOHPOGCCalibrator] = None
        self.is_fitted = False

    @staticmethod
    def _build_prior(
        theta_prior: ThetaPrior | Sequence[PriorConfig] | Sequence[tuple[float, float]],
    ) -> ThetaPrior:
        if isinstance(theta_prior, ThetaPrior):
            return theta_prior
        items = list(theta_prior)
        if len(items) == 0:
            raise ValueError("theta_prior cannot be empty")
        if isinstance(items[0], PriorConfig):
            return ThetaPrior(items)  # type: ignore[arg-type]
        return ThetaPrior.from_bounds(items)  # type: ignore[arg-type]

    def _resolve_sigma_delta2_bounds(self) -> tuple[float, float]:
        if self.sigma_delta2_bounds is not None:
            lower, upper = float(self.sigma_delta2_bounds[0]), float(self.sigma_delta2_bounds[1])
            if not (0.0 < lower < upper):
                raise ValueError("sigma_delta2_bounds must satisfy 0 < lower < upper")
            return lower, upper
        try:
            theta_mid = self.theta_prior.midpoint(dtype=self.dtype, device=self.device)
            eta_mid = self.observation_adapter.mean(theta_mid).reshape_as(self.y_field)
            residual = self.y_field - eta_mid
        except Exception:
            residual = self.y_field - torch.mean(self.y_field)
        scale = float(torch.var(residual.reshape(-1), unbiased=False).detach().cpu().item())
        scale = max(scale, float(self.obs_noise_var), 1e-6)
        return max(scale * 1e-6, 1e-12), max(scale * 1e6, 1e-6)

    def _observation_mean_batch(self, theta_samples: Tensor) -> Tensor:
        if hasattr(self.observation_adapter, "mean_batch"):
            values = self.observation_adapter.mean_batch(theta_samples)
            return torch.as_tensor(values, dtype=self.dtype, device=self.device).reshape(theta_samples.shape[0], -1)
        rows = [self.observation_adapter.mean(theta).reshape(-1) for theta in theta_samples]
        return torch.stack(rows, dim=0)

    def _estimate_sigma_delta2_prior_scale(self, *, seed: Optional[int] = None) -> dict[str, float]:
        if self.discrepancy is None:
            raise RuntimeError("discrepancy must be initialized before estimating scale prior")
        if seed is not None:
            torch.manual_seed(int(seed) + 37)
        n_pilot = int(self.scale_prior_pilot_samples)
        theta_samples = self.theta_prior.sample_torch(n_pilot, dtype=self.dtype, device=self.device)
        eta = self._observation_mean_batch(theta_samples)
        residual = self.y_field.reshape(1, -1) - eta
        mse = torch.mean(residual.square(), dim=1)
        elite_count = max(1, min(n_pilot, int(round(n_pilot * self.scale_prior_elite_fraction))))
        elite_idx = torch.argsort(mse)[:elite_count]
        elite_mse = mse.index_select(0, elite_idx)
        noise_var = torch.as_tensor(float(self.obs_noise_var), dtype=self.dtype, device=self.device)
        ref_var = torch.median(elite_mse) - noise_var
        ref_var = torch.clamp(ref_var, min=max(1e-12, 0.25 * float(self.obs_noise_var)))

        geom_idx = elite_idx[: min(elite_count, int(self.scale_prior_geometry_samples))]
        kappa_values: list[Tensor] = []
        for theta in theta_samples.index_select(0, geom_idx):
            _, _, jac_mean, jac_cov, _ = self.discrepancy._geometry_posterior(theta)
            jac_samples, tail_cov, _, _, _, _ = self.discrepancy._jacobian_active_tail_nodes(jac_mean, jac_cov)
            kbar_unit, _, _, _, _ = self.discrepancy._probabilistic_projected_observation_covariance(
                jac_samples,
                tail_covariance=tail_cov,
            )
            kappa_values.append(torch.mean(torch.clamp(torch.diagonal(kbar_unit[0]), min=0.0)))
        if kappa_values:
            kappa_ref = torch.median(torch.stack(kappa_values)).clamp_min(1e-12)
        else:
            kappa_ref = torch.ones((), dtype=self.dtype, device=self.device)
        return {
            "scale_reference_std": float(torch.sqrt(ref_var).detach().cpu().item()),
            "scale_kappa_ref": float(kappa_ref.detach().cpu().item()),
        }

    def _resolve_prediction_target(
        self,
        *,
        X_new: Optional[Tensor] = None,
        prediction_indices: Optional[Sequence[int] | Tensor] = None,
        prediction_matrix: Optional[Tensor] = None,
        interpolation_method: str = "linear",
        allow_extrapolation: bool = False,
    ) -> _POGCPredictionTarget:
        supplied_operator = sum(item is not None for item in (prediction_indices, prediction_matrix))
        if supplied_operator > 1:
            raise ValueError("prediction_indices and prediction_matrix cannot both be supplied")

        default_points = None if self.X_field is None else as_2d_points(self.X_field, dtype=self.dtype, device=self.device)
        if isinstance(self.emulator, ScalarEmulator):
            if prediction_indices is not None or prediction_matrix is not None:
                raise ValueError("ScalarEmulator predictions must be specified by X_new")
            if X_new is None:
                if default_points is None:
                    raise ValueError("ScalarEmulator prediction requires X_new or observed coordinates")
                return _POGCPredictionTarget(X=default_points)
            return _POGCPredictionTarget(X=as_2d_points(X_new, dtype=self.dtype, device=self.device))

        if prediction_indices is not None:
            indices = torch.as_tensor(prediction_indices, dtype=torch.long, device=self.device).reshape(-1)
            if self.emulator.field_points is not None:
                points = self.emulator.field_points.to(dtype=self.dtype, device=self.device).index_select(0, indices)
            elif default_points is not None and default_points.shape[0] == self.emulator.field_dim:
                points = default_points.index_select(0, indices)
            else:
                raise ValueError("prediction_indices require FieldEmulator.field_points or a full default grid")
            return _POGCPredictionTarget(X=points, observation_indices=indices)

        if prediction_matrix is not None:
            if X_new is None:
                raise ValueError("prediction_matrix requires matching X_new coordinates")
            matrix = torch.as_tensor(prediction_matrix, dtype=self.dtype, device=self.device)
            if matrix.ndim != 2 or matrix.shape[1] != self.emulator.field_dim:
                raise ValueError("prediction_matrix must have shape [n_pred, field_dim]")
            points = as_2d_points(X_new, dtype=self.dtype, device=self.device)
            if matrix.shape[0] != points.shape[0]:
                raise ValueError("prediction_matrix row count must match X_new")
            return _POGCPredictionTarget(X=points, observation_matrix=matrix)

        if X_new is not None:
            points = as_2d_points(X_new, dtype=self.dtype, device=self.device)
            matrix = self.emulator.build_interpolation_matrix(
                points,
                method=interpolation_method,  # type: ignore[arg-type]
                allow_extrapolation=allow_extrapolation,
            )
            return _POGCPredictionTarget(X=points, observation_matrix=matrix)

        if self.emulator.field_points is not None:
            return _POGCPredictionTarget(
                X=self.emulator.field_points.to(dtype=self.dtype, device=self.device),
                use_full_field=True,
            )
        if default_points is not None and default_points.shape[0] == self.emulator.field_dim:
            return _POGCPredictionTarget(X=default_points, use_full_field=True)
        raise ValueError("FieldEmulator prediction requires X_new, field_points, indices, or a matrix")

    def _select_posterior_states(self, n_samples: Optional[int]) -> Tensor:
        if self.calibrator is None:
            raise RuntimeError("call fit() before prediction")
        samples = self.calibrator.get_samples()
        if n_samples is not None and int(n_samples) < samples.shape[0]:
            indices = torch.randperm(samples.shape[0], device=samples.device)[: int(n_samples)]
            return samples.index_select(0, indices)
        return samples

    @staticmethod
    def _to_numpy(value: Tensor) -> np.ndarray:
        return value.detach().cpu().numpy()

    def _summarize_prediction_tensors(
        self,
        *,
        mean_samples: Tensor,
        residual_variance_samples: Tensor,
        discrepancy_variance_samples: Optional[Tensor] = None,
        emulator_variance_samples: Optional[Tensor] = None,
        emulator_variance_signed_samples: Optional[Tensor] = None,
        include_obs_noise: bool = False,
    ) -> dict[str, np.ndarray]:
        mean_samples = torch.as_tensor(mean_samples, dtype=torch.float64, device=self.device)
        residual_variance_samples = torch.as_tensor(residual_variance_samples, dtype=torch.float64, device=self.device)
        if mean_samples.ndim != 2:
            raise ValueError("mean_samples must have shape [n_samples, n_pred]")
        if residual_variance_samples.shape != mean_samples.shape:
            raise ValueError("residual_variance_samples shape must match mean_samples")
        if discrepancy_variance_samples is None:
            discrepancy_variance_samples = residual_variance_samples
        else:
            discrepancy_variance_samples = torch.as_tensor(
                discrepancy_variance_samples,
                dtype=torch.float64,
                device=self.device,
            )
            if discrepancy_variance_samples.shape != mean_samples.shape:
                raise ValueError("discrepancy_variance_samples shape must match mean_samples")
        if emulator_variance_samples is None:
            emulator_variance_samples = torch.zeros_like(residual_variance_samples)
        else:
            emulator_variance_samples = torch.as_tensor(
                emulator_variance_samples,
                dtype=torch.float64,
                device=self.device,
            )
            if emulator_variance_samples.shape != mean_samples.shape:
                raise ValueError("emulator_variance_samples shape must match mean_samples")
        if emulator_variance_signed_samples is None:
            emulator_variance_signed_samples = emulator_variance_samples
        else:
            emulator_variance_signed_samples = torch.as_tensor(
                emulator_variance_signed_samples,
                dtype=torch.float64,
                device=self.device,
            )
            if emulator_variance_signed_samples.shape != mean_samples.shape:
                raise ValueError("emulator_variance_signed_samples shape must match mean_samples")

        pred_mean = torch.mean(mean_samples, dim=0)
        var_parameter = torch.var(mean_samples, dim=0, unbiased=False)
        var_internal = torch.mean(torch.clamp(residual_variance_samples, min=0.0), dim=0)
        var_discrepancy = torch.mean(torch.clamp(discrepancy_variance_samples, min=0.0), dim=0)
        var_emulator = torch.mean(torch.clamp(emulator_variance_samples, min=0.0), dim=0)
        var_emulator_signed = torch.mean(emulator_variance_signed_samples, dim=0)
        var_internal_decomposed = torch.clamp(var_discrepancy + var_emulator, min=0.0)
        var_decomposition_residual = var_internal - var_internal_decomposed
        var_obs_noise = torch.full_like(var_parameter, float(self.obs_noise_var)) if include_obs_noise else torch.zeros_like(var_parameter)
        var_total = torch.clamp(var_parameter + var_internal + var_obs_noise, min=0.0)
        std_total = torch.sqrt(var_total)
        std_parameter = torch.sqrt(torch.clamp(var_parameter, min=0.0))
        std_internal = torch.sqrt(torch.clamp(var_internal, min=0.0))
        std_discrepancy = torch.sqrt(torch.clamp(var_discrepancy, min=0.0))
        std_emulator = torch.sqrt(torch.clamp(var_emulator, min=0.0))
        return {
            "mean": self._to_numpy(pred_mean),
            "var": self._to_numpy(var_total),
            "var_total": self._to_numpy(var_total),
            "var_parameter": self._to_numpy(torch.clamp(var_parameter, min=0.0)),
            "std_parameter": self._to_numpy(std_parameter),
            "var_state": self._to_numpy(torch.clamp(var_parameter, min=0.0)),
            "std_state": self._to_numpy(std_parameter),
            "var_theta": self._to_numpy(torch.clamp(var_parameter, min=0.0)),
            "std_theta": self._to_numpy(std_parameter),
            "var_internal": self._to_numpy(torch.clamp(var_internal, min=0.0)),
            "std_internal": self._to_numpy(std_internal),
            "var_conditional": self._to_numpy(torch.clamp(var_internal, min=0.0)),
            "std_conditional": self._to_numpy(std_internal),
            "var_pogc_conditional": self._to_numpy(torch.clamp(var_internal, min=0.0)),
            "std_pogc_conditional": self._to_numpy(std_internal),
            "var_internal_decomposed": self._to_numpy(var_internal_decomposed),
            "std_internal_decomposed": self._to_numpy(torch.sqrt(var_internal_decomposed)),
            "var_internal_decomposition_residual": self._to_numpy(var_decomposition_residual),
            "var_discrepancy": self._to_numpy(torch.clamp(var_discrepancy, min=0.0)),
            "std_discrepancy": self._to_numpy(std_discrepancy),
            "var_delta": self._to_numpy(torch.clamp(var_discrepancy, min=0.0)),
            "std_delta": self._to_numpy(std_discrepancy),
            "var_pogc_discrepancy": self._to_numpy(torch.clamp(var_discrepancy, min=0.0)),
            "std_pogc_discrepancy": self._to_numpy(std_discrepancy),
            "var_emulator": self._to_numpy(torch.clamp(var_emulator, min=0.0)),
            "std_emulator": self._to_numpy(std_emulator),
            "var_emulator_value": self._to_numpy(torch.clamp(var_emulator, min=0.0)),
            "std_emulator_value": self._to_numpy(std_emulator),
            "var_emulator_signed": self._to_numpy(var_emulator_signed),
            "var_obs_noise": self._to_numpy(var_obs_noise),
            "std": self._to_numpy(std_total),
            "std_total": self._to_numpy(std_total),
            "samples": self._to_numpy(mean_samples),
        }

    def fit_discrepancy(
        self,
        *,
        n_projection_points: Optional[int] = None,
        projection_points: Optional[Tensor] = None,
        projection_weights: Optional[Tensor] = None,
        discrepancy_lengthscale: Optional[Tensor | float] = None,
        include_emulator_value_uncertainty: bool = True,
        include_emulator_gradient_uncertainty: bool = True,
        adaptive_mixture: Optional[bool] = None,
        adaptive_loglik_tol: Optional[float] = None,
        theta_eval_workers: int | str | None = None,
        theta_eval_min_batch: Optional[int] = None,
        seed: Optional[int] = None,
        verbose: bool = True,
    ) -> RTKOHGaussianClosureDiscrepancy:
        self.discrepancy = RTKOHGaussianClosureDiscrepancy(
            observation_adapter=self.observation_adapter,
            y_field=self.y_field,
            theta_prior=self.theta_prior,
            projection_points=projection_points,
            projection_weights=projection_weights,
            kernel=self.discrepancy_kernel,
            matern_nu=self.discrepancy_matern_nu,
            ard=self.discrepancy_ard,
            standardize_discrepancy_inputs=self.standardize_discrepancy_inputs,
            default_discrepancy_lengthscale=self.default_discrepancy_lengthscale,
            standardize_theta_geometry=self.standardize_theta_geometry,
            tangent_integration_rule=self.tangent_integration_rule,
            geometry_closure=self.geometry_closure,
            geometry_active_rank=self.geometry_active_rank,
            adaptive_mixture=self.adaptive_mixture if adaptive_mixture is None else bool(adaptive_mixture),
            adaptive_loglik_tol=self.adaptive_loglik_tol if adaptive_loglik_tol is None else float(adaptive_loglik_tol),
            theta_eval_workers=self.theta_eval_workers if theta_eval_workers is None else theta_eval_workers,
            theta_eval_min_batch=self.theta_eval_min_batch if theta_eval_min_batch is None else int(theta_eval_min_batch),
            discrepancy_anchor_points=self.discrepancy_anchor_points,
            discrepancy_anchor_nugget=self.discrepancy_anchor_nugget,
        ).initialize_hierarchical(
            obs_noise_var=self.obs_noise_var,
            n_projection_points=n_projection_points,
            projection_points=projection_points,
            projection_weights=projection_weights,
            discrepancy_lengthscale=discrepancy_lengthscale,
            include_emulator_value_uncertainty=include_emulator_value_uncertainty,
            include_emulator_gradient_uncertainty=include_emulator_gradient_uncertainty,
            adaptive_mixture=adaptive_mixture,
            adaptive_loglik_tol=adaptive_loglik_tol,
            seed=seed,
            verbose=verbose,
        )
        return self.discrepancy

    def fit(
        self,
        *,
        n_projection_points: Optional[int] = None,
        projection_points: Optional[Tensor] = None,
        projection_weights: Optional[Tensor] = None,
        discrepancy_lengthscale: Optional[Tensor | float] = None,
        include_emulator_value_uncertainty: bool = True,
        include_emulator_gradient_uncertainty: bool = True,
        adaptive_mixture: Optional[bool] = None,
        adaptive_loglik_tol: Optional[float] = None,
        theta_eval_workers: int | str | None = None,
        theta_eval_min_batch: Optional[int] = None,
        n_particles: int = 500,
        n_mh_steps: int = 20,
        initial_beta: float = 0.2,
        target_cov: float = 1.0,
        adapt_beta: bool = True,
        mcmc_verbose: bool = False,
        seed: Optional[int] = None,
        verbose: bool = True,
        geometry_update_samples: Optional[int] = None,
        resampling_method: str = "systematic",
        proposal_type: str = "hybrid_mixture",
        mixture_max_components: Optional[int] = None,
        mixture_dirichlet_concentration: float = 1.0,
        mixture_em_steps: int = 12,
        mixture_min_component_ess: Optional[float] = None,
        mixture_covariance_shrinkage: float = 0.08,
        mixture_df: float = 7.0,
        mixture_defensive_weight: Optional[float] = None,
        mixture_local_scale: float = 0.35,
        mixture_independent_probability: float = 0.5,
        likelihood_batch_chunk_size: int = 32,
    ) -> "RTKOHPOGC":
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        self.fit_discrepancy(
            n_projection_points=n_projection_points,
            projection_points=projection_points,
            projection_weights=projection_weights,
            discrepancy_lengthscale=discrepancy_lengthscale,
            include_emulator_value_uncertainty=include_emulator_value_uncertainty,
            include_emulator_gradient_uncertainty=include_emulator_gradient_uncertainty,
            adaptive_mixture=adaptive_mixture,
            adaptive_loglik_tol=adaptive_loglik_tol,
            theta_eval_workers=theta_eval_workers,
            theta_eval_min_batch=theta_eval_min_batch,
            seed=seed,
            verbose=verbose,
        )
        assert self.discrepancy is not None
        self.parameter_prior = RTKOHPOGCParameterPrior(
            theta_prior=self.theta_prior,
            sigma_delta2_bounds=self._resolve_sigma_delta2_bounds(),
            scale_prior=self.scale_prior,
            **self._estimate_sigma_delta2_prior_scale(seed=seed),
            pc_tail_probability=self.scale_prior_tail_probability,
            pc_tail_scale=self.scale_prior_tail_scale,
            dtype=self.dtype,
            device=self.device,
        )
        self.likelihood = RTKOHPOGCLikelihood(
            discrepancy=self.discrepancy,
            parameter_prior=self.parameter_prior,
            batch_chunk_size=int(likelihood_batch_chunk_size),
        )
        self.calibrator = RTKOHPOGCCalibrator(
            likelihood=self.likelihood,
            parameter_prior=self.parameter_prior,
        )
        self.calibrator.run(
            n_particles=n_particles,
            n_mh_steps=n_mh_steps,
            initial_beta=initial_beta,
            target_cov=target_cov,
            adapt_beta=adapt_beta,
            verbose=mcmc_verbose,
            seed=None if seed is None else seed + 1000,
            proposal_type=proposal_type,
            resampling_method=resampling_method,
            mixture_max_components=mixture_max_components,
            mixture_dirichlet_concentration=mixture_dirichlet_concentration,
            mixture_em_steps=mixture_em_steps,
            mixture_min_component_ess=mixture_min_component_ess,
            mixture_covariance_shrinkage=mixture_covariance_shrinkage,
            mixture_df=mixture_df,
            mixture_defensive_weight=mixture_defensive_weight,
            mixture_local_scale=mixture_local_scale,
            mixture_independent_probability=mixture_independent_probability,
            geometry_update_samples=geometry_update_samples,
        )
        self.is_fitted = True
        return self

    def posterior_samples(self) -> np.ndarray:
        if not self.is_fitted or self.calibrator is None:
            raise RuntimeError("fit() must be called first")
        return self.calibrator.get_theta_samples_numpy()

    def posterior_state_samples(self) -> np.ndarray:
        if not self.is_fitted or self.calibrator is None:
            raise RuntimeError("fit() must be called first")
        return self.calibrator.get_samples().detach().cpu().numpy()

    def theta_samples(self) -> np.ndarray:
        return self.posterior_samples()

    def sigma_delta2_samples(self) -> np.ndarray:
        if not self.is_fitted or self.calibrator is None:
            raise RuntimeError("fit() must be called first")
        return self.calibrator.get_sigma_delta2_samples_numpy()

    def posterior_summary(self) -> dict[str, Any]:
        if not self.is_fitted or self.calibrator is None:
            raise RuntimeError("fit() must be called first")
        return dict(self.calibrator.summary_dict())

    def discrepancy_hyperparameters(self) -> Optional[dict[str, object]]:
        if self.discrepancy is None:
            return None
        result = self.discrepancy.hyperparameters()
        if self.calibrator is not None and self.parameter_prior is not None:
            sigma = self.calibrator.get_sigma_delta2_samples()
            result.update(
                {
                    "sigma_delta2_posterior_mean": float(torch.mean(sigma).detach().cpu().item()),
                    "sigma_delta2_posterior_median": float(torch.median(sigma).detach().cpu().item()),
                    "sigma_delta2_prior_lower": float(self.parameter_prior.sigma_delta2_bounds[0]),
                    "sigma_delta2_prior_upper": float(self.parameter_prior.sigma_delta2_bounds[1]),
                }
            )
            metadata = self.parameter_prior.sigma_delta2_prior.metadata()
            result["sigma_delta2_prior"] = metadata.prior
            result["sigma_delta2_prior_reference_std"] = metadata.reference_std
            result["sigma_delta2_prior_kappa_ref"] = metadata.kappa_ref
            result["sigma_delta2_prior_pc_tail_probability"] = metadata.pc_tail_probability
            result["sigma_delta2_prior_pc_tail_scale"] = metadata.pc_tail_scale
        return result

    def method_report(self) -> dict[str, object]:
        if self.discrepancy is None:
            raise RuntimeError("fit_discrepancy() must be called first")
        report = self.discrepancy.method_report()
        sigma_prior_name = None
        if self.parameter_prior is not None:
            sigma_prior_name = self.parameter_prior.sigma_delta2_prior.metadata().prior
        report.update(
            {
                "method": "POGC-RTKOH",
                "outer_inference_target": "p(theta, sigma_delta2 | y) under Gaussian closure",
                "outer_state": "[theta, log_sigma_delta2]",
                "amplitude_treatment": "hierarchical_sigma_delta2",
                "sigma_delta2_prior": sigma_prior_name,
            }
        )
        return report

    def predict_with_uncertainty(
        self,
        X_new: Optional[Tensor] = None,
        *,
        n_samples: Optional[int] = None,
        prediction_indices: Optional[Sequence[int] | Tensor] = None,
        prediction_matrix: Optional[Tensor] = None,
        include_obs_noise: bool = False,
        include_geometry_diagnostics: bool = False,
        interpolation_method: str = "linear",
        allow_extrapolation: bool = False,
    ) -> dict[str, np.ndarray]:
        if (
            not self.is_fitted
            or self.calibrator is None
            or self.parameter_prior is None
            or self.discrepancy is None
        ):
            raise RuntimeError("fit() must be called first")
        target = self._resolve_prediction_target(
            X_new=X_new,
            prediction_indices=prediction_indices,
            prediction_matrix=prediction_matrix,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        states = self._select_posterior_states(n_samples)
        mean_rows: list[Tensor] = []
        var_rows: list[Tensor] = []
        discrepancy_var_rows: list[Tensor] = []
        emulator_var_rows: list[Tensor] = []
        emulator_var_signed_rows: list[Tensor] = []
        geometry_rows: dict[str, list[Tensor]] = {}
        for state in states:
            unpacked = self.parameter_prior.unpack(state)
            mean_i, variance_terms_i = self.discrepancy.predict_total_state_terms_given_sigma2(
                target.X,
                unpacked.theta,
                unpacked.sigma_delta2,
                prediction_indices=target.observation_indices,
                prediction_matrix=target.observation_matrix,
                target_use_full_field=target.use_full_field,
                interpolation_method=interpolation_method,
                allow_extrapolation=allow_extrapolation,
                return_variance_decomposition=True,
            )
            if not isinstance(variance_terms_i, dict):
                raise RuntimeError("POGC prediction did not return variance decomposition")
            var_i = variance_terms_i["total"]
            mean_rows.append(mean_i.reshape(-1))
            var_rows.append(var_i.reshape(-1))
            discrepancy_var_rows.append(variance_terms_i["discrepancy"].reshape(-1))
            emulator_var_rows.append(variance_terms_i["emulator"].reshape(-1))
            emulator_var_signed_rows.append(variance_terms_i["emulator_signed"].reshape(-1))
            if include_geometry_diagnostics:
                diag_i = self.discrepancy.geometry_correction_diag_given_sigma2(
                    target.X,
                    unpacked.theta,
                    unpacked.sigma_delta2,
                    prediction_indices=target.observation_indices,
                    prediction_matrix=target.observation_matrix,
                    target_use_full_field=target.use_full_field,
                    interpolation_method=interpolation_method,
                    allow_extrapolation=allow_extrapolation,
                )
                for key, value in diag_i.items():
                    geometry_rows.setdefault(key, []).append(value.reshape(-1))
        result = self._summarize_prediction_tensors(
            mean_samples=torch.stack(mean_rows, dim=0),
            residual_variance_samples=torch.stack(var_rows, dim=0),
            discrepancy_variance_samples=torch.stack(discrepancy_var_rows, dim=0),
            emulator_variance_samples=torch.stack(emulator_var_rows, dim=0),
            emulator_variance_signed_samples=torch.stack(emulator_var_signed_rows, dim=0),
            include_obs_noise=include_obs_noise,
        )
        if geometry_rows:
            for key, rows in geometry_rows.items():
                stacked = torch.stack(rows, dim=0)
                if stacked.shape[1] == 1 and key == "geometry_cubature_nodes":
                    result[key] = self._to_numpy(torch.mean(stacked.reshape(-1)).reshape(1))
                else:
                    result[f"{key}_mean"] = self._to_numpy(torch.mean(stacked, dim=0))
            result["geometry_correction_note"] = np.asarray(
                [
                    "signed POGC-vs-mean-OGP correction; not a PSD variance component",
                ],
                dtype=object,
            )
        return result

    def posterior_discrepancy_at_state(
        self,
        z: Tensor,
        X_new: Optional[Tensor] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.discrepancy is None or self.parameter_prior is None:
            raise RuntimeError("fit() must be called first")
        state = self.parameter_prior.unpack(torch.as_tensor(z, dtype=self.dtype, device=self.device))
        target = self._resolve_prediction_target(X_new=X_new)
        posterior = self.discrepancy.posterior_discrepancy_given_sigma2(
            target.X,
            state.theta,
            state.sigma_delta2,
        )
        return self._to_numpy(posterior.mean), self._to_numpy(posterior.std)

    def posterior_discrepancy(
        self,
        X_new: Optional[Tensor] = None,
        *,
        n_samples: Optional[int] = None,
        prediction_indices: Optional[Sequence[int] | Tensor] = None,
        prediction_matrix: Optional[Tensor] = None,
        interpolation_method: str = "linear",
        allow_extrapolation: bool = False,
    ) -> dict[str, np.ndarray]:
        """Return the marginal discrepancy posterior averaged over state samples.

        This computes the empirical mixture over posterior states
        ``(theta, sigma_delta2)`` and returns moment-matched mean/covariance.
        It is different from ``posterior_discrepancy_at_state``, which is
        conditional on one fixed posterior state.
        """
        if (
            not self.is_fitted
            or self.discrepancy is None
            or self.parameter_prior is None
        ):
            raise RuntimeError("fit() must be called first")
        target = self._resolve_prediction_target(
            X_new=X_new,
            prediction_indices=prediction_indices,
            prediction_matrix=prediction_matrix,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        states = self._select_posterior_states(n_samples)
        mean_rows: list[Tensor] = []
        cov_rows: list[Tensor] = []
        for state in states:
            unpacked = self.parameter_prior.unpack(state)
            posterior = self.discrepancy.posterior_discrepancy_given_sigma2(
                target.X,
                unpacked.theta,
                unpacked.sigma_delta2,
            )
            mean_rows.append(posterior.mean.reshape(-1))
            cov_rows.append(0.5 * (posterior.covariance + posterior.covariance.T))

        mean_samples = torch.stack(mean_rows, dim=0)
        covariance_samples = torch.stack(cov_rows, dim=0)
        marginal_mean = torch.mean(mean_samples, dim=0)
        second = torch.mean(
            covariance_samples + mean_samples.unsqueeze(-1) * mean_samples.unsqueeze(-2),
            dim=0,
        )
        marginal_covariance = second - marginal_mean.reshape(-1, 1) @ marginal_mean.reshape(1, -1)
        marginal_covariance = 0.5 * (marginal_covariance + marginal_covariance.T)
        variance_total = torch.clamp(torch.diagonal(marginal_covariance), min=0.0)
        variance_state = torch.var(mean_samples, dim=0, unbiased=False)
        variance_conditional = torch.mean(
            torch.clamp(torch.diagonal(covariance_samples, dim1=-2, dim2=-1), min=0.0),
            dim=0,
        )
        return {
            "mean": self._to_numpy(marginal_mean),
            "covariance": self._to_numpy(marginal_covariance),
            "std": self._to_numpy(torch.sqrt(variance_total)),
            "var_total": self._to_numpy(variance_total),
            "var_state": self._to_numpy(torch.clamp(variance_state, min=0.0)),
            "std_state": self._to_numpy(torch.sqrt(torch.clamp(variance_state, min=0.0))),
            "var_conditional": self._to_numpy(torch.clamp(variance_conditional, min=0.0)),
            "std_conditional": self._to_numpy(torch.sqrt(torch.clamp(variance_conditional, min=0.0))),
            "mean_samples": self._to_numpy(mean_samples),
            "n_state_samples": np.asarray([int(states.shape[0])], dtype=int),
        }

    def predict_discrepancy_with_uncertainty(
        self,
        X_new: Optional[Tensor] = None,
        *,
        n_samples: Optional[int] = None,
        prediction_indices: Optional[Sequence[int] | Tensor] = None,
        prediction_matrix: Optional[Tensor] = None,
        interpolation_method: str = "linear",
        allow_extrapolation: bool = False,
    ) -> dict[str, np.ndarray]:
        """Alias for the marginal POGC discrepancy posterior."""
        return self.posterior_discrepancy(
            X_new,
            n_samples=n_samples,
            prediction_indices=prediction_indices,
            prediction_matrix=prediction_matrix,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )

    def predict(
        self,
        X_new: Optional[Tensor] = None,
        *,
        n_samples: Optional[int] = None,
        prediction_indices: Optional[Sequence[int] | Tensor] = None,
        prediction_matrix: Optional[Tensor] = None,
        include_obs_noise: bool = False,
        interpolation_method: str = "linear",
        allow_extrapolation: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        result = self.predict_with_uncertainty(
            X_new,
            n_samples=n_samples,
            prediction_indices=prediction_indices,
            prediction_matrix=prediction_matrix,
            include_obs_noise=include_obs_noise,
            include_geometry_diagnostics=False,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        return result["mean"], result["std"]

    def predict_decomposed_std(
        self,
        X_new: Optional[Tensor] = None,
        *,
        n_samples: Optional[int] = None,
        prediction_indices: Optional[Sequence[int] | Tensor] = None,
        prediction_matrix: Optional[Tensor] = None,
        include_obs_noise: bool = False,
        return_dict: bool = False,
    ) -> np.ndarray | dict[str, np.ndarray | list[str]]:
        result = self.predict_with_uncertainty(
            X_new,
            n_samples=n_samples,
            prediction_indices=prediction_indices,
            prediction_matrix=prediction_matrix,
            include_obs_noise=include_obs_noise,
        )
        column_names = ["mean", "std_parameter", "std_discrepancy", "std_emulator", "std_total"]
        columns = np.column_stack(
            [
                np.asarray(result["mean"], dtype=float).reshape(-1),
                np.asarray(result["std_parameter"], dtype=float).reshape(-1),
                np.asarray(result["std_discrepancy"], dtype=float).reshape(-1),
                np.asarray(result["std_emulator"], dtype=float).reshape(-1),
                np.asarray(result["std_total"], dtype=float).reshape(-1),
            ]
        )
        if return_dict:
            return {"columns": columns, "column_names": column_names}
        return columns

    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted else "not fitted"
        return (
            "RTKOHPOGC(\n"
            f"  emulator={type(self.emulator).__name__},\n"
            f"  dim_theta={len(self.theta_prior)},\n"
            "  geometry=probabilistic orthogonal Gaussian closure,\n"
            "  amplitude=hierarchical sigma_delta2,\n"
            f"  status={status}\n"
            ")"
        )
