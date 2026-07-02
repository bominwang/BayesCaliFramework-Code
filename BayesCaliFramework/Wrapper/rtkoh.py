# -*- coding: utf-8 -*-
"""RTKOH wrapper.

RTKOH implements a stochastic identifiability constraint: the discrepancy is
hard-orthogonal conditional on each tangent-space realization, and the random
tangent geometry is marginalized in the theta likelihood.

Recommended usage:
- Deterministic finite-mixture route: default choice for routine inference and
  paper figures.  Its tangent-space nodes are selected once in ``fit()`` by a
  pilot paired-Gaussian cubature rule, then frozen for TMCMC.
- Correlated pseudo-marginal route: use when you want an unbiased likelihood
  estimator on the extended state; it is the stricter check, but typically
  mixes slower.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
import torch

from BayesCaliFramework.Discrepancy import RTKOHDiscrepancy
from BayesCaliFramework.Discrepancy.gp_kernel import as_2d_points
from BayesCaliFramework.Inference import PriorConfig, SimulatorObservationAdapter, ThetaPrior
from BayesCaliFramework.Inference.rtkoh import RTKOHCalibrator
from BayesCaliFramework.Simulator.gp_training import FieldEmulator, ScalarEmulator

Tensor = torch.Tensor


@dataclass
class _RTKOHPredictionTarget:
    X: Tensor
    observation_indices: Optional[Tensor] = None
    observation_matrix: Optional[Tensor] = None
    use_full_field: bool = False


class RTKOH:
    """Randomized tangent-space orthogonal GP calibration."""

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
        tangent_projection_max_samples: Optional[int] = None,
        adaptive_mixture: bool = True,
        adaptive_loglik_tol: float = 0.1,
        theta_eval_workers: int | str | None = "auto",
        theta_eval_min_batch: int = 4,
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
            raise ValueError("RTKOH requires physical observation coordinates X_obs")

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
        self.tangent_projection_max_samples = (
            None if tangent_projection_max_samples is None else max(1, int(tangent_projection_max_samples))
        )
        self.adaptive_mixture = bool(adaptive_mixture)
        self.adaptive_loglik_tol = float(adaptive_loglik_tol)
        self.theta_eval_workers = theta_eval_workers
        self.theta_eval_min_batch = max(2, int(theta_eval_min_batch))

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

        self.discrepancy: Optional[RTKOHDiscrepancy] = None
        self.calibrator: Optional[RTKOHCalibrator] = None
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

    def _resolve_prediction_target(
        self,
        *,
        X_new: Optional[Tensor] = None,
        prediction_indices: Optional[Sequence[int] | Tensor] = None,
        prediction_matrix: Optional[Tensor] = None,
        interpolation_method: str = "linear",
        allow_extrapolation: bool = False,
    ) -> _RTKOHPredictionTarget:
        supplied_operator = sum(item is not None for item in (prediction_indices, prediction_matrix))
        if supplied_operator > 1:
            raise ValueError("prediction_indices and prediction_matrix cannot both be supplied")

        default_points = (
            None
            if self.X_field is None
            else as_2d_points(self.X_field, dtype=self.dtype, device=self.device)
        )
        if isinstance(self.emulator, ScalarEmulator):
            if prediction_indices is not None or prediction_matrix is not None:
                raise ValueError("ScalarEmulator predictions must be specified by X_new")
            if X_new is None:
                if default_points is None:
                    raise ValueError("ScalarEmulator prediction requires X_new or observed coordinates")
                return _RTKOHPredictionTarget(X=default_points)
            return _RTKOHPredictionTarget(X=as_2d_points(X_new, dtype=self.dtype, device=self.device))

        if prediction_indices is not None:
            indices = torch.as_tensor(prediction_indices, dtype=torch.long, device=self.device).reshape(-1)
            if self.emulator.field_points is not None:
                points = self.emulator.field_points.to(dtype=self.dtype, device=self.device).index_select(0, indices)
            elif default_points is not None and default_points.shape[0] == self.emulator.field_dim:
                points = default_points.index_select(0, indices)
            else:
                raise ValueError("prediction_indices require FieldEmulator.field_points or a full default grid")
            return _RTKOHPredictionTarget(X=points, observation_indices=indices)

        if prediction_matrix is not None:
            if X_new is None:
                raise ValueError("prediction_matrix requires matching X_new coordinates")
            matrix = torch.as_tensor(prediction_matrix, dtype=self.dtype, device=self.device)
            if matrix.ndim != 2 or matrix.shape[1] != self.emulator.field_dim:
                raise ValueError("prediction_matrix must have shape [n_pred, field_dim]")
            points = as_2d_points(X_new, dtype=self.dtype, device=self.device)
            if matrix.shape[0] != points.shape[0]:
                raise ValueError("prediction_matrix row count must match X_new")
            return _RTKOHPredictionTarget(X=points, observation_matrix=matrix)

        if X_new is not None:
            points = as_2d_points(X_new, dtype=self.dtype, device=self.device)
            matrix = self.emulator.build_interpolation_matrix(
                points,
                method=interpolation_method,  # type: ignore[arg-type]
                allow_extrapolation=allow_extrapolation,
            )
            return _RTKOHPredictionTarget(X=points, observation_matrix=matrix)

        if self.emulator.field_points is not None:
            return _RTKOHPredictionTarget(
                X=self.emulator.field_points.to(dtype=self.dtype, device=self.device),
                use_full_field=True,
            )
        if default_points is not None and default_points.shape[0] == self.emulator.field_dim:
            return _RTKOHPredictionTarget(X=default_points, use_full_field=True)
        raise ValueError("FieldEmulator prediction requires X_new, field_points, indices, or a matrix")

    def _select_posterior_samples(self, n_samples: Optional[int]) -> Tensor:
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
        include_obs_noise: bool = False,
    ) -> dict[str, np.ndarray]:
        mean_samples = torch.as_tensor(mean_samples, dtype=torch.float64, device=self.device)
        residual_variance_samples = torch.as_tensor(
            residual_variance_samples,
            dtype=torch.float64,
            device=self.device,
        )
        if mean_samples.ndim != 2:
            raise ValueError("mean_samples must have shape [n_samples, n_pred]")
        if residual_variance_samples.shape != mean_samples.shape:
            raise ValueError("residual_variance_samples shape must match mean_samples")

        pred_mean = torch.mean(mean_samples, dim=0)
        var_parameter = torch.var(mean_samples, dim=0, unbiased=False)
        var_internal = torch.mean(torch.clamp(residual_variance_samples, min=0.0), dim=0)
        var_obs_noise = (
            torch.full_like(var_parameter, float(self.obs_noise_var))
            if include_obs_noise
            else torch.zeros_like(var_parameter)
        )
        var_total = torch.clamp(var_parameter + var_internal + var_obs_noise, min=0.0)
        std_total = torch.sqrt(var_total)
        std_parameter = torch.sqrt(torch.clamp(var_parameter, min=0.0))
        std_internal = torch.sqrt(torch.clamp(var_internal, min=0.0))

        result: dict[str, np.ndarray] = {
            "mean": self._to_numpy(pred_mean),
            "var": self._to_numpy(var_total),
            "var_total": self._to_numpy(var_total),
            "std": self._to_numpy(std_total),
            "std_total": self._to_numpy(std_total),
            "var_parameter": self._to_numpy(torch.clamp(var_parameter, min=0.0)),
            "std_parameter": self._to_numpy(std_parameter),
            "var_theta": self._to_numpy(torch.clamp(var_parameter, min=0.0)),
            "std_theta": self._to_numpy(std_parameter),
            "var_conditional": self._to_numpy(torch.clamp(var_internal, min=0.0)),
            "std_conditional": self._to_numpy(std_internal),
            "var_internal": self._to_numpy(torch.clamp(var_internal, min=0.0)),
            "std_internal": self._to_numpy(std_internal),
            "var_obs_noise": self._to_numpy(var_obs_noise),
            "samples": self._to_numpy(mean_samples),
        }

        result["var_finite_mixture_conditional"] = result["var_internal"]
        result["std_finite_mixture_conditional"] = result["std_internal"]
        result["var_random_geometry_mixture_conditional"] = result["var_internal"]
        result["std_random_geometry_mixture_conditional"] = result["std_internal"]

        # Backward-compatible aliases.  For RTKOH this is not pure discrepancy
        # variance; it is the theta-conditional predictive variance under the
        # finite random-geometry mixture.
        result["var_delta"] = result["var_internal"]
        result["std_delta"] = result["std_internal"]
        return result

    def fit_discrepancy(
        self,
        *,
        n_projection_points: Optional[int] = None,
        projection_points: Optional[Tensor] = None,
        projection_weights: Optional[Tensor] = None,
        discrepancy_lengthscale: Optional[Tensor | float] = None,
        discrepancy_outputscale: Optional[Tensor | float] = None,
        sigma2_prior_alpha: float = 3.0,
        sigma2_prior_beta: Optional[Tensor | float] = None,
        sigma2_quadrature_points: int = 9,
        tangent_projection_samples: int = 16,
        include_emulator_value_uncertainty: bool = True,
        include_emulator_gradient_uncertainty: bool = True,
        adaptive_mixture: Optional[bool] = None,
        adaptive_loglik_tol: Optional[float] = None,
        theta_eval_workers: int | str | None = None,
        theta_eval_min_batch: Optional[int] = None,
        seed: Optional[int] = None,
        verbose: bool = True,
    ) -> RTKOHDiscrepancy:
        self.discrepancy = RTKOHDiscrepancy(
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
            tangent_projection_max_samples=self.tangent_projection_max_samples,
            adaptive_mixture=self.adaptive_mixture if adaptive_mixture is None else bool(adaptive_mixture),
            adaptive_loglik_tol=self.adaptive_loglik_tol if adaptive_loglik_tol is None else float(adaptive_loglik_tol),
            theta_eval_workers=self.theta_eval_workers if theta_eval_workers is None else theta_eval_workers,
            theta_eval_min_batch=self.theta_eval_min_batch if theta_eval_min_batch is None else int(theta_eval_min_batch),
        ).fit(
            obs_noise_var=self.obs_noise_var,
            n_projection_points=n_projection_points,
            projection_points=projection_points,
            projection_weights=projection_weights,
            discrepancy_lengthscale=discrepancy_lengthscale,
            discrepancy_outputscale=discrepancy_outputscale,
            sigma2_prior_alpha=sigma2_prior_alpha,
            sigma2_prior_beta=sigma2_prior_beta,
            sigma2_quadrature_points=sigma2_quadrature_points,
            tangent_projection_samples=tangent_projection_samples,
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
        discrepancy_outputscale: Optional[Tensor | float] = None,
        sigma2_prior_alpha: float = 3.0,
        sigma2_prior_beta: Optional[Tensor | float] = None,
        sigma2_quadrature_points: int = 9,
        tangent_projection_samples: int = 16,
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
        likelihood_mode: str = "deterministic",
        pseudo_marginal_samples: int = 16,
        pseudo_marginal_auxiliary_correlation: float = 0.99,
        stage_callback: Optional[Any] = None,
    ) -> "RTKOH":
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        mode = str(likelihood_mode).strip().lower()
        self.fit_discrepancy(
            n_projection_points=n_projection_points,
            projection_points=projection_points,
            projection_weights=projection_weights,
            discrepancy_lengthscale=discrepancy_lengthscale,
            discrepancy_outputscale=discrepancy_outputscale,
            sigma2_prior_alpha=sigma2_prior_alpha,
            sigma2_prior_beta=sigma2_prior_beta,
            sigma2_quadrature_points=sigma2_quadrature_points,
            tangent_projection_samples=tangent_projection_samples,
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
        self.calibrator = RTKOHCalibrator(model=self.discrepancy)
        self.calibrator.run(
            n_particles=n_particles,
            n_mh_steps=n_mh_steps,
            initial_beta=initial_beta,
            target_cov=target_cov,
            adapt_beta=adapt_beta,
            verbose=mcmc_verbose,
            seed=None if seed is None else seed + 1000,
            geometry_update_samples=geometry_update_samples,
            resampling_method=resampling_method,
            proposal_type=proposal_type,
            mixture_max_components=mixture_max_components,
            mixture_dirichlet_concentration=mixture_dirichlet_concentration,
            mixture_em_steps=mixture_em_steps,
            mixture_min_component_ess=mixture_min_component_ess,
            mixture_covariance_shrinkage=mixture_covariance_shrinkage,
            mixture_df=mixture_df,
            mixture_defensive_weight=mixture_defensive_weight,
            mixture_local_scale=mixture_local_scale,
            mixture_independent_probability=mixture_independent_probability,
            likelihood_mode=likelihood_mode,
            pseudo_marginal_samples=pseudo_marginal_samples,
            pseudo_marginal_auxiliary_correlation=pseudo_marginal_auxiliary_correlation,
            stage_callback=stage_callback,
        )
        self.is_fitted = True
        return self

    def posterior_samples(self) -> np.ndarray:
        if not self.is_fitted or self.calibrator is None:
            raise RuntimeError("fit() must be called first")
        return self.calibrator.get_samples().detach().cpu().numpy()

    def theta_samples(self) -> np.ndarray:
        if not self.is_fitted or self.calibrator is None:
            raise RuntimeError("fit() must be called first")
        return self.calibrator.get_theta_samples().detach().cpu().numpy()

    def weight_samples(self) -> np.ndarray:
        if not self.is_fitted or self.calibrator is None:
            raise RuntimeError("fit() must be called first")
        return self.calibrator.get_weight_samples().detach().cpu().numpy()

    def posterior_summary(self) -> dict[str, Any]:
        if not self.is_fitted or self.calibrator is None:
            raise RuntimeError("fit() must be called first")
        summary = dict(self.calibrator.get_posterior_stats())
        return {key: value for key, value in summary.items() if not (key.endswith("ci_lower") or key.endswith("ci_upper"))}

    def discrepancy_hyperparameters(self) -> Optional[dict[str, object]]:
        if self.discrepancy is None:
            return None
        result = self.discrepancy.hyperparameters()
        if self.calibrator is not None and self.calibrator.is_fitted:
            result = dict(result)
            result["geometry_history"] = self.calibrator.get_geometry_history()
        return result

    def diagnostics(self, max_samples: int = 100) -> dict[str, Any]:
        del max_samples
        if self.discrepancy is None or self.calibrator is None:
            raise RuntimeError("fit() must be called first")
        comps = self.calibrator.get_posterior_stats()
        hyper = self.discrepancy.hyperparameters()
        return {
            "geometry_mode": self.discrepancy.geometry_mode_label,
            "geometry_theory": self.discrepancy.geometry_theory_label,
            "orthogonality": "conditional_hard_ogp_under_random_tangent_space_law",
            "projection_points": int(self.discrepancy.weight_dim),
            "geometry_component_count_mean": float(comps["adaptive_tangent_samples_mean"]),
            "lengthscale": comps["lengthscale"],
            "lengthscale_coordinate_system": hyper.get("lengthscale_coordinate_system"),
            "input_standardization": hyper.get("input_standardization"),
            "outputscale": comps["outputscale"],
            "outputscale_semantics": comps.get("outputscale_semantics"),
            "sigma2_prior_alpha": comps.get("sigma2_prior_alpha"),
            "sigma2_prior_beta": comps.get("sigma2_prior_beta"),
            "sigma2_quadrature_points": comps.get("sigma2_quadrature_points"),
            "adaptive_mixture": comps.get("adaptive_mixture"),
            "adaptive_loglik_tol": comps.get("adaptive_loglik_tol"),
            "inference_likelihood_mode": comps.get("inference_likelihood_mode"),
            "pseudo_marginal_samples": comps.get("pseudo_marginal_samples"),
            "pseudo_marginal_auxiliary_correlation": comps.get("pseudo_marginal_auxiliary_correlation"),
            "theta_eval_workers": hyper.get("theta_eval_workers"),
            "theta_eval_parallel_enabled": hyper.get("theta_eval_parallel_enabled"),
            "theta_eval_parallel_failed_reason": hyper.get("theta_eval_parallel_failed_reason"),
            "sigma2_posterior_mean_mean": comps.get("sigma2_posterior_mean_mean"),
            "mean_tangent_rank": float(comps["tangent_rank_mean"]),
            "mean_min_tangent_rank": float(comps["tangent_rank_min_mean"]),
            "rank_deficient_fraction": float(comps["rank_deficient_fraction_mean"]),
            "mean_geometry_condition_number": float(comps["geometry_condition_number_mean"]),
            "mean_tangent_projection_mc_error": float(comps["tangent_projection_mc_error_mean"]),
            "tangent_qmc_rank_mean": comps.get("tangent_qmc_rank_mean"),
            "tangent_qmc_tail_fraction_mean": comps.get("tangent_qmc_tail_fraction_mean"),
            "log_likelihood_s_prefix_delta_mean": comps.get("log_likelihood_s_prefix_delta_mean"),
            "log_likelihood_s_prefix_delta_max": comps.get("log_likelihood_s_prefix_delta_max"),
            "adaptive_loglik_delta_mean": comps.get("adaptive_loglik_delta_mean"),
            "adaptive_loglik_delta_max": comps.get("adaptive_loglik_delta_max"),
            "adaptive_tangent_samples_mean": comps.get("adaptive_tangent_samples_mean"),
            "adaptive_sigma2_points_mean": comps.get("adaptive_sigma2_points_mean"),
            "geometry_history": self.calibrator.get_geometry_history(),
        }

    def _predict_state_terms(self, target: _RTKOHPredictionTarget, row: Tensor) -> tuple[Tensor, Tensor]:
        if self.discrepancy is None:
            raise RuntimeError("fit() must be called first")
        row = torch.as_tensor(row, dtype=self.dtype, device=self.device).reshape(-1)
        return self.discrepancy.predict_total_state_terms(
            target.X,
            row,
            prediction_indices=target.observation_indices,
            prediction_matrix=target.observation_matrix,
            target_use_full_field=target.use_full_field,
        )

    def predict_at_state(
        self,
        X_new: Optional[Tensor],
        z: Tensor,
        observation_indices: Optional[Sequence[int] | Tensor] = None,
        observation_matrix: Optional[Tensor] = None,
    ) -> Tensor:
        target = self._resolve_prediction_target(
            X_new=X_new,
            prediction_indices=observation_indices,
            prediction_matrix=observation_matrix,
        )
        mean, _ = self._predict_state_terms(target, z)
        return mean

    def posterior_discrepancy_at_state(
        self,
        X_new: Optional[Tensor],
        theta: Tensor,
        observation_indices: Optional[Sequence[int] | Tensor] = None,
        observation_matrix: Optional[Tensor] = None,
        *,
        interpolation_method: str = "linear",
        allow_extrapolation: bool = False,
    ) -> dict[str, np.ndarray]:
        """Return the theta-conditioned posterior of the discrepancy alone."""
        if self.discrepancy is None:
            raise RuntimeError("fit() must be called first")
        target = self._resolve_prediction_target(
            X_new=X_new,
            prediction_indices=observation_indices,
            prediction_matrix=observation_matrix,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        posterior = self.discrepancy.posterior_discrepancy(
            target.X,
            torch.as_tensor(theta, dtype=self.dtype, device=self.device).reshape(-1),
        )
        mean = posterior.mean.detach().cpu().numpy()
        covariance = posterior.covariance.detach().cpu().numpy()
        std = posterior.std.detach().cpu().numpy()
        return {"mean": mean, "covariance": covariance, "std": std}

    def posterior_discrepancy(
        self,
        X_new: Optional[Tensor],
        theta: Tensor,
        observation_indices: Optional[Sequence[int] | Tensor] = None,
        observation_matrix: Optional[Tensor] = None,
        *,
        interpolation_method: str = "linear",
        allow_extrapolation: bool = False,
    ) -> dict[str, np.ndarray]:
        return self.posterior_discrepancy_at_state(
            X_new,
            theta,
            observation_indices=observation_indices,
            observation_matrix=observation_matrix,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )

    def posterior_discrepancy_mixture(
        self,
        X_new: Optional[Tensor],
        theta: Tensor,
        observation_indices: Optional[Sequence[int] | Tensor] = None,
        observation_matrix: Optional[Tensor] = None,
        *,
        interpolation_method: str = "linear",
        allow_extrapolation: bool = False,
    ) -> dict[str, np.ndarray]:
        """Return uncollapsed mixture terms for p(delta(X_new) | y, theta)."""
        if self.discrepancy is None:
            raise RuntimeError("fit() must be called first")
        target = self._resolve_prediction_target(
            X_new=X_new,
            prediction_indices=observation_indices,
            prediction_matrix=observation_matrix,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        mixture = self.discrepancy.posterior_discrepancy_mixture(
            target.X,
            torch.as_tensor(theta, dtype=self.dtype, device=self.device).reshape(-1),
        )
        return {key: value.detach().cpu().numpy() for key, value in mixture.items()}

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
        """Return the marginal finite-mixture discrepancy posterior over theta samples."""
        if not self.is_fitted or self.calibrator is None or self.discrepancy is None:
            raise RuntimeError("fit() must be called first")
        target = self._resolve_prediction_target(
            X_new=X_new,
            prediction_indices=prediction_indices,
            prediction_matrix=prediction_matrix,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        samples = self._select_posterior_samples(n_samples)
        mean_rows: list[Tensor] = []
        cov_rows: list[Tensor] = []
        for theta in samples:
            posterior = self.discrepancy.posterior_discrepancy(
                target.X,
                torch.as_tensor(theta, dtype=self.dtype, device=self.device).reshape(-1),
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
            "std_total": self._to_numpy(torch.sqrt(variance_total)),
            "var_total": self._to_numpy(variance_total),
            "var_state": self._to_numpy(torch.clamp(variance_state, min=0.0)),
            "std_state": self._to_numpy(torch.sqrt(torch.clamp(variance_state, min=0.0))),
            "var_conditional": self._to_numpy(torch.clamp(variance_conditional, min=0.0)),
            "std_conditional": self._to_numpy(torch.sqrt(torch.clamp(variance_conditional, min=0.0))),
            "mean_samples": self._to_numpy(mean_samples),
            "n_state_samples": np.asarray([int(samples.shape[0])], dtype=int),
        }

    def predict_with_uncertainty(
        self,
        X_new: Optional[Tensor] = None,
        *,
        n_samples: Optional[int] = None,
        prediction_indices: Optional[Sequence[int] | Tensor] = None,
        prediction_matrix: Optional[Tensor] = None,
        include_obs_noise: bool = False,
        interpolation_method: str = "linear",
        allow_extrapolation: bool = False,
    ) -> dict[str, np.ndarray]:
        if not self.is_fitted or self.calibrator is None or self.discrepancy is None:
            raise RuntimeError("fit() must be called first")
        target = self._resolve_prediction_target(
            X_new=X_new,
            prediction_indices=prediction_indices,
            prediction_matrix=prediction_matrix,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        samples = self._select_posterior_samples(n_samples)
        total_mean, total_var = self.discrepancy.predict_total_state_terms_batch(
            target.X,
            samples,
            prediction_indices=target.observation_indices,
            prediction_matrix=target.observation_matrix,
            target_use_full_field=target.use_full_field,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        return self._summarize_prediction_tensors(
            mean_samples=total_mean.squeeze(-1),
            residual_variance_samples=total_var.squeeze(-1),
            include_obs_noise=include_obs_noise,
        )

    def predict_decomposed_std(
        self,
        X_new: Optional[Tensor] = None,
        *,
        n_samples: Optional[int] = None,
        prediction_indices: Optional[Sequence[int] | Tensor] = None,
        prediction_matrix: Optional[Tensor] = None,
        include_obs_noise: bool = False,
        interpolation_method: str = "linear",
        allow_extrapolation: bool = False,
        return_dict: bool = False,
    ) -> np.ndarray | dict[str, np.ndarray | list[str]]:
        """Return posterior mean and strategy-specific predictive STD columns.

        The exact additive split is
        ``var_total = var_parameter + E_theta[var_internal(theta)]`` plus
        optional observation noise.  ``var_internal`` is the conditional
        hard-OGP random-geometry finite-mixture predictive variance.
        """
        result = self.predict_with_uncertainty(
            X_new,
            n_samples=n_samples,
            prediction_indices=prediction_indices,
            prediction_matrix=prediction_matrix,
            include_obs_noise=include_obs_noise,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        internal_name = "std_finite_mixture_conditional"
        column_names = ["mean", "std_parameter", internal_name, "std_total"]
        columns = np.column_stack(
            [
                np.asarray(result["mean"], dtype=float).reshape(-1),
                np.asarray(result["std_parameter"], dtype=float).reshape(-1),
                np.asarray(result[internal_name], dtype=float).reshape(-1),
                np.asarray(result["std_total"], dtype=float).reshape(-1),
            ]
        )
        if return_dict:
            return {"columns": columns, "column_names": column_names}
        return columns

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
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        return result["mean"], result["std"]

    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted else "not fitted"
        return (
            "RTKOH(\n"
            f"  emulator={type(self.emulator).__name__},\n"
            f"  dim_theta={len(self.theta_prior)},\n"
            "  geometry=stochastic tangent-space hard OGP finite mixture,\n"
            f"  status={status}\n"
            ")"
        )
