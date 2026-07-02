# -*- coding: utf-8 -*-
"""Slow-simulator S-GaSP/SKOH wrapper.

This implementation follows the slow-computer-model setting in Gu and Wang:
the simulator emulator is trained modularly from computer-model outputs, and
its predictive covariance is always propagated into calibration and prediction.
The S-GaSP discrepancy hyperparameters are sampled jointly with theta; no
empirical-Bayes discrepancy fitting stage is used.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch

from BayesCaliFramework.Discrepancy import KOHDiscrepancyConfig, SKOHDiscrepancy
from BayesCaliFramework.Discrepancy.gp_kernel import as_2d_points, stable_cholesky, symmetrize
from BayesCaliFramework.Inference import (
    PriorConfig,
    SGASPCalibrationLikelihood,
    SGASPCalibrator,
    SGASPParameterPrior,
    SimulatorObservationAdapter,
    ThetaPrior,
)
from BayesCaliFramework.Simulator.gp_training import FieldEmulator, ScalarEmulator

Tensor = torch.Tensor


@dataclass
class _SKOHPredictionTarget:
    X: Tensor
    observation_indices: Optional[Tensor] = None
    observation_matrix: Optional[Tensor] = None
    use_full_field: bool = False


class SKOH:
    """Slow-simulator S-GaSP calibration with modular emulator uncertainty."""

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
        discrepancy_config: Optional[KOHDiscrepancyConfig] = None,
        use_discrepancy: bool = True,
        constraint_points: Optional[Tensor] = None,
        lambda_scale: Optional[float] = None,
    ) -> None:
        if not use_discrepancy:
            raise ValueError("S-GaSP always includes the scaled discrepancy process")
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
            raise ValueError("S-GaSP discrepancy is defined over x, so X_obs is required")

        self.X_obs = torch.as_tensor(X_obs, dtype=self.dtype, device=self.device)
        if self.X_obs.ndim == 1:
            self.X_obs = self.X_obs.reshape(-1, 1)
        self.X_field = self.X_obs
        self.H_obs = None if H_obs is None else torch.as_tensor(H_obs, dtype=self.dtype, device=self.device)
        self.observation_matrix = self.H_obs
        self.observation_indices = observation_indices
        self.obs_noise_var = float(obs_noise_var)
        self.discrepancy_config = (
            KOHDiscrepancyConfig(dtype=self.dtype, device=self.device)
            if discrepancy_config is None
            else discrepancy_config
        )
        if self.discrepancy_config.mean_type != "zero":
            raise ValueError("S-GaSP numerical specification uses zero discrepancy mean")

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

        constraint_tensor = (
            None
            if constraint_points is None
            else torch.as_tensor(constraint_points, dtype=self.dtype, device=self.device)
        )
        self.discrepancy_kernel = SKOHDiscrepancy(
            dim_x=self.X_obs.shape[1],
            config=self.discrepancy_config,
            constraint_points=self.X_obs if constraint_tensor is None else constraint_tensor,
            lambda_scale=lambda_scale,
        )
        self.constraint_points = self.discrepancy_kernel.constraint_points
        self.lambda_scale = self.discrepancy_kernel.lambda_scale

        # There is no fixed fitted discrepancy object in S-GaSP; the process
        # hyperparameters live in posterior state samples.
        self.discrepancy = None
        self.parameter_prior: Optional[SGASPParameterPrior] = None
        self.likelihood: Optional[SGASPCalibrationLikelihood] = None
        self.calibrator: Optional[SGASPCalibrator] = None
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
    ) -> _SKOHPredictionTarget:
        supplied_operator = sum(item is not None for item in (prediction_indices, prediction_matrix))
        if supplied_operator > 1:
            raise ValueError("prediction_indices and prediction_matrix cannot both be supplied")

        default_points = as_2d_points(self.X_obs, dtype=self.dtype, device=self.device)
        if isinstance(self.emulator, ScalarEmulator):
            if prediction_indices is not None or prediction_matrix is not None:
                raise ValueError("ScalarEmulator predictions must be specified by X_new")
            if X_new is None:
                return _SKOHPredictionTarget(X=default_points)
            return _SKOHPredictionTarget(X=as_2d_points(X_new, dtype=self.dtype, device=self.device))

        if prediction_indices is not None:
            indices = torch.as_tensor(prediction_indices, dtype=torch.long, device=self.device).reshape(-1)
            if self.emulator.field_points is not None:
                points = self.emulator.field_points.to(dtype=self.dtype, device=self.device).index_select(0, indices)
            elif default_points.shape[0] == self.emulator.field_dim:
                points = default_points.index_select(0, indices)
            else:
                raise ValueError("prediction_indices require FieldEmulator.field_points or a full default grid")
            return _SKOHPredictionTarget(X=points, observation_indices=indices)

        if prediction_matrix is not None:
            if X_new is None:
                raise ValueError("prediction_matrix requires matching X_new coordinates")
            matrix = torch.as_tensor(prediction_matrix, dtype=self.dtype, device=self.device)
            if matrix.ndim != 2 or matrix.shape[1] != self.emulator.field_dim:
                raise ValueError("prediction_matrix must have shape [n_pred, field_dim]")
            points = as_2d_points(X_new, dtype=self.dtype, device=self.device)
            if matrix.shape[0] != points.shape[0]:
                raise ValueError("prediction_matrix row count must match X_new")
            return _SKOHPredictionTarget(X=points, observation_matrix=matrix)

        if X_new is not None:
            points = as_2d_points(X_new, dtype=self.dtype, device=self.device)
            matrix = self.emulator.build_interpolation_matrix(
                points,
                method=interpolation_method,  # type: ignore[arg-type]
                allow_extrapolation=allow_extrapolation,
            )
            return _SKOHPredictionTarget(X=points, observation_matrix=matrix)

        if self.emulator.field_points is not None:
            return _SKOHPredictionTarget(
                X=self.emulator.field_points.to(dtype=self.dtype, device=self.device),
                use_full_field=True,
            )
        if default_points.shape[0] == self.emulator.field_dim:
            return _SKOHPredictionTarget(X=default_points, use_full_field=True)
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
        variance_component_samples: Optional[dict[str, Tensor]] = None,
        obs_noise_variance_samples: Optional[Tensor] = None,
        include_obs_noise: bool = False,
    ) -> dict[str, np.ndarray]:
        mean_samples = torch.as_tensor(mean_samples, dtype=torch.float64, device=self.device)
        residual_variance_samples = torch.as_tensor(residual_variance_samples, dtype=torch.float64, device=self.device)
        if mean_samples.ndim != 2:
            raise ValueError("mean_samples must have shape [n_samples, n_pred]")
        if residual_variance_samples.shape != mean_samples.shape:
            raise ValueError("residual_variance_samples shape must match mean_samples")

        pred_mean = torch.mean(mean_samples, dim=0)
        var_parameter = torch.var(mean_samples, dim=0, unbiased=False)
        var_conditional = torch.mean(torch.clamp(residual_variance_samples, min=0.0), dim=0)
        if include_obs_noise:
            if obs_noise_variance_samples is None:
                raise ValueError("S-GaSP include_obs_noise requires sampled nugget variances")
            obs_noise = torch.as_tensor(obs_noise_variance_samples, dtype=torch.float64, device=self.device)
            if obs_noise.ndim == 1:
                obs_noise = obs_noise.reshape(-1, 1).expand_as(mean_samples)
            var_obs_noise = torch.mean(torch.clamp(obs_noise, min=0.0), dim=0)
        else:
            var_obs_noise = torch.zeros_like(var_parameter)
        var_total = torch.clamp(var_parameter + var_conditional + var_obs_noise, min=0.0)
        result: dict[str, np.ndarray] = {
            "mean": self._to_numpy(pred_mean),
            "var_total": self._to_numpy(var_total),
            "var": self._to_numpy(var_total),
            "std": self._to_numpy(torch.sqrt(var_total)),
            "std_total": self._to_numpy(torch.sqrt(var_total)),
            "var_parameter": self._to_numpy(torch.clamp(var_parameter, min=0.0)),
            "std_parameter": self._to_numpy(torch.sqrt(torch.clamp(var_parameter, min=0.0))),
            "var_theta": self._to_numpy(torch.clamp(var_parameter, min=0.0)),
            "std_theta": self._to_numpy(torch.sqrt(torch.clamp(var_parameter, min=0.0))),
            "var_conditional": self._to_numpy(torch.clamp(var_conditional, min=0.0)),
            "std_conditional": self._to_numpy(torch.sqrt(torch.clamp(var_conditional, min=0.0))),
            "var_obs_noise": self._to_numpy(var_obs_noise),
        }
        component_variances: dict[str, Tensor] = {}
        if variance_component_samples:
            for name, samples in variance_component_samples.items():
                component = torch.as_tensor(samples, dtype=torch.float64, device=self.device)
                if component.shape != mean_samples.shape:
                    raise ValueError(f"variance component {name!r} shape must match mean_samples")
                averaged = torch.mean(torch.clamp(component, min=0.0), dim=0)
                component_variances[name] = averaged
                result[f"var_{name}"] = self._to_numpy(averaged)
                result[f"std_{name}"] = self._to_numpy(torch.sqrt(torch.clamp(averaged, min=0.0)))
        if "discrepancy" in component_variances:
            result["var_delta"] = result["var_discrepancy"]
            result["std_delta"] = result["std_discrepancy"]
        else:
            result["var_discrepancy"] = self._to_numpy(torch.zeros_like(var_total))
            result["std_discrepancy"] = self._to_numpy(torch.zeros_like(var_total))
            result["var_delta"] = result["var_discrepancy"]
            result["std_delta"] = result["std_discrepancy"]
        if "emulator" not in component_variances:
            result["var_emulator"] = self._to_numpy(torch.zeros_like(var_total))
            result["std_emulator"] = self._to_numpy(torch.zeros_like(var_total))
        var_emulator = torch.as_tensor(result["var_emulator"], dtype=torch.float64)
        var_discrepancy = torch.as_tensor(result["var_discrepancy"], dtype=torch.float64)
        var_parameter_component = torch.as_tensor(result["var_parameter"], dtype=torch.float64)
        var_parameter_emulator = torch.clamp(var_parameter_component + var_emulator, min=0.0)
        result["var_parameter_emulator"] = self._to_numpy(var_parameter_emulator)
        result["std_parameter_emulator"] = self._to_numpy(torch.sqrt(var_parameter_emulator))
        result["var_total_decomposed"] = result["var_total"]
        result["std_total_decomposed"] = result["std_total"]
        return result

    def fit_discrepancy(self, *args, **kwargs) -> Optional[SKOHDiscrepancy]:
        """S-GaSP samples discrepancy hyperparameters jointly; EB is disabled."""
        del args, kwargs
        raise RuntimeError("S-GaSP does not use empirical-Bayes discrepancy fitting")

    def fit(
        self,
        *,
        n_particles: int = 500,
        n_mh_steps: int = 20,
        initial_beta: float = 0.2,
        target_cov: float = 1.0,
        adapt_beta: bool = True,
        proposal_type: str = "hybrid_mixture",
        mcmc_verbose: bool = False,
        seed: Optional[int] = None,
    ) -> "SKOH":
        """Run posterior sampling over theta and S-GaSP discrepancy parameters."""
        self.parameter_prior = SGASPParameterPrior.from_observations(
            theta_prior=self.theta_prior,
            X_obs=self.X_obs,
            y_field=self.y_field,
            dtype=self.dtype,
            device=self.device,
        )
        self.likelihood = SGASPCalibrationLikelihood(
            observation_adapter=self.observation_adapter,
            y_field=self.y_field,
            discrepancy_kernel=self.discrepancy_kernel,
            parameter_prior=self.parameter_prior,
        )
        self.calibrator = SGASPCalibrator(
            likelihood=self.likelihood,
            parameter_prior=self.parameter_prior,
        )
        self.calibrator.run(
            n_particles=n_particles,
            n_mh_steps=n_mh_steps,
            initial_beta=initial_beta,
            target_cov=target_cov,
            adapt_beta=adapt_beta,
            proposal_type=proposal_type,
            verbose=mcmc_verbose,
            seed=seed,
        )
        self.is_fitted = True
        return self

    def posterior_samples(self) -> np.ndarray:
        if not self.is_fitted or self.calibrator is None:
            raise RuntimeError("call fit() first")
        return self.calibrator.get_theta_samples_numpy()

    def posterior_state_samples(self) -> np.ndarray:
        if not self.is_fitted or self.calibrator is None:
            raise RuntimeError("call fit() first")
        return self.calibrator.get_samples_numpy()

    def posterior_summary(self) -> dict:
        if not self.is_fitted or self.calibrator is None:
            raise RuntimeError("call fit() first")
        summary = dict(self.calibrator.summary_dict())
        return {key: value for key, value in summary.items() if not (key.endswith("ci_lower") or key.endswith("ci_upper"))}

    def discrepancy_hyperparameters(self) -> Optional[dict]:
        if not self.is_fitted or self.calibrator is None or self.parameter_prior is None:
            return None
        states = self.calibrator.get_samples()
        parsed = [self.parameter_prior.unpack(row) for row in states]
        lengthscale = torch.stack([item.lengthscale for item in parsed], dim=0)
        sigma2_delta = torch.stack([item.sigma2_delta.reshape(()) for item in parsed], dim=0)
        nugget_ratio = torch.stack([item.nugget_ratio.reshape(()) for item in parsed], dim=0)
        nugget_variance = sigma2_delta * nugget_ratio
        return {
            "model": "S-GaSP",
            "kernel": self.discrepancy_config.kernel,
            "mean_type": "zero",
            "constraint_points": "observed_inputs" if self.constraint_points is self.X_obs else "custom",
            "n_constraints": int(self.discrepancy_kernel.n_constraints or 0),
            "lambda_scale": float(self.lambda_scale) if self.lambda_scale is not None else float("nan"),
            "robust_a": float(self.parameter_prior.robust_a),
            "robust_b": float(self.parameter_prior.robust_b),
            "robust_C": self._to_numpy(self.parameter_prior.c_values),
            "sigma2_bounds": list(self.parameter_prior.sigma2_bounds),
            "lengthscale_mean": self._to_numpy(torch.mean(lengthscale, dim=0)),
            "lengthscale_std": self._to_numpy(torch.std(lengthscale, dim=0, unbiased=False)),
            "sigma2_delta_mean": float(torch.mean(sigma2_delta).item()),
            "sigma2_delta_std": float(torch.std(sigma2_delta, unbiased=False).item()),
            "nugget_ratio_mean": float(torch.mean(nugget_ratio).item()),
            "nugget_ratio_std": float(torch.std(nugget_ratio, unbiased=False).item()),
            "nugget_variance_mean": float(torch.mean(nugget_variance).item()),
            "nugget_variance_std": float(torch.std(nugget_variance, unbiased=False).item()),
        }

    def _state_prediction(
        self,
        state: Tensor,
        *,
        target: _SKOHPredictionTarget,
        interpolation_method: str,
        allow_extrapolation: bool,
        return_components: bool = False,
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, dict[str, Tensor]]:
        if self.parameter_prior is None:
            raise RuntimeError("call fit() before prediction")
        params = self.parameter_prior.unpack(state)
        value_mean, value_covariance, n_target = self.observation_adapter.joint_value_posterior(
            params.theta,
            X_target=target.X,
            target_observation_indices=target.observation_indices,
            target_observation_matrix=target.observation_matrix,
            target_use_full_field=target.use_full_field,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
            include_value_noise=False,
        )
        n_obs = self.observation_adapter.n_obs
        value_mean = value_mean.reshape(n_obs + n_target)
        value_cov = symmetrize(value_covariance)
        eta_obs = value_mean[:n_obs]
        eta_target = value_mean[n_obs:]
        eta_oo = value_cov[:n_obs, :n_obs]
        eta_to = value_cov[n_obs:, :n_obs]
        eta_tt = value_cov[n_obs:, n_obs:]

        delta_oo = self.discrepancy_kernel._covariance_with_params(
            self.X_obs,
            None,
            lengthscale=params.lengthscale,
            outputscale=params.sigma2_delta,
        )
        delta_to = self.discrepancy_kernel._covariance_with_params(
            target.X,
            self.X_obs,
            lengthscale=params.lengthscale,
            outputscale=params.sigma2_delta,
        )
        delta_tt = self.discrepancy_kernel._covariance_with_params(
            target.X,
            None,
            lengthscale=params.lengthscale,
            outputscale=params.sigma2_delta,
        )
        noise = params.nugget_variance * torch.eye(n_obs, dtype=self.dtype, device=self.device)
        cov_oo = eta_oo + delta_oo + noise
        cov_to = eta_to + delta_to
        cov_tt = eta_tt + delta_tt
        chol = stable_cholesky(cov_oo)
        residual = self.y_field[:, 0] - eta_obs
        alpha = torch.cholesky_solve(residual.reshape(-1, 1), chol)
        mean = eta_target + (cov_to @ alpha)[:, 0]
        covariance = cov_tt - cov_to @ torch.cholesky_solve(cov_to.T, chol)
        variance = torch.clamp(torch.diagonal(symmetrize(covariance)), min=0.0)
        if return_components:
            eta_covariance = eta_tt - eta_to @ torch.cholesky_solve(eta_to.T, chol)
            delta_covariance = delta_tt - delta_to @ torch.cholesky_solve(delta_to.T, chol)
            eta_variance = torch.clamp(torch.diagonal(symmetrize(eta_covariance)), min=0.0)
            delta_variance = torch.clamp(torch.diagonal(symmetrize(delta_covariance)), min=0.0)
            components = {
                "emulator": eta_variance,
                "delta": delta_variance,
                "emulator_delta_cross": variance - eta_variance - delta_variance,
                "nugget_variance": params.nugget_variance.reshape(()),
            }
            return mean, variance, components
        return mean, variance

    def predict_at_theta(
        self,
        theta: Tensor,
        X_new: Optional[Tensor] = None,
        observation_indices: Optional[Sequence[int] | Tensor] = None,
        observation_matrix: Optional[Tensor] = None,
    ) -> Tensor:
        """Return conditional mean for a full S-GaSP state, not theta alone."""
        if self.parameter_prior is None:
            raise RuntimeError("call fit() first")
        state = torch.as_tensor(theta, dtype=self.dtype, device=self.device).reshape(-1)
        if state.numel() != self.parameter_prior.spec.dim_state:
            raise ValueError("S-GaSP predict_at_theta requires a full posterior state; use predict_with_uncertainty")
        target = self._resolve_prediction_target(
            X_new=X_new,
            prediction_indices=observation_indices,
            prediction_matrix=observation_matrix,
        )
        mean, _ = self._state_prediction(
            state,
            target=target,
            interpolation_method="linear",
            allow_extrapolation=False,
        )
        return mean.reshape(-1, 1)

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
        if not self.is_fitted:
            raise RuntimeError("call fit() first")
        target = self._resolve_prediction_target(
            X_new=X_new,
            prediction_indices=prediction_indices,
            prediction_matrix=prediction_matrix,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        states = self._select_posterior_states(n_samples)
        mean_terms = []
        variance_terms = []
        emulator_variance_terms = []
        discrepancy_variance_terms = []
        cross_variance_terms = []
        nugget_terms = []
        for idx in range(states.shape[0]):
            mean_i, variance_i, components_i = self._state_prediction(
                states[idx],
                interpolation_method=interpolation_method,
                allow_extrapolation=allow_extrapolation,
                target=target,
                return_components=True,
            )
            mean_terms.append(mean_i)
            variance_terms.append(variance_i)
            emulator_variance_terms.append(components_i["emulator"])
            discrepancy_variance_terms.append(components_i["delta"])
            cross_variance_terms.append(components_i["emulator_delta_cross"])
            nugget_terms.append(components_i["nugget_variance"].expand_as(mean_i))

        mean_samples = torch.stack(mean_terms, dim=0)
        conditional_variance = torch.stack(variance_terms, dim=0)
        emulator_variance = torch.stack(emulator_variance_terms, dim=0)
        discrepancy_variance = torch.stack(discrepancy_variance_terms, dim=0)
        cross_variance = torch.stack(cross_variance_terms, dim=0)
        nugget_variance = torch.stack(nugget_terms, dim=0)
        result = self._summarize_prediction_tensors(
            mean_samples=mean_samples,
            residual_variance_samples=conditional_variance,
            variance_component_samples={
                "emulator": emulator_variance,
                "discrepancy": discrepancy_variance,
            },
            obs_noise_variance_samples=nugget_variance,
            include_obs_noise=include_obs_noise,
        )
        cross_mean = torch.mean(cross_variance.to(dtype=torch.float64), dim=0)
        emulator_mean = torch.mean(torch.clamp(emulator_variance.to(dtype=torch.float64), min=0.0), dim=0)
        discrepancy_mean = torch.mean(torch.clamp(discrepancy_variance.to(dtype=torch.float64), min=0.0), dim=0)
        result["var_emulator_discrepancy_cross"] = self._to_numpy(cross_mean)
        result["var_conditional_decomposed"] = self._to_numpy(
            torch.clamp(emulator_mean + discrepancy_mean + cross_mean, min=0.0)
        )
        result["var_nugget"] = self._to_numpy(torch.mean(nugget_variance.to(dtype=torch.float64), dim=0))
        result["std_nugget"] = self._to_numpy(torch.sqrt(torch.clamp(torch.as_tensor(result["var_nugget"]), min=0.0)))
        result["var_total_decomposed"] = result["var_total"]
        result["std_total_decomposed"] = result["std_total"]
        return result

    def discrepancy_posterior_with_uncertainty(
        self,
        X_new: Tensor,
        *,
        n_samples: Optional[int] = None,
    ) -> dict[str, np.ndarray]:
        if not self.is_fitted or self.parameter_prior is None:
            raise RuntimeError("call fit() first")
        x_target = as_2d_points(X_new, dtype=self.dtype, device=self.device)
        states = self._select_posterior_states(n_samples)
        mean_rows = []
        var_rows = []
        for state in states:
            params = self.parameter_prior.unpack(state)
            eta_obs, eta_cov = self.observation_adapter.value_posterior(params.theta, include_value_noise=False)
            eta_obs = eta_obs.reshape(self.observation_adapter.n_obs)
            eta_cov = symmetrize(eta_cov[: self.observation_adapter.n_obs, : self.observation_adapter.n_obs])
            delta_oo = self.discrepancy_kernel._covariance_with_params(
                self.X_obs,
                None,
                lengthscale=params.lengthscale,
                outputscale=params.sigma2_delta,
            )
            delta_to = self.discrepancy_kernel._covariance_with_params(
                x_target,
                self.X_obs,
                lengthscale=params.lengthscale,
                outputscale=params.sigma2_delta,
            )
            delta_tt = self.discrepancy_kernel._covariance_with_params(
                x_target,
                None,
                lengthscale=params.lengthscale,
                outputscale=params.sigma2_delta,
            )
            cov_oo = eta_cov + delta_oo + params.nugget_variance * torch.eye(
                self.observation_adapter.n_obs,
                dtype=self.dtype,
                device=self.device,
            )
            chol = stable_cholesky(cov_oo)
            residual = self.y_field[:, 0] - eta_obs
            alpha = torch.cholesky_solve(residual.reshape(-1, 1), chol)
            mean = (delta_to @ alpha)[:, 0]
            covariance = delta_tt - delta_to @ torch.cholesky_solve(delta_to.T, chol)
            mean_rows.append(mean)
            var_rows.append(torch.clamp(torch.diagonal(symmetrize(covariance)), min=0.0))
        return self._summarize_prediction_tensors(
            mean_samples=torch.stack(mean_rows, dim=0),
            residual_variance_samples=torch.stack(var_rows, dim=0),
            include_obs_noise=False,
        )

    def predict_discrepancy_with_uncertainty(
        self,
        X_new: Tensor,
        *,
        n_samples: Optional[int] = None,
    ) -> dict[str, np.ndarray]:
        """Alias for the marginal S-GaSP discrepancy posterior."""
        return self.discrepancy_posterior_with_uncertainty(
            X_new,
            n_samples=n_samples,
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
        result = self.predict_with_uncertainty(
            X_new,
            n_samples=n_samples,
            prediction_indices=prediction_indices,
            prediction_matrix=prediction_matrix,
            include_obs_noise=include_obs_noise,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        column_names = ["mean", "std_parameter", "std_emulator", "std_discrepancy", "std_total"]
        columns = np.column_stack(
            [
                np.asarray(result["mean"], dtype=float).reshape(-1),
                np.asarray(result["std_parameter"], dtype=float).reshape(-1),
                np.asarray(result["std_emulator"], dtype=float).reshape(-1),
                np.asarray(result["std_discrepancy"], dtype=float).reshape(-1),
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
            "SKOH(\n"
            f"  emulator={type(self.emulator).__name__},\n"
            f"  dim_theta={len(self.theta_prior)},\n"
            "  mode=slow_sgasp_joint_posterior,\n"
            "  emulator_uncertainty=modular_predictive,\n"
            f"  status={status}\n"
            ")"
        )
