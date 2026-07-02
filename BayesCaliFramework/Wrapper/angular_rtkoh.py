# -*- coding: utf-8 -*-
"""External wrapper for the single-kernel random-tangent orthogonality closure."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch

from BayesCaliFramework.Discrepancy import AngularRTKOHDiscrepancy
from BayesCaliFramework.Discrepancy.gp_kernel import symmetrize
from BayesCaliFramework.Inference import (
    AngularRTKOHSGASPRatioLikelihood,
    AngularRTKOHSGASPRatioPrior,
    OKOHCalibrationLikelihood,
    OKOHCalibrator,
    OKOHParameterPrior,
)
from BayesCaliFramework.Simulator.gp_training import FieldEmulator

from .okoh import OKOH

Tensor = torch.Tensor


class AngularRTKOH(OKOH):
    """
    OKOH wrapper with a low-cost single-kernel random-tangent closure.

    This class reuses the hierarchical OKOH inference pipeline and replaces only
    the discrepancy covariance construction. The closure approximates the
    expected hard-orthogonal projection correction

        E[ R_XZ M (M^T R_ZZ M)^+ M^T R_ZX ],

    using the emulator-induced Jacobian mean and covariance. The default
    angular closure works in the W-whitened tangent-coordinate space: it returns
    the hard OKOH projector when the Jacobian is deterministic, and otherwise
    spreads the rank-p projection budget over directions supported by the
    gradient posterior.

    Prediction is evaluated with the same joint Gaussian model used by the
    likelihood: emulator value covariance and the closed orthogonal discrepancy
    covariance are conditioned together on the observations.

    The default closure is deterministic and does not tune an orthogonality
    penalty strength.
    """

    def __init__(
        self,
        *,
        precision_eig_rtol: float = 1.0e-10,
        effective_dimension_rtol: float = 1.0e-8,
        use_quadrature_weights: bool = False,
        use_sgasp_scaling: bool = False,
        sgasp_scale_mode: str = "kernel",
        lambda_scale: Optional[float] = None,
        lambda_ratio_bounds: tuple[float, float] = (1e-4, 1e4),
        constraint_points: Optional[Tensor] = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.precision_eig_rtol = float(precision_eig_rtol)
        self.effective_dimension_rtol = float(effective_dimension_rtol)
        self.use_quadrature_weights = bool(use_quadrature_weights)
        self.use_sgasp_scaling = bool(use_sgasp_scaling)
        self.sgasp_scale_mode = str(sgasp_scale_mode).strip().lower()
        if self.sgasp_scale_mode not in {"kernel", "ratio"}:
            raise ValueError("sgasp_scale_mode must be 'kernel' or 'ratio'")
        self.lambda_scale = None if lambda_scale is None else float(lambda_scale)
        self.lambda_ratio_bounds = (float(lambda_ratio_bounds[0]), float(lambda_ratio_bounds[1]))
        self.constraint_points = (
            None
            if constraint_points is None
            else torch.as_tensor(constraint_points, dtype=self.dtype, device=self.device)
        )

    def fit_discrepancy(
        self,
        *,
        n_quadrature: Optional[int] = None,
        quadrature_points: Optional[Tensor] = None,
        quadrature_weights: Optional[Tensor] = None,
        seed: Optional[int] = None,
    ) -> Optional[AngularRTKOHDiscrepancy]:
        """Initialize the angular RTKOH single-kernel discrepancy."""
        if not self.use_discrepancy:
            self.discrepancy = None
            return None

        if quadrature_points is None:
            if isinstance(self.emulator, FieldEmulator):
                quadrature_points = self.X_field
            elif getattr(self.emulator, "x_train", None) is not None:
                x_all = torch.cat([self.emulator.x_train, self.X_field], dim=0)
                lower = torch.min(x_all, dim=0).values
                upper = torch.max(x_all, dim=0).values
                n_quad = (
                    int(n_quadrature)
                    if n_quadrature is not None
                    else max(64, 4 * self.X_field.shape[0], 8 * len(self.theta_prior))
                )
                if self.X_field.shape[1] == 1:
                    quadrature_points = torch.linspace(
                        float(lower.item()),
                        float(upper.item()),
                        n_quad,
                        dtype=self.dtype,
                        device=self.device,
                    ).reshape(-1, 1)
                else:
                    generator = torch.Generator(device="cpu")
                    if seed is not None:
                        generator.manual_seed(int(seed))
                    unit = torch.rand((n_quad, self.X_field.shape[1]), generator=generator, dtype=self.dtype)
                    quadrature_points = lower.unsqueeze(0) + (upper - lower).unsqueeze(0) * unit.to(self.device)

        self.discrepancy = AngularRTKOHDiscrepancy(
            dim_x=self.X_field.shape[1],
            dim_theta=len(self.theta_prior),
            observation_fn=self._observation_fn,
            observation_fn_batch=self.observation_adapter.mean_batch,
            geometry_posterior_batch_fn=self.observation_adapter.geometry_posterior_batch,
            config=self.discrepancy_config,
            projection_ridge=self.projection_ridge,
            pinv_rcond=self.pinv_rcond,
            precision_eig_rtol=self.precision_eig_rtol,
            effective_dimension_rtol=self.effective_dimension_rtol,
            use_quadrature_weights=self.use_quadrature_weights,
            use_sgasp_scaling=self.use_sgasp_scaling,
            sgasp_scale_mode=self.sgasp_scale_mode,
            lambda_scale=self.lambda_scale,
            constraint_points=self.constraint_points,
        ).initialize_hierarchical(
            X=self.X_field,
            y=self.y_field,
            obs_noise_var=self.obs_noise_var,
            n_quadrature=n_quadrature,
            quadrature_points=quadrature_points,
            quadrature_weights=quadrature_weights,
            projection_ridge=self.projection_ridge,
            seed=seed,
        )
        return self.discrepancy

    def fit(
        self,
        *,
        n_quadrature: Optional[int] = None,
        quadrature_points: Optional[Tensor] = None,
        quadrature_weights: Optional[Tensor] = None,
        n_particles: int = 500,
        n_mh_steps: int = 20,
        initial_beta: float = 0.2,
        target_cov: float = 1.0,
        adapt_beta: bool = True,
        proposal_type: str = "hybrid_mixture",
        mcmc_verbose: bool = False,
        seed: Optional[int] = None,
    ) -> "AngularRTKOH":
        if not (self.use_sgasp_scaling and self.sgasp_scale_mode == "ratio"):
            return super().fit(
                n_quadrature=n_quadrature,
                quadrature_points=quadrature_points,
                quadrature_weights=quadrature_weights,
                n_particles=n_particles,
                n_mh_steps=n_mh_steps,
                initial_beta=initial_beta,
                target_cov=target_cov,
                adapt_beta=adapt_beta,
                proposal_type=proposal_type,
                mcmc_verbose=mcmc_verbose,
                seed=seed,
            )

        self.fit_discrepancy(
            n_quadrature=n_quadrature,
            quadrature_points=quadrature_points,
            quadrature_weights=quadrature_weights,
            seed=seed,
        )
        if self.discrepancy is None:
            raise RuntimeError("AngularRTKOH currently requires use_discrepancy=True")

        self.parameter_prior = AngularRTKOHSGASPRatioPrior(
            theta_prior=self.theta_prior,
            lambda_ratio_bounds=self.lambda_ratio_bounds,
            obs_noise_var=float(self.obs_noise_var),
            n_observations=int(self.X_field.shape[0]),
            dtype=self.dtype,
            device=self.device,
        )
        self.likelihood = AngularRTKOHSGASPRatioLikelihood(
            discrepancy=self.discrepancy,
            parameter_prior=self.parameter_prior,
        )
        self.calibrator = OKOHCalibrator(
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

    def _using_sgasp_ratio_hierarchy(self) -> bool:
        return bool(self.use_sgasp_scaling and self.sgasp_scale_mode == "ratio")

    def _default_lambda_ratio(self) -> Tensor:
        if not self._using_sgasp_ratio_hierarchy() or self.calibrator is None:
            raise RuntimeError("lambda ratio samples are only available in S-GaSP ratio mode")
        samples = self.calibrator.get_samples()
        return torch.median(torch.exp(samples[:, self.parameter_prior.dim_theta])).to(
            dtype=self.dtype,
            device=self.device,
        )

    def discrepancy_hyperparameters(self) -> Optional[dict]:
        if self._using_sgasp_ratio_hierarchy() and self.calibrator is not None and self.parameter_prior is not None:
            if self.discrepancy is None:
                return None
            result = self.discrepancy.hyperparameters()
            state_samples = self.calibrator.get_samples()
            lambda_samples = torch.exp(state_samples[:, self.parameter_prior.dim_theta])
            outputscale_samples = self.calibrator.get_outputscale_samples()
            result.update(
                {
                    "sgasp_scale_mode": "ratio",
                    "lambda_ratio_posterior_mean": float(torch.mean(lambda_samples).detach().cpu().item()),
                    "lambda_ratio_posterior_median": float(torch.median(lambda_samples).detach().cpu().item()),
                    "lambda_ratio_prior_lower": float(self.parameter_prior.lambda_ratio_bounds[0]),
                    "lambda_ratio_prior_upper": float(self.parameter_prior.lambda_ratio_bounds[1]),
                    "outputscale_semantics": "sigma0^2 / (n * lambda_ratio)",
                    "outputscale_posterior_mean": float(torch.mean(outputscale_samples).detach().cpu().item()),
                    "outputscale_posterior_median": float(torch.median(outputscale_samples).detach().cpu().item()),
                }
            )
            return result
        result = super().discrepancy_hyperparameters()
        if result is None:
            return None
        return result

    def _state_prediction(
        self,
        state: Tensor,
        *,
        target,
        interpolation_method: str,
        allow_extrapolation: bool,
        return_components: bool = False,
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, dict[str, Tensor]]:
        if self.parameter_prior is None or self.discrepancy is None:
            raise RuntimeError("call fit() before prediction")
        params = self.parameter_prior.unpack(state)
        posterior, n_target = self.observation_adapter.joint_geometry_posterior(
            params.theta,
            X_target=target.X,
            jacobian_points=self.discrepancy.quadrature_points,
            target_observation_indices=target.observation_indices,
            target_observation_matrix=target.observation_matrix,
            target_use_full_field=target.use_full_field,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
            include_value_noise=False,
        )
        n_obs = self.observation_adapter.n_obs
        value_mean = torch.as_tensor(posterior.value_mean, dtype=self.dtype, device=self.device).reshape(
            n_obs + n_target
        )
        value_cov = symmetrize(torch.as_tensor(posterior.value_covariance, dtype=self.dtype, device=self.device))
        jacobian_mean = torch.as_tensor(posterior.jacobian_mean, dtype=self.dtype, device=self.device)
        jacobian_covariance = symmetrize(
            torch.as_tensor(posterior.jacobian_covariance, dtype=self.dtype, device=self.device)
        )

        eta_obs = value_mean[:n_obs]
        eta_target = value_mean[n_obs:]
        eta_oo = value_cov[:n_obs, :n_obs]
        eta_to = value_cov[n_obs:, :n_obs]
        eta_tt = value_cov[n_obs:, n_obs:]

        all_points = torch.cat([self.X_obs, target.X], dim=0)
        k_all_unit = self.discrepancy.projected_correlation_given_geometry(
            all_points,
            jacobian_mean=jacobian_mean,
            jacobian_covariance=jacobian_covariance,
        )
        k_oo_unit = k_all_unit[:n_obs, :n_obs]
        k_to_unit = k_all_unit[n_obs : n_obs + n_target, :n_obs]
        k_tt_unit = k_all_unit[n_obs : n_obs + n_target, n_obs : n_obs + n_target]

        sigma2 = params.outputscale.reshape(()).clamp_min(torch.finfo(self.dtype).tiny)
        noise = float(self.obs_noise_var) * torch.eye(n_obs, dtype=self.dtype, device=self.device)
        cov_oo = symmetrize(eta_oo + sigma2 * k_oo_unit + noise)
        cov_to = eta_to + sigma2 * k_to_unit
        cov_tt = symmetrize(eta_tt + sigma2 * k_tt_unit)
        chol = AngularRTKOHDiscrepancy._stable_cholesky(cov_oo)
        residual = self.y_field[:, 0] - eta_obs
        alpha = torch.cholesky_solve(residual.reshape(-1, 1), chol)
        mean = eta_target + (cov_to @ alpha)[:, 0]
        covariance = symmetrize(cov_tt - cov_to @ torch.cholesky_solve(cov_to.T, chol))
        variance = torch.clamp(torch.diagonal(covariance), min=0.0)
        if not return_components:
            return mean, variance

        eta_covariance = symmetrize(eta_tt - eta_to @ torch.cholesky_solve(eta_to.T, chol))
        delta_to = sigma2 * k_to_unit
        delta_tt = symmetrize(sigma2 * k_tt_unit)
        delta_covariance = symmetrize(delta_tt - delta_to @ torch.cholesky_solve(delta_to.T, chol))
        eta_variance = torch.clamp(torch.diagonal(eta_covariance), min=0.0)
        delta_variance = torch.clamp(torch.diagonal(delta_covariance), min=0.0)
        components = {
            "emulator": eta_variance,
            "delta": delta_variance,
            "emulator_delta_cross": variance - eta_variance - delta_variance,
        }
        return mean, variance, components

    def predict_at_theta(
        self,
        theta: Tensor,
        X_new: Optional[Tensor] = None,
        observation_indices: Optional[Sequence[int] | Tensor] = None,
        observation_matrix: Optional[Tensor] = None,
        outputscale: Optional[Tensor | float] = None,
    ) -> Tensor:
        if self.parameter_prior is None:
            raise RuntimeError("call fit() before prediction")
        theta_tensor = torch.as_tensor(theta, dtype=self.dtype, device=self.device).reshape(-1)
        if theta_tensor.numel() == self.parameter_prior.dim_state:
            state = theta_tensor
        else:
            if theta_tensor.numel() != self.parameter_prior.dim_theta:
                raise ValueError("theta dimension mismatch")
            if self._using_sgasp_ratio_hierarchy():
                lambda_ratio = self._default_lambda_ratio() if outputscale is None else torch.as_tensor(
                    outputscale,
                    dtype=self.dtype,
                    device=self.device,
                ).reshape(())
                state = torch.cat([theta_tensor, torch.log(lambda_ratio).reshape(1)])
            else:
                active_outputscale = self._default_outputscale() if outputscale is None else torch.as_tensor(
                    outputscale,
                    dtype=self.dtype,
                    device=self.device,
                ).reshape(())
                state = torch.cat([theta_tensor, torch.log(active_outputscale).reshape(1)])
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
        if not self.is_fitted or self.calibrator is None or self.discrepancy is None:
            raise RuntimeError("call fit() before prediction")
        target = self._resolve_prediction_target(
            X_new=X_new,
            prediction_indices=prediction_indices,
            prediction_matrix=prediction_matrix,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        states = self._select_posterior_samples(n_samples)
        mean_terms = []
        variance_terms = []
        emulator_variance_terms = []
        discrepancy_variance_terms = []
        cross_variance_terms = []
        for idx in range(states.shape[0]):
            mean_i, variance_i, components_i = self._state_prediction(
                states[idx],
                target=target,
                interpolation_method=interpolation_method,
                allow_extrapolation=allow_extrapolation,
                return_components=True,
            )
            mean_terms.append(mean_i)
            variance_terms.append(variance_i)
            emulator_variance_terms.append(components_i["emulator"])
            discrepancy_variance_terms.append(components_i["delta"])
            cross_variance_terms.append(components_i["emulator_delta_cross"])

        mean_samples = torch.stack(mean_terms, dim=0)
        conditional_variance = torch.stack(variance_terms, dim=0)
        emulator_variance = torch.stack(emulator_variance_terms, dim=0)
        discrepancy_variance = torch.stack(discrepancy_variance_terms, dim=0)
        cross_variance = torch.stack(cross_variance_terms, dim=0)
        result = self._summarize_prediction_tensors(
            mean_samples=mean_samples,
            residual_variance_samples=conditional_variance,
            include_obs_noise=include_obs_noise,
        )
        emulator_mean = torch.mean(torch.clamp(emulator_variance.to(dtype=torch.float64), min=0.0), dim=0)
        discrepancy_mean = torch.mean(torch.clamp(discrepancy_variance.to(dtype=torch.float64), min=0.0), dim=0)
        cross_mean = torch.mean(cross_variance.to(dtype=torch.float64), dim=0)
        result["var_emulator"] = self._to_numpy(emulator_mean)
        result["var_discrepancy"] = self._to_numpy(discrepancy_mean)
        result["var_delta"] = result["var_discrepancy"]
        result["var_conditional"] = self._to_numpy(torch.clamp(torch.mean(conditional_variance, dim=0), min=0.0))
        result["var_emulator_discrepancy_cross"] = self._to_numpy(cross_mean)
        result["std_emulator"] = self._to_numpy(torch.sqrt(torch.clamp(emulator_mean, min=0.0)))
        result["std_discrepancy"] = self._to_numpy(torch.sqrt(torch.clamp(discrepancy_mean, min=0.0)))
        result["std_delta"] = result["std_discrepancy"]
        result["std_conditional"] = self._to_numpy(
            torch.sqrt(torch.clamp(torch.mean(conditional_variance, dim=0), min=0.0))
        )
        return result

    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted else "not fitted"
        return (
            "AngularRTKOH(\n"
            f"  emulator={type(self.emulator).__name__},\n"
            f"  dim_theta={len(self.theta_prior)},\n"
            "  closure=angular_second_moment,\n"
            f"  status={status}\n"
            ")"
        )
