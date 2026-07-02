# -*- coding: utf-8 -*-
"""模块化 KOH 外部封装。

=== 接口说明 ===

KOH(
    emulator,           # 已训练的模拟器代理（ScalarEmulator 或 FieldEmulator）
    theta_prior,        # θ 先验：[(下界, 上界), ...] 列表，或 ThetaPrior / PriorConfig 序列
    y_field,            # 现场观测值，形状 [n_obs] 或 [n_obs, 1]
    X_obs,              # 现场观测坐标，形状 [n_obs, dim_x]；KOH discrepancy 定义在 x 空间上，必须提供
    obs_noise_var,      # 观测噪声方差 σ²_ε（标量）
    discrepancy_config, # KOHDiscrepancyConfig：指定 discrepancy GP 的核函数、ARD 等；None 则用默认值
    use_discrepancy,    # False 时退化为纯模拟器校准（无 discrepancy 项）
)

fit(
    n_theta_samples,         # EB 超参数估计时从 θ 先验采样的数量（用于积分掉 θ）
    discrepancy_restarts,    # discrepancy GP 超参数优化的多起点重启次数
    discrepancy_adam_steps,  # Adam 预热步数
    discrepancy_lbfgs_steps, # L-BFGS 精化步数（0 表示跳过）
    n_particles,             # TMCMC 粒子数
    n_mh_steps,              # 每个 TMCMC 温度层的 MH 步数
    initial_beta,            # TMCMC 初始逆温度 β₀
    target_cov,              # 自适应 β 的目标 ESS/粒子数比（≈ 协方差缩放目标）
    adapt_beta,              # 是否自适应调整 β（True 推荐）
    proposal_type,           # MH 提议类型："hybrid_mixture" / "random_walk" 等
    seed,                    # 随机种子（同时设置 torch 和 numpy）
)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch

from BayesCaliFramework.Discrepancy import KOHDiscrepancy, KOHDiscrepancyConfig
from BayesCaliFramework.Discrepancy.gp_kernel import as_2d_points
from BayesCaliFramework.Inference import (
    KOHCalibrationLikelihood,
    KOHCalibrator,
    PriorConfig,
    SimulatorObservationAdapter,
    ThetaPrior,
)
from BayesCaliFramework.Simulator.gp_training import FieldEmulator, ScalarEmulator

Tensor = torch.Tensor


@dataclass
class _KOHPredictionTarget:
    X: Tensor
    observation_indices: Optional[Tensor] = None
    observation_matrix: Optional[Tensor] = None
    use_full_field: bool = False


class KOH:
    """
    Modular Kennedy-O'Hagan calibration.

    ``propagate_emulator_uncertainty=True`` keeps the simulator emulator as a
    latent Gaussian process in discrepancy empirical Bayes, theta likelihood
    evaluation, and posterior prediction.  Prediction uses the joint Gaussian
    conditioning of simulator values and discrepancy values at observation and
    target locations.  Set ``propagate_emulator_uncertainty=False`` to recover
    the classical modular plug-in mean baseline.
    """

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
        propagate_emulator_uncertainty: bool = True,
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

        self.X_obs = None if X_obs is None else torch.as_tensor(X_obs, dtype=self.dtype, device=self.device)
        if self.X_obs is not None and self.X_obs.ndim == 1:
            self.X_obs = self.X_obs.reshape(-1, 1)
        self.X_field = self.X_obs
        self.H_obs = None if H_obs is None else torch.as_tensor(H_obs, dtype=self.dtype, device=self.device)
        self.observation_matrix = self.H_obs
        self.obs_noise_var = float(obs_noise_var)
        self.observation_indices = observation_indices
        self.discrepancy_config = (
            KOHDiscrepancyConfig(dtype=self.dtype, device=self.device)
            if discrepancy_config is None
            else discrepancy_config
        )
        self.use_discrepancy = bool(use_discrepancy)
        self.propagate_emulator_uncertainty = bool(propagate_emulator_uncertainty)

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

        self.discrepancy: Optional[KOHDiscrepancy] = None
        self.likelihood: Optional[KOHCalibrationLikelihood] = None
        self.calibrator: Optional[KOHCalibrator] = None
        self.is_fitted = False

    def _emulator_observation_moments(self, theta_samples: Tensor) -> tuple[Tensor, Optional[Tensor]]:
        theta_samples = torch.as_tensor(theta_samples, dtype=self.dtype, device=self.device)
        if not self.propagate_emulator_uncertainty:
            return self.observation_adapter.mean_batch(theta_samples), None
        means = []
        covariances = []
        for idx in range(theta_samples.shape[0]):
            mean, covariance = self.observation_adapter.value_posterior(
                theta_samples[idx],
                include_value_noise=False,
            )
            means.append(mean.reshape(self.observation_adapter.n_obs))
            covariances.append(covariance[: self.observation_adapter.n_obs, : self.observation_adapter.n_obs])
        return torch.stack(means, dim=0), torch.stack(covariances, dim=0)

    @staticmethod
    def _build_prior(
        theta_prior: ThetaPrior | Sequence[PriorConfig] | Sequence[tuple[float, float]],
    ) -> ThetaPrior:
        if isinstance(theta_prior, ThetaPrior):
            return theta_prior
        items = list(theta_prior)
        if len(items) == 0:
            raise ValueError("theta_prior 不能为空")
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
    ) -> _KOHPredictionTarget:
        supplied_operator = sum(item is not None for item in (prediction_indices, prediction_matrix))
        if supplied_operator > 1:
            raise ValueError("prediction_indices and prediction_matrix cannot both be supplied")

        default_points = None if self.X_obs is None else as_2d_points(self.X_obs, dtype=self.dtype, device=self.device)
        if isinstance(self.emulator, ScalarEmulator):
            if prediction_indices is not None or prediction_matrix is not None:
                raise ValueError("ScalarEmulator predictions must be specified by X_new")
            if X_new is None:
                if default_points is None:
                    raise ValueError("ScalarEmulator prediction requires X_new or observed coordinates")
                return _KOHPredictionTarget(X=default_points)
            return _KOHPredictionTarget(X=as_2d_points(X_new, dtype=self.dtype, device=self.device))

        if prediction_indices is not None:
            indices = torch.as_tensor(prediction_indices, dtype=torch.long, device=self.device).reshape(-1)
            if self.emulator.field_points is not None:
                points = self.emulator.field_points.to(dtype=self.dtype, device=self.device).index_select(0, indices)
            elif default_points is not None and default_points.shape[0] == self.emulator.field_dim:
                points = default_points.index_select(0, indices)
            else:
                raise ValueError("prediction_indices require FieldEmulator.field_points or a full default grid")
            return _KOHPredictionTarget(X=points, observation_indices=indices)

        if prediction_matrix is not None:
            if X_new is None:
                raise ValueError("prediction_matrix requires matching X_new coordinates for discrepancy prediction")
            matrix = torch.as_tensor(prediction_matrix, dtype=self.dtype, device=self.device)
            if matrix.ndim != 2 or matrix.shape[1] != self.emulator.field_dim:
                raise ValueError("prediction_matrix must have shape [n_pred, field_dim]")
            points = as_2d_points(X_new, dtype=self.dtype, device=self.device)
            if matrix.shape[0] != points.shape[0]:
                raise ValueError("prediction_matrix row count must match X_new")
            return _KOHPredictionTarget(X=points, observation_matrix=matrix)

        if X_new is not None:
            points = as_2d_points(X_new, dtype=self.dtype, device=self.device)
            matrix = self.emulator.build_interpolation_matrix(
                points,
                method=interpolation_method,  # type: ignore[arg-type]
                allow_extrapolation=allow_extrapolation,
            )
            return _KOHPredictionTarget(X=points, observation_matrix=matrix)

        if self.emulator.field_points is not None:
            return _KOHPredictionTarget(
                X=self.emulator.field_points.to(dtype=self.dtype, device=self.device),
                use_full_field=True,
            )
        if default_points is not None and default_points.shape[0] == self.emulator.field_dim:
            return _KOHPredictionTarget(X=default_points, use_full_field=True)
        raise ValueError("FieldEmulator prediction requires X_new, field_points, indices, or a matrix")

    def _emulator_mean_at_target(self, theta: Tensor, target: _KOHPredictionTarget) -> Tensor:
        theta = torch.as_tensor(theta, dtype=self.dtype, device=self.device).reshape(-1)
        if isinstance(self.emulator, ScalarEmulator):
            return self.emulator.mean(target.X, theta).reshape(-1, 1)
        if target.use_full_field:
            return self.emulator.mean_field(theta).reshape(-1, 1)
        if target.observation_indices is not None:
            return self.emulator.predict_observations(
                theta,
                observation_indices=target.observation_indices,
            ).reshape(-1, 1)
        if target.observation_matrix is not None:
            return self.emulator.predict_observations(
                theta,
                observation_matrix=target.observation_matrix,
            ).reshape(-1, 1)
        return self.emulator.predict_at_points(theta, target_points=target.X).reshape(-1, 1)

    def _emulator_mean_batch_at_target(self, theta_batch: Tensor, target: _KOHPredictionTarget) -> Tensor:
        theta_batch = torch.as_tensor(theta_batch, dtype=self.dtype, device=self.device)
        if theta_batch.ndim == 1:
            theta_batch = theta_batch.reshape(1, -1)
        if isinstance(self.emulator, ScalarEmulator):
            values = self.emulator.predict_grid(target.X, theta_batch, return_std=False)
            return values.reshape(theta_batch.shape[0], -1)
        if target.use_full_field:
            return self.emulator.mean_field(theta_batch).reshape(theta_batch.shape[0], -1)
        if target.observation_indices is not None:
            return self.emulator.predict_observations(
                theta_batch,
                observation_indices=target.observation_indices,
            ).reshape(theta_batch.shape[0], -1)
        if target.observation_matrix is not None:
            return self.emulator.predict_observations(
                theta_batch,
                observation_matrix=target.observation_matrix,
            ).reshape(theta_batch.shape[0], -1)
        return self.emulator.predict_at_points(theta_batch, target_points=target.X).reshape(theta_batch.shape[0], -1)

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
        variance_component_samples: Optional[dict[str, Tensor]] = None,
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
        var_conditional = torch.mean(torch.clamp(residual_variance_samples, min=0.0), dim=0)
        var_obs_noise = (
            torch.full_like(var_parameter, float(self.obs_noise_var))
            if include_obs_noise
            else torch.zeros_like(var_parameter)
        )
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
        elif "delta" in component_variances:
            result["var_discrepancy"] = result["var_delta"]
            result["std_discrepancy"] = result["std_delta"]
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
        var_decomposed_total = torch.clamp(var_parameter_emulator + var_discrepancy + var_obs_noise.cpu(), min=0.0)
        result["var_parameter_emulator"] = self._to_numpy(var_parameter_emulator)
        result["std_parameter_emulator"] = self._to_numpy(torch.sqrt(var_parameter_emulator))
        result["var_total_decomposed"] = self._to_numpy(var_decomposed_total)
        result["std_total_decomposed"] = self._to_numpy(torch.sqrt(var_decomposed_total))
        return result

    def fit_discrepancy(
        self,
        *,
        n_theta_samples: int = 200,
        n_restarts: int = 4,
        adam_steps: int = 180,
        lbfgs_steps: int = 40,
        seed: Optional[int] = None,
    ) -> Optional[KOHDiscrepancy]:
        """通过 theta-prior-integrated EB 估计 discrepancy 超参数。"""
        if not self.use_discrepancy:
            self.discrepancy = None
            return None
        if self.X_obs is None:
            raise ValueError("KOH discrepancy 定义在 x 空间上，因此需要 X_obs")

        theta_samples = self.theta_prior.sample_torch(
            n_theta_samples,
            dtype=self.dtype,
            device=self.device,
        )
        eta_samples, eta_cov_samples = self._emulator_observation_moments(theta_samples)
        self.discrepancy = KOHDiscrepancy(
            dim_x=self.X_obs.shape[1],
            config=self.discrepancy_config,
        ).fit_empirical_bayes(
            X=self.X_obs,
            y=self.y_field,
            eta_samples=eta_samples,
            eta_cov_samples=eta_cov_samples,
            obs_noise_var=self.obs_noise_var,
            n_restarts=n_restarts,
            adam_steps=adam_steps,
            lbfgs_steps=lbfgs_steps,
            seed=seed,
        )
        return self.discrepancy

    def fit(
        self,
        *,
        n_theta_samples: int = 200,
        discrepancy_restarts: int = 4,
        discrepancy_adam_steps: int = 180,
        discrepancy_lbfgs_steps: int = 40,
        n_particles: int = 500,
        n_mh_steps: int = 20,
        initial_beta: float = 0.2,
        target_cov: float = 1.0,
        adapt_beta: bool = True,
        proposal_type: str = "hybrid_mixture",
        mcmc_verbose: bool = False,
        seed: Optional[int] = None,
    ) -> "KOH":
        """运行完整模块化 KOH。"""
        self.fit_discrepancy(
            n_theta_samples=n_theta_samples,
            n_restarts=discrepancy_restarts,
            adam_steps=discrepancy_adam_steps,
            lbfgs_steps=discrepancy_lbfgs_steps,
            seed=seed,
        )
        self.likelihood = KOHCalibrationLikelihood(
            observation_adapter=self.observation_adapter,
            y_field=self.y_field,
            discrepancy=self.discrepancy,
            obs_noise_var=self.obs_noise_var,
            include_discrepancy=self.use_discrepancy,
            include_emulator_uncertainty=self.propagate_emulator_uncertainty,
        )
        self.calibrator = KOHCalibrator(
            likelihood=self.likelihood,
            theta_prior=self.theta_prior,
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
            raise RuntimeError("请先调用 fit()")
        return self.calibrator.get_samples_numpy()

    def posterior_summary(self) -> dict:
        if not self.is_fitted or self.calibrator is None:
            raise RuntimeError("请先调用 fit()")
        summary = dict(self.calibrator.summary_dict())
        return {key: value for key, value in summary.items() if not (key.endswith("ci_lower") or key.endswith("ci_upper"))}

    def discrepancy_hyperparameters(self) -> Optional[dict]:
        if self.discrepancy is None:
            return None
        return self.discrepancy.hyperparameters()

    def predict_at_theta(
        self,
        theta: Tensor,
        X_new: Optional[Tensor] = None,
        observation_indices: Optional[Sequence[int] | Tensor] = None,
        observation_matrix: Optional[Tensor] = None,
    ) -> Tensor:
        """返回给定 theta 下的条件后验预测均值。"""
        if not self.is_fitted:
            raise RuntimeError("请先调用 fit()")
        target = self._resolve_prediction_target(
            X_new=X_new,
            prediction_indices=observation_indices,
            prediction_matrix=observation_matrix,
        )
        theta = torch.as_tensor(theta, dtype=self.dtype, device=self.device)
        if self.propagate_emulator_uncertainty:
            mean, _ = self._conditional_prediction_with_emulator_uncertainty(
                theta,
                target=target,
                interpolation_method="linear",
                allow_extrapolation=False,
            )
            return mean.reshape(-1, 1)
        eta = self._emulator_mean_at_target(theta, target)
        if self.discrepancy is None:
            return eta
        residual = self.y_field - self.observation_adapter.mean(theta)
        delta_mean, _ = self.discrepancy.predict(
            self.X_obs,
            residual,
            target.X,
            self.obs_noise_var,
        )
        return eta + delta_mean

    def _conditional_prediction_with_emulator_uncertainty(
        self,
        theta: Tensor,
        *,
        target,
        interpolation_method: str,
        allow_extrapolation: bool,
        return_components: bool = False,
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, dict[str, Tensor]]:
        value_mean, value_covariance, n_target = self.observation_adapter.joint_value_posterior(
            theta,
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
        value_cov = 0.5 * (value_covariance + value_covariance.T)
        eta_obs = value_mean[:n_obs]
        eta_target = value_mean[n_obs:]
        eta_oo = value_cov[:n_obs, :n_obs]
        eta_to = value_cov[n_obs:, :n_obs]
        eta_tt = value_cov[n_obs:, n_obs:]

        if self.discrepancy is None:
            delta_obs_mean = torch.zeros(n_obs, dtype=self.dtype, device=self.device)
            delta_target_mean = torch.zeros(n_target, dtype=self.dtype, device=self.device)
            delta_oo = torch.zeros(n_obs, n_obs, dtype=self.dtype, device=self.device)
            delta_to = torch.zeros(n_target, n_obs, dtype=self.dtype, device=self.device)
            delta_tt = torch.zeros(n_target, n_target, dtype=self.dtype, device=self.device)
        else:
            delta_obs_mean = self.discrepancy.mean(self.X_obs)[:, 0]
            delta_target_mean = self.discrepancy.mean(target.X)[:, 0]
            delta_oo = self.discrepancy.covariance(self.X_obs)
            delta_to = self.discrepancy.covariance(target.X, self.X_obs)
            delta_tt = self.discrepancy.covariance(target.X)

        obs_mean = eta_obs + delta_obs_mean
        target_mean = eta_target + delta_target_mean
        noise = self.obs_noise_var * torch.eye(n_obs, dtype=self.dtype, device=self.device)
        cov_oo = eta_oo + delta_oo + noise
        cov_to = eta_to + delta_to
        cov_tt = eta_tt + delta_tt
        chol = KOHDiscrepancy._stable_cholesky(cov_oo)
        residual = self.y_field[:, 0] - obs_mean
        alpha = torch.cholesky_solve(residual.reshape(-1, 1), chol)
        mean = target_mean + (cov_to @ alpha)[:, 0]
        covariance = cov_tt - cov_to @ torch.cholesky_solve(cov_to.T, chol)
        variance = torch.clamp(torch.diagonal(0.5 * (covariance + covariance.T)), min=0.0)
        if return_components:
            eta_covariance = eta_tt - eta_to @ torch.cholesky_solve(eta_to.T, chol)
            delta_covariance = delta_tt - delta_to @ torch.cholesky_solve(delta_to.T, chol)
            eta_variance = torch.clamp(
                torch.diagonal(0.5 * (eta_covariance + eta_covariance.T)),
                min=0.0,
            )
            delta_variance = torch.clamp(
                torch.diagonal(0.5 * (delta_covariance + delta_covariance.T)),
                min=0.0,
            )
            components = {
                "emulator": eta_variance,
                "delta": delta_variance,
                "emulator_delta_cross": variance - eta_variance - delta_variance,
            }
            return mean, variance, components
        return mean, variance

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
        """传播 theta 后验和条件 discrepancy 后验。"""
        if not self.is_fitted or self.calibrator is None:
            raise RuntimeError("请先调用 fit()")
        target = self._resolve_prediction_target(
            X_new=X_new,
            prediction_indices=prediction_indices,
            prediction_matrix=prediction_matrix,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        samples = self._select_posterior_samples(n_samples)
        if self.propagate_emulator_uncertainty:
            mean_terms = []
            variance_terms = []
            emulator_variance_terms = []
            discrepancy_variance_terms = []
            cross_variance_terms = []
            for idx in range(samples.shape[0]):
                mean_i, variance_i, components_i = self._conditional_prediction_with_emulator_uncertainty(
                    samples[idx],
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

            mean_samples = torch.stack(mean_terms, dim=0)
            conditional_variance = torch.stack(variance_terms, dim=0)
            emulator_variance = torch.stack(emulator_variance_terms, dim=0)
            discrepancy_variance = torch.stack(discrepancy_variance_terms, dim=0)
            cross_variance = torch.stack(cross_variance_terms, dim=0)
            result = self._summarize_prediction_tensors(
                mean_samples=mean_samples,
                residual_variance_samples=conditional_variance,
                variance_component_samples={
                    "emulator": emulator_variance,
                    "discrepancy": discrepancy_variance,
                },
                include_obs_noise=include_obs_noise,
            )
            cross_mean = torch.mean(cross_variance.to(dtype=torch.float64), dim=0)
            emulator_mean = torch.mean(torch.clamp(emulator_variance.to(dtype=torch.float64), min=0.0), dim=0)
            discrepancy_mean = torch.mean(torch.clamp(discrepancy_variance.to(dtype=torch.float64), min=0.0), dim=0)
            result["var_emulator_discrepancy_cross"] = self._to_numpy(cross_mean)
            result["var_conditional_decomposed"] = self._to_numpy(
                torch.clamp(emulator_mean + discrepancy_mean + cross_mean, min=0.0)
            )
            result["var_total_decomposed"] = result["var_total"]
            result["std_total_decomposed"] = result["std_total"]
            return result
        eta = self._emulator_mean_batch_at_target(samples, target)
        if self.discrepancy is None:
            delta_mean = torch.zeros_like(eta)
            delta_var = torch.zeros_like(eta)
        else:
            residuals = self.y_field[:, 0].reshape(1, -1) - self.observation_adapter.mean_batch(samples)
            delta_mean, delta_var = self.discrepancy.predict_batch(
                self.X_obs,
                residuals,
                target.X,
                self.obs_noise_var,
            )
        return self._summarize_prediction_tensors(
            mean_samples=eta + delta_mean,
            residual_variance_samples=delta_var,
            variance_component_samples={
                "emulator": torch.zeros_like(delta_var),
                "discrepancy": delta_var,
            },
            include_obs_noise=include_obs_noise,
        )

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
        """Return the marginal posterior of the KOH discrepancy component."""
        if not self.is_fitted or self.calibrator is None:
            raise RuntimeError("璇峰厛璋冪敤 fit()")
        target = self._resolve_prediction_target(
            X_new=X_new,
            prediction_indices=prediction_indices,
            prediction_matrix=prediction_matrix,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        samples = self._select_posterior_samples(n_samples)
        if self.discrepancy is None:
            zeros = torch.zeros(samples.shape[0], target.X.shape[0], dtype=self.dtype, device=self.device)
            return self._summarize_prediction_tensors(
                mean_samples=zeros,
                residual_variance_samples=zeros,
                variance_component_samples={"discrepancy": zeros},
                include_obs_noise=False,
            )

        if self.propagate_emulator_uncertainty:
            mean_terms = []
            variance_terms = []
            for idx in range(samples.shape[0]):
                value_mean, value_covariance, n_target = self.observation_adapter.joint_value_posterior(
                    samples[idx],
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
                value_cov = 0.5 * (value_covariance + value_covariance.T)
                eta_obs = value_mean[:n_obs]
                eta_oo = value_cov[:n_obs, :n_obs]

                delta_obs_mean = self.discrepancy.mean(self.X_obs)[:, 0]
                delta_target_mean = self.discrepancy.mean(target.X)[:, 0]
                delta_oo = self.discrepancy.covariance(self.X_obs)
                delta_to = self.discrepancy.covariance(target.X, self.X_obs)
                delta_tt = self.discrepancy.covariance(target.X)

                noise = self.obs_noise_var * torch.eye(n_obs, dtype=self.dtype, device=self.device)
                cov_oo = eta_oo + delta_oo + noise
                chol = KOHDiscrepancy._stable_cholesky(cov_oo)
                residual = self.y_field[:, 0] - eta_obs - delta_obs_mean
                alpha = torch.cholesky_solve(residual.reshape(-1, 1), chol)
                mean = delta_target_mean + (delta_to @ alpha)[:, 0]
                covariance = delta_tt - delta_to @ torch.cholesky_solve(delta_to.T, chol)
                mean_terms.append(mean)
                variance_terms.append(
                    torch.clamp(torch.diagonal(0.5 * (covariance + covariance.T)), min=0.0)
                )
            mean_samples = torch.stack(mean_terms, dim=0)
            variance_samples = torch.stack(variance_terms, dim=0)
        else:
            residuals = self.y_field[:, 0].reshape(1, -1) - self.observation_adapter.mean_batch(samples)
            mean_samples, variance_samples = self.discrepancy.predict_batch(
                self.X_obs,
                residuals,
                target.X,
                self.obs_noise_var,
            )

        return self._summarize_prediction_tensors(
            mean_samples=mean_samples,
            residual_variance_samples=variance_samples,
            variance_component_samples={"discrepancy": variance_samples},
            include_obs_noise=False,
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
        """Return posterior mean and decomposed predictive standard deviations.

        Columns are:
        ``mean, std_parameter, std_emulator, std_discrepancy, std_total``.

        For the plug-in baseline, the variance decomposition is additive.
        When ``propagate_emulator_uncertainty=True``, emulator and discrepancy
        are jointly conditioned on the same observations, so their posterior
        cross-covariance is stored in ``var_emulator_discrepancy_cross`` in the
        full dictionary returned by ``predict_with_uncertainty``.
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
        column_names = [
            "mean",
            "std_parameter",
            "std_emulator",
            "std_discrepancy",
            "std_total",
        ]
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
        """返回后验预测均值和标准差。"""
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
            "KOH(\n"
            f"  emulator={type(self.emulator).__name__},\n"
            f"  dim_theta={len(self.theta_prior)},\n"
            f"  use_discrepancy={self.use_discrepancy},\n"
            f"  propagate_emulator_uncertainty={self.propagate_emulator_uncertainty},\n"
            f"  status={status}\n"
            ")"
        )
