# -*- coding: utf-8 -*-
"""模块化 OKOH / ProjKOH 外部封装。

=== 接口说明 ===

OKOH(
    emulator,           # 已训练的模拟器代理（ScalarEmulator 或 FieldEmulator）
    theta_prior,        # θ 先验：[(下界, 上界), ...] 列表，或 ThetaPrior / PriorConfig 序列
    y_field,            # 现场观测值，形状 [n_obs] 或 [n_obs, 1]
    X_obs,              # 现场观测坐标，形状 [n_obs, dim_x]；OKOH discrepancy 定义在 x 空间上，必须提供
    obs_noise_var,      # 观测噪声方差 σ²_ε（标量）
    discrepancy_config, # KOHDiscrepancyConfig：指定 discrepancy GP 的核函数等；mean_type 必须为 "zero"
    use_discrepancy,    # False 时退化为纯模拟器校准
    projection_ridge,   # 正交投影矩阵的数值正则化系数（默认 1e-8）
    pinv_rcond,         # 伪逆截断阈值（默认 1e-10）
)

fit(
    n_theta_samples,         # EB 超参数估计时从 θ 先验采样的数量
    discrepancy_restarts,    # discrepancy GP 超参数优化的多起点重启次数
    discrepancy_adam_steps,  # Adam 预热步数
    discrepancy_lbfgs_steps, # L-BFGS 精化步数（0 表示跳过）
    n_particles,             # TMCMC 粒子数
    n_mh_steps,              # 每个 TMCMC 温度层的 MH 步数
    initial_beta,            # TMCMC 初始逆温度 β₀
    target_cov,              # 自适应 β 的目标协方差缩放
    adapt_beta,              # 是否自适应调整 β
    proposal_type,           # MH 提议类型
    seed,                    # 随机种子

    # 注：OKOH 的 discrepancy 协方差依赖 θ（Plumlee sampled OGP），
    # 因此每次 TMCMC 提议都需重新计算完整的二次型和对数行列式。
    # 内部投影点由算法自动生成（默认 max(64, 4·n_obs, 8·dim_θ) 个均匀点），
    # 无需从外部传入。
)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch

from BayesCaliFramework.Discrepancy import KOHDiscrepancyConfig, OKOHDiscrepancy
from BayesCaliFramework.Discrepancy.gp_kernel import as_2d_points
from BayesCaliFramework.Inference import (
    OKOHCalibrationLikelihood,
    OKOHCalibrator,
    OKOHParameterPrior,
    PriorConfig,
    SimulatorObservationAdapter,
    ThetaPrior,
)
from BayesCaliFramework.Simulator.gp_training import FieldEmulator, ScalarEmulator

Tensor = torch.Tensor


@dataclass
class _OKOHPredictionTarget:
    X: Tensor
    observation_indices: Optional[Tensor] = None
    observation_matrix: Optional[Tensor] = None
    use_full_field: bool = False


class OKOH:
    """
    Modular projected KOH baseline following Plumlee's sampled OGP construction.

    Unlike KOH, the orthogonal discrepancy covariance depends on theta, so the
    likelihood recomputes the full quadratic term and log determinant for every
    proposed theta.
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
        projection_ridge: float = 1e-8,
        pinv_rcond: float = 1e-10,
        outputscale_bounds: Optional[tuple[float, float]] = None,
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
            raise ValueError("OKOH discrepancy 定义在 x 空间上，因此需要 X_obs")

        self.X_obs = torch.as_tensor(X_obs, dtype=self.dtype, device=self.device)
        if self.X_obs.ndim == 1:
            self.X_obs = self.X_obs.reshape(-1, 1)
        self.X_field = self.X_obs
        self.H_obs = None if H_obs is None else torch.as_tensor(H_obs, dtype=self.dtype, device=self.device)
        self.observation_matrix = self.H_obs
        self.obs_noise_var = float(obs_noise_var)
        self.observation_indices = observation_indices
        self.discrepancy_config = (
            KOHDiscrepancyConfig(dtype=self.dtype, device=self.device, mean_type="zero")
            if discrepancy_config is None
            else discrepancy_config
        )
        if self.discrepancy_config.mean_type != "zero":
            raise ValueError("OKOH discrepancy_config.mean_type must be 'zero'")
        self.use_discrepancy = bool(use_discrepancy)
        self.projection_ridge = float(projection_ridge)
        self.pinv_rcond = float(pinv_rcond)
        self.outputscale_bounds = outputscale_bounds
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

        self.discrepancy: Optional[OKOHDiscrepancy] = None
        self.likelihood: Optional[OKOHCalibrationLikelihood] = None
        self.parameter_prior: Optional[OKOHParameterPrior] = None
        self.calibrator: Optional[OKOHCalibrator] = None
        self.is_fitted = False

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

    def _resolve_outputscale_bounds(self) -> tuple[float, float]:
        if self.outputscale_bounds is not None:
            lower, upper = float(self.outputscale_bounds[0]), float(self.outputscale_bounds[1])
            if not (0.0 < lower < upper):
                raise ValueError("outputscale_bounds must satisfy 0 < lower < upper")
            return lower, upper
        y_flat = self.y_field.reshape(-1)
        scale = float(torch.var(y_flat, unbiased=False).detach().cpu().item())
        scale = max(scale, float(self.obs_noise_var), 1e-6)
        return max(scale * 1e-6, 1e-12), max(scale * 1e6, 1e-6)

    def _observation_mean_batch(self, theta_samples: Tensor) -> Tensor:
        if hasattr(self.observation_adapter, "mean_batch"):
            values = self.observation_adapter.mean_batch(theta_samples)
            return torch.as_tensor(values, dtype=self.dtype, device=self.device).reshape(theta_samples.shape[0], -1)
        rows = [self.observation_adapter.mean(theta).reshape(-1) for theta in theta_samples]
        return torch.stack(rows, dim=0)

    def _estimate_outputscale_prior_scale(self, *, seed: Optional[int] = None) -> dict[str, float]:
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
            state = self.discrepancy.build_orthogonal_state(theta, outputscale=1.0)
            kappa_values.append(torch.mean(torch.clamp(torch.diagonal(state.R_theta_field), min=0.0)))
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
    ) -> _OKOHPredictionTarget:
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
                return _OKOHPredictionTarget(X=default_points)
            return _OKOHPredictionTarget(X=as_2d_points(X_new, dtype=self.dtype, device=self.device))

        if prediction_indices is not None:
            indices = torch.as_tensor(prediction_indices, dtype=torch.long, device=self.device).reshape(-1)
            if self.emulator.field_points is not None:
                points = self.emulator.field_points.to(dtype=self.dtype, device=self.device).index_select(0, indices)
            elif default_points is not None and default_points.shape[0] == self.emulator.field_dim:
                points = default_points.index_select(0, indices)
            else:
                raise ValueError("prediction_indices require FieldEmulator.field_points or a full default grid")
            return _OKOHPredictionTarget(X=points, observation_indices=indices)

        if prediction_matrix is not None:
            if X_new is None:
                raise ValueError("prediction_matrix requires matching X_new coordinates")
            matrix = torch.as_tensor(prediction_matrix, dtype=self.dtype, device=self.device)
            if matrix.ndim != 2 or matrix.shape[1] != self.emulator.field_dim:
                raise ValueError("prediction_matrix must have shape [n_pred, field_dim]")
            points = as_2d_points(X_new, dtype=self.dtype, device=self.device)
            if matrix.shape[0] != points.shape[0]:
                raise ValueError("prediction_matrix row count must match X_new")
            return _OKOHPredictionTarget(X=points, observation_matrix=matrix)

        if X_new is not None:
            points = as_2d_points(X_new, dtype=self.dtype, device=self.device)
            matrix = self.emulator.build_interpolation_matrix(
                points,
                method=interpolation_method,  # type: ignore[arg-type]
                allow_extrapolation=allow_extrapolation,
            )
            return _OKOHPredictionTarget(X=points, observation_matrix=matrix)

        if self.emulator.field_points is not None:
            return _OKOHPredictionTarget(
                X=self.emulator.field_points.to(dtype=self.dtype, device=self.device),
                use_full_field=True,
            )
        if default_points is not None and default_points.shape[0] == self.emulator.field_dim:
            return _OKOHPredictionTarget(X=default_points, use_full_field=True)
        raise ValueError("FieldEmulator prediction requires X_new, field_points, indices, or a matrix")

    def _emulator_mean_at_target(self, theta: Tensor, target: _OKOHPredictionTarget) -> Tensor:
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

    def _select_posterior_samples(self, n_samples: Optional[int]) -> Tensor:
        if self.calibrator is None:
            raise RuntimeError("call fit() before prediction")
        samples = self.calibrator.get_samples()
        if n_samples is not None and int(n_samples) < samples.shape[0]:
            indices = torch.randperm(samples.shape[0], device=samples.device)[: int(n_samples)]
            return samples.index_select(0, indices)
        return samples

    def _default_outputscale(self) -> Tensor:
        if self.calibrator is None:
            raise RuntimeError("call fit() before requesting outputscale")
        return self.calibrator.outputscale_median()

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
        var_discrepancy = torch.mean(torch.clamp(residual_variance_samples, min=0.0), dim=0)
        var_obs_noise = (
            torch.full_like(var_parameter, float(self.obs_noise_var))
            if include_obs_noise
            else torch.zeros_like(var_parameter)
        )
        var_emulator = torch.zeros_like(var_parameter)
        var_total = torch.clamp(var_parameter + var_discrepancy + var_obs_noise, min=0.0)
        std_total = torch.sqrt(var_total)
        std_parameter = torch.sqrt(torch.clamp(var_parameter, min=0.0))
        std_discrepancy = torch.sqrt(torch.clamp(var_discrepancy, min=0.0))
        return {
            "mean": self._to_numpy(pred_mean),
            "var": self._to_numpy(var_total),
            "var_total": self._to_numpy(var_total),
            "var_parameter": self._to_numpy(torch.clamp(var_parameter, min=0.0)),
            "var_state": self._to_numpy(torch.clamp(var_parameter, min=0.0)),
            "var_theta": self._to_numpy(torch.clamp(var_parameter, min=0.0)),
            "var_emulator": self._to_numpy(var_emulator),
            "var_conditional": self._to_numpy(torch.clamp(var_discrepancy, min=0.0)),
            "var_delta": self._to_numpy(torch.clamp(var_discrepancy, min=0.0)),
            "var_discrepancy": self._to_numpy(torch.clamp(var_discrepancy, min=0.0)),
            "var_obs_noise": self._to_numpy(var_obs_noise),
            "var_total_decomposed": self._to_numpy(var_total),
            "std": self._to_numpy(std_total),
            "std_total": self._to_numpy(std_total),
            "std_parameter": self._to_numpy(std_parameter),
            "std_state": self._to_numpy(std_parameter),
            "std_theta": self._to_numpy(std_parameter),
            "std_emulator": self._to_numpy(torch.zeros_like(std_parameter)),
            "std_conditional": self._to_numpy(std_discrepancy),
            "std_delta": self._to_numpy(std_discrepancy),
            "std_discrepancy": self._to_numpy(std_discrepancy),
            "std_total_decomposed": self._to_numpy(std_total),
            "samples": self._to_numpy(mean_samples),
        }

    def _observation_fn(self, theta: Tensor) -> Tensor:
        return self.observation_adapter.mean(theta)

    def _sensitivity_fn(self, points: Tensor, theta: Tensor) -> Tensor:
        return self.observation_adapter.jacobian_theta(points, theta)

    def fit_discrepancy(
        self,
        *,
        n_quadrature: Optional[int] = None,
        quadrature_points: Optional[Tensor] = None,
        quadrature_weights: Optional[Tensor] = None,
        seed: Optional[int] = None,
    ) -> Optional[OKOHDiscrepancy]:
        """估计 Plumlee sampled OGP discrepancy 超参数。"""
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

        self.discrepancy = OKOHDiscrepancy(
            dim_x=self.X_field.shape[1],
            dim_theta=len(self.theta_prior),
            observation_fn=self._observation_fn,
            sensitivity_fn=self._sensitivity_fn,
            observation_fn_batch=self.observation_adapter.mean_batch,
            sensitivity_fn_batch=self.observation_adapter.jacobian_theta_batch,
            config=self.discrepancy_config,
            projection_ridge=self.projection_ridge,
            pinv_rcond=self.pinv_rcond,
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
    ) -> "OKOH":
        """运行完整模块化 OKOH。"""
        self.fit_discrepancy(
            n_quadrature=n_quadrature,
            quadrature_points=quadrature_points,
            quadrature_weights=quadrature_weights,
            seed=seed,
        )
        if self.discrepancy is None:
            raise RuntimeError("OKOH currently requires use_discrepancy=True")

        self.parameter_prior = OKOHParameterPrior(
            theta_prior=self.theta_prior,
            outputscale_bounds=self._resolve_outputscale_bounds(),
            scale_prior=self.scale_prior,
            **self._estimate_outputscale_prior_scale(seed=seed),
            pc_tail_probability=self.scale_prior_tail_probability,
            pc_tail_scale=self.scale_prior_tail_scale,
            dtype=self.dtype,
            device=self.device,
        )
        self.likelihood = OKOHCalibrationLikelihood(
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

    def posterior_samples(self) -> np.ndarray:
        if not self.is_fitted or self.calibrator is None:
            raise RuntimeError("请先调用 fit()")
        return self.calibrator.get_theta_samples_numpy()

    def posterior_summary(self) -> dict:
        if not self.is_fitted or self.calibrator is None:
            raise RuntimeError("请先调用 fit()")
        summary = dict(self.calibrator.summary_dict())
        return {key: value for key, value in summary.items() if not (key.endswith("ci_lower") or key.endswith("ci_upper"))}

    def discrepancy_hyperparameters(self) -> Optional[dict]:
        if self.discrepancy is None:
            return None
        result = self.discrepancy.hyperparameters()
        if self.calibrator is not None:
            outputscale_samples = self.calibrator.get_outputscale_samples()
            result.update(
                {
                    "outputscale_posterior_mean": float(torch.mean(outputscale_samples).detach().cpu().item()),
                    "outputscale_posterior_median": float(torch.median(outputscale_samples).detach().cpu().item()),
                }
            )
        if self.parameter_prior is not None:
            result["outputscale_prior_lower"] = float(self.parameter_prior.outputscale_bounds[0])
            result["outputscale_prior_upper"] = float(self.parameter_prior.outputscale_bounds[1])
            metadata = self.parameter_prior.outputscale_prior.metadata()
            result["outputscale_prior"] = metadata.prior
            result["outputscale_prior_reference_std"] = metadata.reference_std
            result["outputscale_prior_kappa_ref"] = metadata.kappa_ref
            result["outputscale_prior_pc_tail_probability"] = metadata.pc_tail_probability
            result["outputscale_prior_pc_tail_scale"] = metadata.pc_tail_scale
        return result

    def projection_diagnostics(self, theta: Optional[Tensor] = None) -> dict:
        if self.discrepancy is None:
            raise RuntimeError("projection diagnostics require fitted discrepancy")
        if theta is None:
            theta = torch.as_tensor(self.posterior_summary()["mean"], dtype=self.dtype, device=self.device)
        return self.discrepancy.projection_diagnostics(theta, outputscale=self._default_outputscale())

    def predict_at_theta(
        self,
        theta: Tensor,
        X_new: Optional[Tensor] = None,
        observation_indices: Optional[Sequence[int] | Tensor] = None,
        observation_matrix: Optional[Tensor] = None,
        outputscale: Optional[Tensor | float] = None,
    ) -> Tensor:
        """返回给定 theta 下的 OKOH 条件后验预测均值。"""
        if self.discrepancy is None:
            raise RuntimeError("请先调用 fit()")
        target = self._resolve_prediction_target(
            X_new=X_new,
            prediction_indices=observation_indices,
            prediction_matrix=observation_matrix,
        )
        theta = torch.as_tensor(theta, dtype=self.dtype, device=self.device)
        active_outputscale = self._default_outputscale() if outputscale is None else outputscale
        eta = self._emulator_mean_at_target(theta, target)
        delta_mean, _ = self.discrepancy.predict(target.X, theta, outputscale=active_outputscale)
        return eta + delta_mean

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
        """传播 theta 后验和 theta-dependent OGP 条件后验。"""
        if not self.is_fitted or self.calibrator is None or self.discrepancy is None or self.parameter_prior is None:
            raise RuntimeError("请先调用 fit()")
        target = self._resolve_prediction_target(
            X_new=X_new,
            prediction_indices=prediction_indices,
            prediction_matrix=prediction_matrix,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        samples = self._select_posterior_samples(n_samples)
        mean_rows: list[Tensor] = []
        var_rows: list[Tensor] = []
        for state in samples:
            unpacked = self.parameter_prior.unpack(state)
            eta = self._emulator_mean_at_target(unpacked.theta, target)
            posterior = self.discrepancy.posterior_discrepancy(
                target.X,
                unpacked.theta,
                outputscale=unpacked.outputscale,
            )
            mean_rows.append((eta + posterior.mean).reshape(-1))
            var_rows.append(torch.clamp(torch.diagonal(posterior.covariance), min=0.0).reshape(-1))
        return self._summarize_prediction_tensors(
            mean_samples=torch.stack(mean_rows, dim=0),
            residual_variance_samples=torch.stack(var_rows, dim=0),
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
        """Return the marginal posterior of the theta-dependent OGP discrepancy."""
        if not self.is_fitted or self.calibrator is None or self.discrepancy is None or self.parameter_prior is None:
            raise RuntimeError("璇峰厛璋冪敤 fit()")
        target = self._resolve_prediction_target(
            X_new=X_new,
            prediction_indices=prediction_indices,
            prediction_matrix=prediction_matrix,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        samples = self._select_posterior_samples(n_samples)
        mean_rows: list[Tensor] = []
        var_rows: list[Tensor] = []
        for state in samples:
            unpacked = self.parameter_prior.unpack(state)
            posterior = self.discrepancy.posterior_discrepancy(
                target.X,
                unpacked.theta,
                outputscale=unpacked.outputscale,
            )
            mean_rows.append(posterior.mean.reshape(-1))
            var_rows.append(torch.clamp(torch.diagonal(posterior.covariance), min=0.0).reshape(-1))
        return self._summarize_prediction_tensors(
            mean_samples=torch.stack(mean_rows, dim=0),
            residual_variance_samples=torch.stack(var_rows, dim=0),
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
        """Return posterior mean and decomposed predictive STD columns."""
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
            "OKOH(\n"
            f"  emulator={type(self.emulator).__name__},\n"
            f"  dim_theta={len(self.theta_prior)},\n"
            f"  status={status}\n"
            ")"
        )
