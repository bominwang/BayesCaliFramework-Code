# -*- coding: utf-8 -*-
"""
通用预测代理模型。

本模块只负责 simulator surrogate，不包含 discrepancy 模型。

``ScalarEmulator`` 用于普通 KOH 形式的点值模型:
    (x, theta) -> y

``FieldEmulator`` 用于 PDE 或空间场输出模型:
    theta -> full field

两者共享同一个底层独立输出 GP，但输入组织和输出解释完全分开。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Sequence

import torch

from .dimension_reduction import BaseFieldReducer, build_reducer
from .gp_model import GPModelConfig, GPValueJacobianPosterior, IndependentOutputGP

Tensor = torch.Tensor


@dataclass
class EmulatorGeometryPosterior:
    """Observation-space GP value/Jacobian posterior used by calibration geometry."""

    value_mean: Tensor
    value_covariance: Tensor
    jacobian_mean: Tensor
    jacobian_covariance: Tensor
    value_jacobian_covariance: Tensor
    value_points: Optional[Tensor] = None
    jacobian_points: Optional[Tensor] = None
    jacobian_qmc_mean: Optional[Tensor] = None
    jacobian_qmc_covariance: Optional[Tensor] = None
    value_jacobian_qmc_covariance: Optional[Tensor] = None
    jacobian_qmc_decoder: Optional[Tensor] = None
    jacobian_qmc_space: str = "observation"


def _to_matrix(
    value: Tensor,
    *,
    dtype: torch.dtype,
    device: torch.device,
    one_dim_as_column: bool,
) -> Tensor:
    """将输入转换为二维张量。"""
    value = torch.as_tensor(value, dtype=dtype, device=device)
    if value.ndim == 1:
        value = value.reshape(-1, 1) if one_dim_as_column else value.reshape(1, -1)
    if value.ndim != 2:
        raise ValueError("输入必须是一维或二维张量")
    return value


def _to_output_matrix(value: Tensor, *, dtype: torch.dtype, device: torch.device) -> Tensor:
    """将输出转换为 ``[n_samples, output_dim]``。"""
    value = torch.as_tensor(value, dtype=dtype, device=device)
    if value.ndim == 1:
        value = value.unsqueeze(-1)
    if value.ndim != 2:
        raise ValueError("输出必须是一维或二维张量")
    return value


@dataclass
class ScalarEmulatorConfig:
    """点值/标量输出代理模型配置。"""

    gp_config: GPModelConfig = field(default_factory=GPModelConfig)
    dtype: torch.dtype = torch.float64
    device: Optional[torch.device | str] = None
    verbose: bool = True


@dataclass
class FieldEmulatorConfig:
    """场输出代理模型配置。"""

    reduction_method: Literal["pca", "kpca", "none"] = "pca"
    n_components: Optional[int] = None
    energy_threshold: float = 0.999
    standardize_field: bool = True
    kpca_lengthscale: Optional[float] = None
    kpca_ridge: float = 1e-6
    gp_config: GPModelConfig = field(default_factory=GPModelConfig)
    geometry_batch_chunk_size: Optional[int] = 16
    dtype: torch.dtype = torch.float64
    device: Optional[torch.device | str] = None
    verbose: bool = True


class ScalarEmulator:
    """
    普通点值 simulator 代理模型。

    训练样本为逐行配对的 ``(x_i, theta_i, y_i)``。
    若原始数据是规则网格 ``theta_j`` 下的一组 ``x_i`` 输出，可使用 ``fit_grid``。
    """

    def __init__(self, config: Optional[ScalarEmulatorConfig] = None) -> None:
        self.config = ScalarEmulatorConfig() if config is None else config
        self.device = torch.device("cpu") if self.config.device is None else torch.device(self.config.device)
        self.dtype = self.config.dtype
        self.dim_x = 0
        self.dim_theta = 0
        self.output_dim = 0
        self.gp: Optional[IndependentOutputGP] = None
        self.x_train: Optional[Tensor] = None
        self.theta_train: Optional[Tensor] = None
        self.is_fitted = False

    def _prepare_x(self, x: Tensor, *, as_column_if_1d: bool = True) -> Tensor:
        return _to_matrix(
            x,
            dtype=self.dtype,
            device=self.device,
            one_dim_as_column=as_column_if_1d,
        )

    def _prepare_theta(self, theta: Tensor, *, as_single_if_1d: bool = False) -> Tensor:
        return _to_matrix(
            theta,
            dtype=self.dtype,
            device=self.device,
            one_dim_as_column=not as_single_if_1d,
        )

    def _pair_inputs(self, x: Tensor, theta: Tensor) -> Tensor:
        """
        构造 GP 输入 ``[x, theta]``。

        支持三种情况：逐行配对、单个 theta 对多个 x、单个 x 对多个 theta。
        """
        x = self._prepare_x(x, as_column_if_1d=self.dim_x <= 1)
        theta = self._prepare_theta(theta, as_single_if_1d=self.dim_theta > 1)

        if self.is_fitted:
            if x.shape[1] != self.dim_x:
                raise ValueError(f"x 维度不匹配: expected {self.dim_x}, got {x.shape[1]}")
            if theta.shape[1] != self.dim_theta:
                raise ValueError(
                    f"theta 维度不匹配: expected {self.dim_theta}, got {theta.shape[1]}"
                )

        if x.shape[0] == theta.shape[0]:
            return torch.cat([x, theta], dim=1)
        if theta.shape[0] == 1:
            return torch.cat([x, theta.expand(x.shape[0], -1)], dim=1)
        if x.shape[0] == 1:
            return torch.cat([x.expand(theta.shape[0], -1), theta], dim=1)
        raise ValueError("x 和 theta 的样本数无法配对或广播")

    @staticmethod
    def _grid_inputs(x_points: Tensor, theta_samples: Tensor) -> tuple[Tensor, Tensor]:
        """将规则网格数据展开为逐行配对数据。"""
        n_theta = theta_samples.shape[0]
        n_x = x_points.shape[0]
        x_rep = x_points.repeat(n_theta, 1)
        theta_rep = theta_samples.repeat_interleave(n_x, dim=0)
        return x_rep, theta_rep

    def fit(self, x_train: Tensor, theta_train: Tensor, y_train: Tensor) -> "ScalarEmulator":
        """使用逐行配对数据训练 ``(x, theta) -> y`` 代理模型。"""
        x_train = self._prepare_x(x_train)
        theta_train = self._prepare_theta(theta_train)
        y_train = _to_output_matrix(y_train, dtype=self.dtype, device=self.device)

        if x_train.shape[0] != theta_train.shape[0] or x_train.shape[0] != y_train.shape[0]:
            raise ValueError("x_train、theta_train 和 y_train 的样本数必须一致")

        self.dim_x = int(x_train.shape[1])
        self.dim_theta = int(theta_train.shape[1])
        self.output_dim = int(y_train.shape[1])
        self.x_train = x_train.detach().clone()
        self.theta_train = theta_train.detach().clone()
        gp_input = torch.cat([x_train, theta_train], dim=1)

        self.gp = IndependentOutputGP(
            input_dim=self.dim_x + self.dim_theta,
            output_dim=self.output_dim,
            config=self.config.gp_config,
            dtype=self.dtype,
            device=self.device,
        ).fit(gp_input, y_train)

        self.is_fitted = True
        if self.config.verbose:
            print(
                "[ScalarEmulator] "
                f"dim_x={self.dim_x}, dim_theta={self.dim_theta}, "
                f"output_dim={self.output_dim}, gp_time={self.gp.fit_time_sec:.2f}s"
            )
        return self

    def fit_grid(self, x_points: Tensor, theta_train: Tensor, values: Tensor) -> "ScalarEmulator":
        """
        使用规则网格输出训练点值代理。

        ``values`` 形状为 ``[n_theta, n_x]`` 或 ``[n_theta, n_x, output_dim]``。
        """
        x_points = self._prepare_x(x_points)
        theta_train = self._prepare_theta(theta_train)
        values = torch.as_tensor(values, dtype=self.dtype, device=self.device)

        if values.ndim == 2:
            values = values.unsqueeze(-1)
        if values.ndim != 3:
            raise ValueError("values 必须为 [n_theta, n_x] 或 [n_theta, n_x, output_dim]")
        if values.shape[0] != theta_train.shape[0] or values.shape[1] != x_points.shape[0]:
            raise ValueError("values 的前两维必须对应 theta_train 和 x_points")

        x_rep, theta_rep = self._grid_inputs(x_points, theta_train)
        y_flat = values.reshape(-1, values.shape[-1])
        return self.fit(x_rep, theta_rep, y_flat)

    def _check_fitted(self) -> None:
        if not self.is_fitted or self.gp is None:
            raise RuntimeError("ScalarEmulator 尚未训练")

    def predict(
        self,
        x: Tensor,
        theta: Tensor,
        return_std: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """预测点值输出。"""
        self._check_fitted()
        assert self.gp is not None
        gp_input = self._pair_inputs(x, theta)
        mean, variance = self.gp.predict(gp_input)
        if not return_std:
            return mean
        return mean, torch.sqrt(variance.clamp_min(0.0))

    def mean(self, x: Tensor, theta: Tensor) -> Tensor:
        """只返回预测均值。"""
        self._check_fitted()
        assert self.gp is not None
        return self.gp.predict_mean(self._pair_inputs(x, theta))

    def value_posterior(
        self,
        x: Tensor,
        theta: Tensor,
        *,
        include_noise: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Return posterior mean and full value covariance at paired inputs."""
        self._check_fitted()
        assert self.gp is not None
        value_inputs = self._pair_inputs(x, theta)
        mean, covariance = self.gp.posterior_full(value_inputs, include_noise=include_noise)
        if self.output_dim != 1:
            raise ValueError("Calibration value covariance currently requires scalar observation outputs")
        return mean[:, 0], covariance[0]

    def __call__(self, x: Tensor, theta: Tensor) -> Tensor:
        return self.mean(x, theta)

    def predict_grid(
        self,
        x_points: Tensor,
        theta: Tensor,
        return_std: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """在一组空间点和一组 theta 上返回规则网格预测。"""
        self._check_fitted()
        x_points = self._prepare_x(x_points, as_column_if_1d=self.dim_x <= 1)
        theta = self._prepare_theta(theta, as_single_if_1d=self.dim_theta > 1)
        x_rep, theta_rep = self._grid_inputs(x_points, theta)
        pred = self.predict(x_rep, theta_rep, return_std=return_std)
        n_theta = theta.shape[0]
        n_x = x_points.shape[0]
        if not return_std:
            return pred.reshape(n_theta, n_x, self.output_dim)
        mean, std = pred
        return (
            mean.reshape(n_theta, n_x, self.output_dim),
            std.reshape(n_theta, n_x, self.output_dim),
        )

    def mean_jacobian_theta(self, x: Tensor, theta: Tensor) -> Tensor:
        """
        计算预测均值关于校准参数 theta 的雅可比。

        返回形状为 ``[batch, output_dim, dim_theta]``。
        """
        self._check_fitted()
        assert self.gp is not None
        jacobian = self.gp.mean_jacobian(self._pair_inputs(x, theta))
        return jacobian[:, :, self.dim_x :]

    def mean_jacobian_x(self, x: Tensor, theta: Tensor) -> Tensor:
        """计算预测均值关于输入位置 x 的雅可比。"""
        self._check_fitted()
        assert self.gp is not None
        jacobian = self.gp.mean_jacobian(self._pair_inputs(x, theta))
        return jacobian[:, :, : self.dim_x]

    def geometry_posterior(
        self,
        x: Tensor,
        theta: Tensor,
        *,
        jacobian_x: Optional[Tensor] = None,
        jacobian_theta: Optional[Tensor] = None,
        include_value_noise: bool = False,
    ) -> EmulatorGeometryPosterior:
        """Return value/Jacobian posterior in physical observation coordinates.

        This exposes the full GP value covariance and the posterior covariance
        of gradients with respect to calibration parameters.  Existing mean/std
        APIs remain unchanged.
        """
        self._check_fitted()
        assert self.gp is not None
        value_inputs = self._pair_inputs(x, theta)
        if jacobian_x is None:
            jacobian_x = x
        if jacobian_theta is None:
            jacobian_theta = theta
        jacobian_inputs = self._pair_inputs(jacobian_x, jacobian_theta)
        posterior = self.gp.value_jacobian_posterior(
            value_inputs,
            jacobian_inputs=jacobian_inputs,
            jacobian_dims=torch.arange(
                self.dim_x,
                self.dim_x + self.dim_theta,
                dtype=torch.long,
                device=self.device,
            ),
            include_value_noise=include_value_noise,
        )
        if self.output_dim != 1:
            raise ValueError("Calibration geometry currently requires scalar observation outputs")
        return EmulatorGeometryPosterior(
            value_mean=posterior.value_mean[:, 0],
            value_covariance=posterior.value_covariance[0],
            jacobian_mean=posterior.jacobian_mean[:, 0, :],
            jacobian_covariance=posterior.jacobian_covariance[0],
            value_jacobian_covariance=posterior.value_jacobian_covariance[0],
            value_points=self._prepare_x(x, as_column_if_1d=self.dim_x <= 1),
            jacobian_points=self._prepare_x(jacobian_x, as_column_if_1d=self.dim_x <= 1),
        )

    def geometry_posterior_batch(
        self,
        x: Tensor,
        theta_batch: Tensor,
        *,
        jacobian_x: Optional[Tensor] = None,
        include_value_noise: bool = False,
    ) -> EmulatorGeometryPosterior:
        """Return batched value/Jacobian geometry posterior for scalar RBF emulators."""
        self._check_fitted()
        assert self.gp is not None
        if self.output_dim != 1:
            raise NotImplementedError("batched calibration geometry currently requires scalar observation outputs")
        if not self.gp._supports_analytic_derivative_kernel():
            raise NotImplementedError(
                "batched calibration geometry currently supports analytic RBF and Matern nu=2.5 emulators only"
            )
        if include_value_noise:
            raise NotImplementedError("batched calibration geometry currently expects include_value_noise=False")
        x = self._prepare_x(x, as_column_if_1d=self.dim_x <= 1)
        theta_batch = self._prepare_theta(theta_batch, as_single_if_1d=self.dim_theta > 1)
        if theta_batch.shape[1] != self.dim_theta:
            raise ValueError(f"theta 缁村害涓嶅尮閰? expected {self.dim_theta}, got {theta_batch.shape[1]}")
        if x.shape[1] != self.dim_x:
            raise ValueError(f"x 缁村害涓嶅尮閰? expected {self.dim_x}, got {x.shape[1]}")
        if jacobian_x is None:
            jacobian_x = x
        jacobian_x = self._prepare_x(jacobian_x, as_column_if_1d=self.dim_x <= 1)
        if jacobian_x.shape[1] != self.dim_x:
            raise ValueError(f"jacobian_x dimension mismatch: expected {self.dim_x}, got {jacobian_x.shape[1]}")

        batch_size = int(theta_batch.shape[0])
        n_value = int(x.shape[0])
        n_jac = int(jacobian_x.shape[0])
        value_inputs = torch.cat(
            [
                x.reshape(1, n_value, self.dim_x).expand(batch_size, -1, -1),
                theta_batch.reshape(batch_size, 1, self.dim_theta).expand(-1, n_value, -1),
            ],
            dim=-1,
        )
        jacobian_inputs = torch.cat(
            [
                jacobian_x.reshape(1, n_jac, self.dim_x).expand(batch_size, -1, -1),
                theta_batch.reshape(batch_size, 1, self.dim_theta).expand(-1, n_jac, -1),
            ],
            dim=-1,
        )
        posterior = self.gp.value_jacobian_posterior_batch_rbf(
            value_inputs,
            jacobian_inputs=jacobian_inputs,
            jacobian_dims=torch.arange(
                self.dim_x,
                self.dim_x + self.dim_theta,
                dtype=torch.long,
                device=self.device,
            ),
            include_value_noise=include_value_noise,
        )
        return EmulatorGeometryPosterior(
            value_mean=posterior.value_mean[:, :, 0],
            value_covariance=posterior.value_covariance[:, 0],
            jacobian_mean=posterior.jacobian_mean[:, :, 0, :],
            jacobian_covariance=posterior.jacobian_covariance[:, 0],
            value_jacobian_covariance=posterior.value_jacobian_covariance[:, 0],
            value_points=x,
            jacobian_points=jacobian_x,
        )

    def validate(self, x_val: Tensor, theta_val: Tensor, y_val: Tensor) -> dict[str, float]:
        """在验证集上计算预测误差。"""
        y_val = _to_output_matrix(y_val, dtype=self.dtype, device=self.device)
        pred = self.mean(x_val, theta_val)
        error = pred - y_val
        rmse = torch.sqrt(torch.mean(error.square()))
        rel_rmse = rmse / torch.clamp(torch.sqrt(torch.mean(y_val.square())), min=1e-12)
        max_abs = torch.max(torch.abs(error))
        return {
            "rmse": float(rmse.item()),
            "relative_rmse": float(rel_rmse.item()),
            "max_abs": float(max_abs.item()),
        }

    def summary(self) -> dict[str, object]:
        """返回代理模型摘要信息。"""
        self._check_fitted()
        assert self.gp is not None
        return {
            "type": "scalar",
            "dim_x": self.dim_x,
            "dim_theta": self.dim_theta,
            "output_dim": self.output_dim,
            "gp_hyperparameters": self.gp.hyperparameters(),
        }


class FieldEmulator:
    """
    场输出 simulator 代理模型。

    训练样本为 ``theta_i -> field_i``。空间位置不作为 GP 输入，
    只通过输出场自由度或观测算子进入后续 discrepancy/calibration 模块。
    """

    def __init__(self, config: Optional[FieldEmulatorConfig] = None) -> None:
        self.config = FieldEmulatorConfig() if config is None else config
        self.device = torch.device("cpu") if self.config.device is None else torch.device(self.config.device)
        self.dtype = self.config.dtype
        self.reducer: Optional[BaseFieldReducer] = None
        self.gp: Optional[IndependentOutputGP] = None
        self.field_points: Optional[Tensor] = None
        self.dim_x = 0
        self.dim_theta = 0
        self.field_dim = 0
        self.n_components = 0
        self.is_fitted = False

    def _prepare_theta(self, theta: Tensor, *, training: bool = False) -> Tensor:
        theta = torch.as_tensor(theta, dtype=self.dtype, device=self.device)
        if theta.ndim == 1:
            if training or self.dim_theta <= 1:
                theta = theta.reshape(-1, 1)
            elif theta.numel() == self.dim_theta:
                theta = theta.reshape(1, self.dim_theta)
            else:
                raise ValueError(f"theta 长度无法匹配 dim_theta={self.dim_theta}")
        if theta.ndim != 2:
            raise ValueError("theta 必须是一维或二维张量")
        if self.is_fitted and theta.shape[1] != self.dim_theta:
            raise ValueError(f"theta 维度不匹配: expected {self.dim_theta}, got {theta.shape[1]}")
        return theta

    def _prepare_points(self, points: Tensor, *, name: str) -> Tensor:
        """将场自由度坐标或目标坐标整理为 ``[n_points, dim_x]``。"""
        points = torch.as_tensor(points, dtype=self.dtype, device=self.device)
        if points.ndim == 1:
            points = points.reshape(-1, 1)
        if points.ndim != 2:
            raise ValueError(f"{name} 必须是一维坐标向量或二维坐标矩阵")
        return points

    def set_field_points(self, field_points: Tensor) -> "FieldEmulator":
        """
        设置完整离散场的自由度坐标。

        ``FieldEmulator`` 本身学习的是 ``theta -> full field``。这里的
        ``field_points`` 只用于把全场自由度映射到观测点或预测点，不作为
        GP 输入。
        """
        points = self._prepare_points(field_points, name="field_points")
        if self.field_dim > 0 and points.shape[0] != self.field_dim:
            raise ValueError(
                "field_points 的点数必须等于完整场自由度数量: "
                f"expected {self.field_dim}, got {points.shape[0]}"
            )
        self.field_points = points.detach().clone()
        self.dim_x = int(points.shape[1])
        return self

    def fit(
        self,
        theta_train: Tensor,
        field_train: Tensor,
        field_points: Optional[Tensor] = None,
    ) -> "FieldEmulator":
        """训练 ``theta -> full field`` 代理模型。"""
        theta_train = self._prepare_theta(theta_train, training=True)
        field_train = _to_output_matrix(field_train, dtype=self.dtype, device=self.device)
        if theta_train.shape[0] != field_train.shape[0]:
            raise ValueError("theta_train 和 field_train 的样本数必须一致")

        self.dim_theta = int(theta_train.shape[1])
        self.field_dim = int(field_train.shape[1])
        if field_points is not None:
            self.set_field_points(field_points)
        elif self.field_points is not None:
            self.set_field_points(self.field_points)

        self.reducer = build_reducer(
            self.config.reduction_method,
            n_components=self.config.n_components,
            energy_threshold=self.config.energy_threshold,
            standardize=self.config.standardize_field,
            kpca_lengthscale=self.config.kpca_lengthscale,
            kpca_ridge=self.config.kpca_ridge,
            dtype=self.dtype,
            device=self.device,
        ).fit(field_train)

        coefficients = self.reducer.transform(field_train)
        self.n_components = int(coefficients.shape[1])
        self.gp = IndependentOutputGP(
            input_dim=self.dim_theta,
            output_dim=self.n_components,
            config=self.config.gp_config,
            dtype=self.dtype,
            device=self.device,
        ).fit(theta_train, coefficients)

        self.is_fitted = True
        if self.config.verbose:
            info = self.reducer.info()
            coordinate_info = f", dim_x={self.dim_x}" if self.field_points is not None else ""
            print(
                "[FieldEmulator] "
                f"dim_theta={self.dim_theta}, field_dim={info.original_dim}, "
                f"components={info.n_components}, energy={info.retained_energy:.6f}"
                f"{coordinate_info}, "
                f"gp_time={self.gp.fit_time_sec:.2f}s"
            )
        return self

    def _check_fitted(self) -> None:
        if not self.is_fitted or self.reducer is None or self.gp is None:
            raise RuntimeError("FieldEmulator 尚未训练")

    def predict_coefficients(self, theta: Tensor, return_std: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        """预测低维场系数。"""
        self._check_fitted()
        assert self.gp is not None
        mean, variance = self.gp.predict(self._prepare_theta(theta))
        if not return_std:
            return mean
        return mean, torch.sqrt(variance.clamp_min(0.0))

    def predict(
        self,
        theta: Tensor,
        return_std: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """预测完整场输出。"""
        self._check_fitted()
        assert self.reducer is not None and self.gp is not None
        coeff_mean, coeff_var = self.gp.predict(self._prepare_theta(theta))
        field_mean = self.reducer.inverse_transform(coeff_mean)
        if not return_std:
            return field_mean
        field_var = self.reducer.coefficient_variance_to_field(coeff_var).clamp_min(0.0)
        return field_mean, torch.sqrt(field_var)

    def predict_field(
        self,
        theta: Tensor,
        return_std: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """显式预测完整离散场；等价于 ``predict``。"""
        return self.predict(theta, return_std=return_std)

    def mean(self, theta: Tensor) -> Tensor:
        """只返回完整场预测均值。"""
        self._check_fitted()
        assert self.reducer is not None and self.gp is not None
        coeff_mean = self.gp.predict_mean(self._prepare_theta(theta))
        return self.reducer.inverse_transform(coeff_mean)

    def mean_field(self, theta: Tensor) -> Tensor:
        """显式返回完整离散场均值；等价于 ``mean``。"""
        return self.mean(theta)

    def __call__(self, theta: Tensor) -> Tensor:
        return self.mean(theta)

    def mean_jacobian_theta(self, theta: Tensor) -> Tensor:
        """
        计算完整场均值关于 theta 的雅可比。

        返回形状为 ``[batch, field_dim, dim_theta]``。
        """
        self._check_fitted()
        assert self.reducer is not None and self.gp is not None
        coeff_jacobian = self.gp.mean_jacobian(self._prepare_theta(theta))
        return self.reducer.coefficient_jacobian_to_field(coeff_jacobian)

    def _require_field_points(self) -> Tensor:
        if self.field_points is None:
            raise RuntimeError(
                "当前 FieldEmulator 没有 field_points，无法从完整场插值到任意坐标；"
                "请在 fit(..., field_points=...) 或 set_field_points(...) 中提供完整场坐标。"
            )
        return self.field_points

    def build_selection_matrix(self, observation_indices: Sequence[int] | Tensor) -> Tensor:
        """把完整场自由度索引转换为线性观测矩阵 ``H``。"""
        self._check_fitted()
        indices = torch.as_tensor(observation_indices, dtype=torch.long, device=self.device).reshape(-1)
        if torch.any(indices < 0) or torch.any(indices >= self.field_dim):
            raise ValueError("observation_indices 超出完整场自由度范围")
        matrix = torch.zeros((indices.numel(), self.field_dim), dtype=self.dtype, device=self.device)
        matrix[torch.arange(indices.numel(), device=self.device), indices] = 1.0
        return matrix

    def _nearest_interpolation_matrix(self, grid: Tensor, target: Tensor) -> Tensor:
        nearest = torch.cdist(target, grid).argmin(dim=1)
        matrix = torch.zeros((target.shape[0], grid.shape[0]), dtype=self.dtype, device=self.device)
        matrix[torch.arange(target.shape[0], device=self.device), nearest] = 1.0
        return matrix

    def _linear_1d_interpolation_matrix(
        self,
        grid: Tensor,
        target: Tensor,
        *,
        allow_extrapolation: bool,
    ) -> Tensor:
        grid_1d = grid.reshape(-1)
        target_1d = target.reshape(-1)
        if grid_1d.numel() < 2:
            return self._nearest_interpolation_matrix(grid, target)

        grid_sorted, order = torch.sort(grid_1d)
        gap = torch.diff(grid_sorted)
        if torch.any(gap <= 1e-14):
            raise ValueError("一维线性插值要求 field_points 互不重复")

        lower = grid_sorted[0]
        upper = grid_sorted[-1]
        tolerance = 1e-12 * torch.clamp(upper - lower, min=1.0)
        outside = (target_1d < lower - tolerance) | (target_1d > upper + tolerance)
        if torch.any(outside) and not allow_extrapolation:
            raise ValueError("target_points 超出 field_points 范围；可设置 allow_extrapolation=True")

        work_target = target_1d if allow_extrapolation else target_1d.clamp(lower, upper)
        right = torch.searchsorted(grid_sorted, work_target).clamp(1, grid_1d.numel() - 1)
        left = right - 1
        denom = grid_sorted[right] - grid_sorted[left]
        weight_right = (work_target - grid_sorted[left]) / denom
        if not allow_extrapolation:
            weight_right = weight_right.clamp(0.0, 1.0)
        weight_left = 1.0 - weight_right

        matrix = torch.zeros((target_1d.numel(), grid_1d.numel()), dtype=self.dtype, device=self.device)
        rows = torch.arange(target_1d.numel(), device=self.device)
        matrix[rows, order[left]] = weight_left
        matrix[rows, order[right]] += weight_right
        return matrix

    def _delaunay_interpolation_matrix(
        self,
        grid: Tensor,
        target: Tensor,
        *,
        allow_extrapolation: bool,
    ) -> Tensor:
        try:
            import numpy as np
            from scipy.spatial import Delaunay
        except Exception as exc:
            raise RuntimeError(
                "多维线性插值需要 scipy.spatial.Delaunay；"
                "也可以设置 method='nearest'，或手动传入 observation_matrix。"
            ) from exc

        grid_np = grid.detach().cpu().numpy()
        target_np = target.detach().cpu().numpy()
        try:
            triangulation = Delaunay(grid_np)
        except Exception as exc:
            raise RuntimeError(
                "field_points 无法构造 Delaunay 剖分；请检查坐标是否退化，"
                "或改用 method='nearest'。"
            ) from exc

        simplex = triangulation.find_simplex(target_np)
        outside = simplex < 0
        if outside.any() and not allow_extrapolation:
            raise ValueError("target_points 超出 field_points 凸包；可设置 allow_extrapolation=True")

        matrix = torch.zeros((target.shape[0], grid.shape[0]), dtype=self.dtype, device=self.device)
        inside_np = np.where(~outside)[0]
        if inside_np.size > 0:
            simplex_inside = simplex[inside_np]
            transform = triangulation.transform[simplex_inside, : self.dim_x]
            delta = target_np[inside_np] - triangulation.transform[simplex_inside, self.dim_x]
            bary_first = np.einsum("nij,nj->ni", transform, delta)
            bary = np.concatenate(
                [bary_first, 1.0 - bary_first.sum(axis=1, keepdims=True)],
                axis=1,
            )
            vertices = triangulation.simplices[simplex_inside]
            rows = torch.as_tensor(inside_np, dtype=torch.long, device=self.device)
            for local_col in range(self.dim_x + 1):
                cols = torch.as_tensor(vertices[:, local_col], dtype=torch.long, device=self.device)
                values = torch.as_tensor(bary[:, local_col], dtype=self.dtype, device=self.device)
                matrix[rows, cols] = values

        if outside.any():
            outside_rows = torch.as_tensor(np.where(outside)[0], dtype=torch.long, device=self.device)
            matrix[outside_rows] = self._nearest_interpolation_matrix(
                grid,
                target.index_select(0, outside_rows),
            )
        return matrix

    def build_interpolation_matrix(
        self,
        target_points: Tensor,
        *,
        method: Literal["linear", "nearest"] = "linear",
        allow_extrapolation: bool = False,
    ) -> Tensor:
        """
        构造从完整离散场到目标坐标的线性映射矩阵 ``H``。

        返回矩阵形状为 ``[n_target, field_dim]``，满足
        ``field_at_target = full_field @ H.T``。一维坐标默认使用线性插值；
        多维坐标默认尝试 Delaunay 线性插值，也可显式使用最近邻。
        """
        self._check_fitted()
        grid = self._require_field_points()
        target = self._prepare_points(target_points, name="target_points")
        if target.shape[1] != self.dim_x:
            raise ValueError(f"target_points 维度不匹配: expected {self.dim_x}, got {target.shape[1]}")
        if method not in {"linear", "nearest"}:
            raise ValueError("method 必须为 'linear' 或 'nearest'")
        if method == "nearest":
            return self._nearest_interpolation_matrix(grid, target)
        if self.dim_x == 1:
            return self._linear_1d_interpolation_matrix(
                grid,
                target,
                allow_extrapolation=allow_extrapolation,
            )
        return self._delaunay_interpolation_matrix(
            grid,
            target,
            allow_extrapolation=allow_extrapolation,
        )

    def _observation_decoder(
        self,
        observation_indices: Optional[Sequence[int] | Tensor] = None,
        observation_matrix: Optional[Tensor] = None,
        observation_points: Optional[Tensor] = None,
        interpolation_method: Literal["linear", "nearest"] = "linear",
        allow_extrapolation: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """
        构造从低维系数到观测向量的线性解码关系。

        ``observation_indices`` 表示传感器自由度索引；
        ``observation_matrix`` 表示一般线性观测算子 H；
        ``observation_points`` 表示需要由完整场坐标插值得到的观测坐标。
        """
        self._check_fitted()
        assert self.reducer is not None
        supplied = sum(
            item is not None for item in (observation_indices, observation_matrix, observation_points)
        )
        if supplied > 1:
            raise ValueError("observation_indices、observation_matrix 和 observation_points 只能提供一个")

        decoder = self.reducer.decoder_matrix()
        offset = self.reducer.decoder_offset()
        if observation_points is not None:
            observation_matrix = self.build_interpolation_matrix(
                observation_points,
                method=interpolation_method,
                allow_extrapolation=allow_extrapolation,
            )

        if observation_matrix is not None:
            matrix = torch.as_tensor(observation_matrix, dtype=self.dtype, device=self.device)
            if matrix.ndim != 2 or matrix.shape[1] != self.field_dim:
                raise ValueError("observation_matrix 必须为 [num_obs, field_dim]")
            return decoder @ matrix.T, offset @ matrix.T

        if observation_indices is not None:
            indices = torch.as_tensor(observation_indices, dtype=torch.long, device=self.device).reshape(-1)
            if torch.any(indices < 0) or torch.any(indices >= self.field_dim):
                raise ValueError("observation_indices 超出完整场自由度范围")
            return decoder.index_select(dim=1, index=indices), offset.index_select(dim=0, index=indices)

        return decoder, offset

    def predict_observations(
        self,
        theta: Tensor,
        observation_indices: Optional[Sequence[int] | Tensor] = None,
        observation_matrix: Optional[Tensor] = None,
        observation_points: Optional[Tensor] = None,
        interpolation_method: Literal["linear", "nearest"] = "linear",
        allow_extrapolation: bool = False,
        return_std: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """预测传感器点或线性观测算子下的输出。"""
        self._check_fitted()
        assert self.gp is not None
        coeff_mean, coeff_var = self.gp.predict(self._prepare_theta(theta))
        obs_basis, obs_offset = self._observation_decoder(
            observation_indices=observation_indices,
            observation_matrix=observation_matrix,
            observation_points=observation_points,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        obs_mean = coeff_mean @ obs_basis + obs_offset
        if not return_std:
            return obs_mean
        obs_var = coeff_var @ obs_basis.square()
        return obs_mean, torch.sqrt(obs_var.clamp_min(0.0))

    def value_posterior_observations(
        self,
        theta: Tensor,
        *,
        observation_indices: Optional[Sequence[int] | Tensor] = None,
        observation_matrix: Optional[Tensor] = None,
        observation_points: Optional[Tensor] = None,
        interpolation_method: Literal["linear", "nearest"] = "linear",
        allow_extrapolation: bool = False,
        include_noise: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Return observation-space posterior mean and full value covariance."""
        self._check_fitted()
        assert self.gp is not None
        theta_value = self._prepare_theta(theta)
        coeff_mean, coeff_cov = self.gp.posterior_full(theta_value, include_noise=include_noise)
        obs_basis, obs_offset = self._observation_decoder(
            observation_indices=observation_indices,
            observation_matrix=observation_matrix,
            observation_points=observation_points,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        obs_mean = coeff_mean @ obs_basis + obs_offset
        n_value = int(theta_value.shape[0])
        n_obs = int(obs_basis.shape[1])
        value_covariance = torch.einsum(
            "co,cvw,cp->vowp",
            obs_basis,
            coeff_cov,
            obs_basis,
        ).reshape(n_value * n_obs, n_value * n_obs)
        return obs_mean.reshape(-1), 0.5 * (value_covariance + value_covariance.T)

    def geometry_posterior(
        self,
        theta: Tensor,
        *,
        jacobian_theta: Optional[Tensor] = None,
        observation_indices: Optional[Sequence[int] | Tensor] = None,
        observation_matrix: Optional[Tensor] = None,
        observation_points: Optional[Tensor] = None,
        jacobian_observation_indices: Optional[Sequence[int] | Tensor] = None,
        jacobian_observation_matrix: Optional[Tensor] = None,
        jacobian_observation_points: Optional[Tensor] = None,
        interpolation_method: Literal["linear", "nearest"] = "linear",
        allow_extrapolation: bool = False,
        include_value_noise: bool = False,
    ) -> EmulatorGeometryPosterior:
        """Return observation-space value/Jacobian posterior for field outputs.

        The GP is trained on reduced field coefficients.  This method propagates
        the coefficient posterior through the linear decoder/PCA observation
        operator, so the returned covariance and gradient covariance live in the
        same observation vector space used by calibration.
        """
        self._check_fitted()
        assert self.gp is not None
        theta_value = self._prepare_theta(theta)
        theta_jacobian = theta_value if jacobian_theta is None else self._prepare_theta(jacobian_theta)
        coeff_posterior = self.gp.value_jacobian_posterior(
            theta_value,
            jacobian_inputs=theta_jacobian,
            jacobian_dims=torch.arange(self.dim_theta, dtype=torch.long, device=self.device),
            include_value_noise=include_value_noise,
        )
        obs_basis, obs_offset = self._observation_decoder(
            observation_indices=observation_indices,
            observation_matrix=observation_matrix,
            observation_points=observation_points,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        has_jacobian_observation = any(
            item is not None
            for item in (
                jacobian_observation_indices,
                jacobian_observation_matrix,
                jacobian_observation_points,
            )
        )
        if has_jacobian_observation:
            jac_basis, _ = self._observation_decoder(
                observation_indices=jacobian_observation_indices,
                observation_matrix=jacobian_observation_matrix,
                observation_points=jacobian_observation_points,
                interpolation_method=interpolation_method,
                allow_extrapolation=allow_extrapolation,
            )
        else:
            jac_basis, _ = self._observation_decoder(
                observation_indices=observation_indices,
                observation_matrix=observation_matrix,
                observation_points=observation_points,
                interpolation_method=interpolation_method,
                allow_extrapolation=allow_extrapolation,
            )

        # value_mean: [n_theta, n_obs], flattened row-major to match covariance.
        obs_mean = coeff_posterior.value_mean @ obs_basis + obs_offset
        value_mean = obs_mean.reshape(-1)

        n_value = int(theta_value.shape[0])
        n_jac = int(theta_jacobian.shape[0])
        n_obs = int(obs_basis.shape[1])
        n_jac_obs = int(jac_basis.shape[1])
        dim_theta = int(self.dim_theta)

        coeff_value_cov = coeff_posterior.value_covariance
        value_covariance = torch.einsum(
            "co,cvw,cp->vowp",
            obs_basis,
            coeff_value_cov,
            obs_basis,
        ).reshape(n_value * n_obs, n_value * n_obs)
        value_covariance = 0.5 * (value_covariance + value_covariance.T)

        coeff_jacobian_mean = coeff_posterior.jacobian_mean
        jacobian_mean = torch.einsum(
            "jcd,co->jod",
            coeff_jacobian_mean,
            jac_basis,
        ).reshape(n_jac * n_jac_obs, dim_theta)

        coeff_jacobian_cov = coeff_posterior.jacobian_covariance.reshape(
            self.n_components,
            n_jac,
            dim_theta,
            n_jac,
            dim_theta,
        )
        jacobian_covariance = torch.einsum(
            "co,cjdke,cp->jodkpe",
            jac_basis,
            coeff_jacobian_cov,
            jac_basis,
        ).reshape(n_jac * n_jac_obs * dim_theta, n_jac * n_jac_obs * dim_theta)
        jacobian_covariance = 0.5 * (jacobian_covariance + jacobian_covariance.T)

        coeff_value_jacobian_cov = coeff_posterior.value_jacobian_covariance.reshape(
            self.n_components,
            n_value,
            n_jac,
            dim_theta,
        )
        value_jacobian_covariance = torch.einsum(
            "co,cvjd,cp->vojpd",
            obs_basis,
            coeff_value_jacobian_cov,
            jac_basis,
        ).reshape(n_value * n_obs, n_jac * n_jac_obs * dim_theta)

        if observation_points is not None:
            value_points = self._prepare_points(observation_points, name="observation_points")
        elif observation_indices is not None and self.field_points is not None:
            indices = torch.as_tensor(observation_indices, dtype=torch.long, device=self.device).reshape(-1)
            value_points = self.field_points.index_select(0, indices)
        elif observation_matrix is None and self.field_points is not None:
            value_points = self.field_points
        else:
            value_points = None
        if jacobian_observation_points is not None:
            jacobian_points = self._prepare_points(jacobian_observation_points, name="jacobian_observation_points")
        elif jacobian_observation_indices is not None and self.field_points is not None:
            indices = torch.as_tensor(jacobian_observation_indices, dtype=torch.long, device=self.device).reshape(-1)
            jacobian_points = self.field_points.index_select(0, indices)
        elif jacobian_observation_matrix is None:
            jacobian_points = value_points
        else:
            jacobian_points = None

        return EmulatorGeometryPosterior(
            value_mean=value_mean,
            value_covariance=value_covariance,
            jacobian_mean=jacobian_mean,
            jacobian_covariance=jacobian_covariance,
            value_jacobian_covariance=value_jacobian_covariance,
            value_points=value_points,
            jacobian_points=jacobian_points,
            jacobian_qmc_mean=coeff_jacobian_mean.reshape(n_jac * self.n_components * dim_theta),
            jacobian_qmc_covariance=torch.einsum(
                "cjdke,cp->jcdkpe",
                coeff_jacobian_cov,
                torch.eye(self.n_components, dtype=self.dtype, device=self.device),
            ).reshape(n_jac * self.n_components * dim_theta, n_jac * self.n_components * dim_theta),
            value_jacobian_qmc_covariance=torch.einsum(
                "co,cvjd->vojcd",
                obs_basis,
                coeff_value_jacobian_cov,
            ).reshape(n_value * n_obs, n_jac * self.n_components * dim_theta),
            jacobian_qmc_decoder=jac_basis,
            jacobian_qmc_space="coefficient",
        )

    def geometry_posterior_batch(
        self,
        theta_batch: Tensor,
        *,
        observation_indices: Optional[Sequence[int] | Tensor] = None,
        observation_matrix: Optional[Tensor] = None,
        observation_points: Optional[Tensor] = None,
        jacobian_observation_indices: Optional[Sequence[int] | Tensor] = None,
        jacobian_observation_matrix: Optional[Tensor] = None,
        jacobian_observation_points: Optional[Tensor] = None,
        interpolation_method: Literal["linear", "nearest"] = "linear",
        allow_extrapolation: bool = False,
        include_value_noise: bool = False,
    ) -> EmulatorGeometryPosterior:
        """Return batched observation-space geometry posterior for PCA/POD field emulators."""
        self._check_fitted()
        assert self.gp is not None
        if not self.gp._supports_analytic_derivative_kernel():
            raise NotImplementedError(
                "batched field geometry currently supports analytic RBF and Matern nu=2.5 coefficient GPs only"
            )
        if include_value_noise:
            raise NotImplementedError("batched field geometry currently expects include_value_noise=False")
        theta_batch = self._prepare_theta(theta_batch)
        n_batch = int(theta_batch.shape[0])
        chunk_size = getattr(self.config, "geometry_batch_chunk_size", None)
        if chunk_size is not None and int(chunk_size) > 0 and n_batch > int(chunk_size):
            chunks = [
                self.geometry_posterior_batch(
                    theta_batch[start : start + int(chunk_size)],
                    observation_indices=observation_indices,
                    observation_matrix=observation_matrix,
                    observation_points=observation_points,
                    jacobian_observation_indices=jacobian_observation_indices,
                    jacobian_observation_matrix=jacobian_observation_matrix,
                    jacobian_observation_points=jacobian_observation_points,
                    interpolation_method=interpolation_method,
                    allow_extrapolation=allow_extrapolation,
                    include_value_noise=include_value_noise,
                )
                for start in range(0, n_batch, int(chunk_size))
            ]
            first = chunks[0]
            return EmulatorGeometryPosterior(
                value_mean=torch.cat([chunk.value_mean for chunk in chunks], dim=0),
                value_covariance=torch.cat([chunk.value_covariance for chunk in chunks], dim=0),
                jacobian_mean=torch.cat([chunk.jacobian_mean for chunk in chunks], dim=0),
                jacobian_covariance=torch.cat([chunk.jacobian_covariance for chunk in chunks], dim=0),
                value_jacobian_covariance=torch.cat(
                    [chunk.value_jacobian_covariance for chunk in chunks],
                    dim=0,
                ),
                value_points=first.value_points,
                jacobian_points=first.jacobian_points,
                jacobian_qmc_space=first.jacobian_qmc_space,
            )

        coeff_posterior = self.gp.value_jacobian_posterior_batch_rbf(
            theta_batch.reshape(n_batch, 1, self.dim_theta),
            jacobian_inputs=theta_batch.reshape(n_batch, 1, self.dim_theta),
            jacobian_dims=torch.arange(self.dim_theta, dtype=torch.long, device=self.device),
            include_value_noise=include_value_noise,
        )
        obs_basis, obs_offset = self._observation_decoder(
            observation_indices=observation_indices,
            observation_matrix=observation_matrix,
            observation_points=observation_points,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        has_jacobian_observation = any(
            item is not None
            for item in (
                jacobian_observation_indices,
                jacobian_observation_matrix,
                jacobian_observation_points,
            )
        )
        if has_jacobian_observation:
            jac_basis, _ = self._observation_decoder(
                observation_indices=jacobian_observation_indices,
                observation_matrix=jacobian_observation_matrix,
                observation_points=jacobian_observation_points,
                interpolation_method=interpolation_method,
                allow_extrapolation=allow_extrapolation,
            )
        else:
            jac_basis, _ = self._observation_decoder(
                observation_indices=observation_indices,
                observation_matrix=observation_matrix,
                observation_points=observation_points,
                interpolation_method=interpolation_method,
                allow_extrapolation=allow_extrapolation,
            )

        n_obs = int(obs_basis.shape[1])
        n_jac_obs = int(jac_basis.shape[1])
        dim_theta = int(self.dim_theta)

        coeff_mean = coeff_posterior.value_mean[:, 0, :]
        value_mean = coeff_mean @ obs_basis + obs_offset

        coeff_value_cov = coeff_posterior.value_covariance[:, :, 0, 0]
        value_covariance = torch.einsum(
            "co,bc,cp->bop",
            obs_basis,
            coeff_value_cov,
            obs_basis,
        )
        value_covariance = 0.5 * (value_covariance + value_covariance.transpose(-1, -2))

        coeff_jacobian_mean = coeff_posterior.jacobian_mean[:, 0, :, :]
        jacobian_mean = torch.einsum(
            "bcd,co->bod",
            coeff_jacobian_mean,
            jac_basis,
        )

        coeff_jacobian_cov = coeff_posterior.jacobian_covariance.reshape(
            n_batch,
            self.n_components,
            1,
            dim_theta,
            1,
            dim_theta,
        )
        jacobian_covariance = torch.einsum(
            "co,bcjdke,cp->bjodkpe",
            jac_basis,
            coeff_jacobian_cov,
            jac_basis,
        ).reshape(n_batch, n_jac_obs * dim_theta, n_jac_obs * dim_theta)
        jacobian_covariance = 0.5 * (jacobian_covariance + jacobian_covariance.transpose(-1, -2))

        coeff_value_jacobian_cov = coeff_posterior.value_jacobian_covariance.reshape(
            n_batch,
            self.n_components,
            1,
            1,
            dim_theta,
        )
        value_jacobian_covariance = torch.einsum(
            "co,bcvjd,cp->bvojpd",
            obs_basis,
            coeff_value_jacobian_cov,
            jac_basis,
        ).reshape(n_batch, n_obs, n_jac_obs * dim_theta)

        if observation_points is not None:
            value_points = self._prepare_points(observation_points, name="observation_points")
        elif observation_indices is not None and self.field_points is not None:
            indices = torch.as_tensor(observation_indices, dtype=torch.long, device=self.device).reshape(-1)
            value_points = self.field_points.index_select(0, indices)
        elif observation_matrix is None and self.field_points is not None:
            value_points = self.field_points
        else:
            value_points = None
        if jacobian_observation_points is not None:
            jacobian_points = self._prepare_points(jacobian_observation_points, name="jacobian_observation_points")
        elif jacobian_observation_indices is not None and self.field_points is not None:
            indices = torch.as_tensor(jacobian_observation_indices, dtype=torch.long, device=self.device).reshape(-1)
            jacobian_points = self.field_points.index_select(0, indices)
        elif jacobian_observation_matrix is None:
            jacobian_points = value_points
        else:
            jacobian_points = None

        return EmulatorGeometryPosterior(
            value_mean=value_mean,
            value_covariance=value_covariance,
            jacobian_mean=jacobian_mean,
            jacobian_covariance=jacobian_covariance,
            value_jacobian_covariance=value_jacobian_covariance,
            value_points=value_points,
            jacobian_points=jacobian_points,
            jacobian_qmc_space="coefficient",
        )

    def predict_at_points(
        self,
        theta: Tensor,
        target_points: Optional[Tensor] = None,
        *,
        observation_matrix: Optional[Tensor] = None,
        interpolation_method: Literal["linear", "nearest"] = "linear",
        allow_extrapolation: bool = False,
        return_std: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """
        在指定空间坐标上预测场输出。

        若 ``target_points`` 和 ``observation_matrix`` 都为空，则返回完整离散场。
        若给出 ``target_points``，先构造 ``H`` 再传播均值/方差；不会直接插值
        标准差。
        """
        if target_points is not None and observation_matrix is not None:
            raise ValueError("target_points 和 observation_matrix 不能同时提供")
        if target_points is None and observation_matrix is None:
            return self.predict_field(theta, return_std=return_std)
        if target_points is not None:
            observation_matrix = self.build_interpolation_matrix(
                target_points,
                method=interpolation_method,
                allow_extrapolation=allow_extrapolation,
            )
        return self.predict_observations(
            theta,
            observation_matrix=observation_matrix,
            return_std=return_std,
        )

    def mean_jacobian_observations(
        self,
        theta: Tensor,
        observation_indices: Optional[Sequence[int] | Tensor] = None,
        observation_matrix: Optional[Tensor] = None,
        observation_points: Optional[Tensor] = None,
        interpolation_method: Literal["linear", "nearest"] = "linear",
        allow_extrapolation: bool = False,
    ) -> Tensor:
        """
        计算观测输出均值关于 theta 的雅可比。

        返回形状为 ``[batch, num_obs, dim_theta]``。
        """
        self._check_fitted()
        assert self.gp is not None
        coeff_jacobian = self.gp.mean_jacobian(self._prepare_theta(theta))
        obs_basis, _ = self._observation_decoder(
            observation_indices=observation_indices,
            observation_matrix=observation_matrix,
            observation_points=observation_points,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        return torch.einsum("bcp,co->bop", coeff_jacobian, obs_basis)

    def mean_jacobian_at_points(
        self,
        theta: Tensor,
        target_points: Optional[Tensor] = None,
        *,
        observation_matrix: Optional[Tensor] = None,
        interpolation_method: Literal["linear", "nearest"] = "linear",
        allow_extrapolation: bool = False,
    ) -> Tensor:
        """在完整场或指定坐标上返回均值关于 ``theta`` 的雅可比。"""
        if target_points is not None and observation_matrix is not None:
            raise ValueError("target_points 和 observation_matrix 不能同时提供")
        if target_points is None and observation_matrix is None:
            return self.mean_jacobian_theta(theta)
        if target_points is not None:
            observation_matrix = self.build_interpolation_matrix(
                target_points,
                method=interpolation_method,
                allow_extrapolation=allow_extrapolation,
            )
        return self.mean_jacobian_observations(theta, observation_matrix=observation_matrix)

    def validate(self, theta_val: Tensor, field_val: Tensor) -> dict[str, float]:
        """在验证集上计算完整场预测误差。"""
        field_val = _to_output_matrix(field_val, dtype=self.dtype, device=self.device)
        pred = self.mean(theta_val)
        error = pred - field_val
        rmse = torch.sqrt(torch.mean(error.square()))
        rel_rmse = rmse / torch.clamp(torch.sqrt(torch.mean(field_val.square())), min=1e-12)
        max_abs = torch.max(torch.abs(error))
        return {
            "rmse": float(rmse.item()),
            "relative_rmse": float(rel_rmse.item()),
            "max_abs": float(max_abs.item()),
        }

    def summary(self) -> dict[str, object]:
        """返回代理模型摘要信息。"""
        self._check_fitted()
        assert self.reducer is not None and self.gp is not None
        info = self.reducer.info()
        return {
            "type": "field",
            "dim_x": self.dim_x,
            "dim_theta": self.dim_theta,
            "field_dim": info.original_dim,
            "has_field_points": self.field_points is not None,
            "reduction_method": info.method,
            "n_components": info.n_components,
            "retained_energy": info.retained_energy,
            "gp_hyperparameters": self.gp.hyperparameters(),
        }
