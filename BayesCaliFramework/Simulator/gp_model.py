# -*- coding: utf-8 -*-
"""
通用独立输出 GP 模型。
上层的 ``ScalarEmulator`` 和 ``FieldEmulator`` 负责组织输入、输出和物理含义。
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from typing import Literal, Optional, Sequence

import torch

try:
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Normalize, Standardize
    from gpytorch.constraints import GreaterThan
    from gpytorch.kernels import MaternKernel, RBFKernel, ScaleKernel
    from gpytorch.mlls import ExactMarginalLogLikelihood
except ImportError as import_error:  # pragma: no cover
    fit_gpytorch_mll = None
    SingleTaskGP = None
    Normalize = None
    Standardize = None
    GreaterThan = None
    MaternKernel = None
    RBFKernel = None
    ScaleKernel = None
    ExactMarginalLogLikelihood = None
    _BOTORCH_IMPORT_ERROR = import_error
else:
    _BOTORCH_IMPORT_ERROR = None

Tensor = torch.Tensor


@dataclass
class GPModelConfig:
    """GP 训练配置。"""

    kernel: Literal["rbf", "matern"] = "matern"
    matern_nu: float = 2.5
    use_ard: bool = True
    learn_noise: bool = False
    deterministic_noise: float = 1e-6
    min_lengthscale: float = 1e-4
    normalize_inputs: bool = True
    standardize_outputs: bool = True
    analytic_derivative_covariance: bool = True
    adam_lr: float = 0.03
    adam_steps: int = 300


@dataclass
class GPValueJacobianPosterior:
    """Finite-dimensional joint posterior of GP values and selected input gradients.

    All tensors are grouped by independent output.  For ``N_v`` value inputs,
    ``N_j`` Jacobian inputs, ``O`` outputs and ``D`` selected input dimensions:

    - ``value_mean`` has shape ``[N_v, O]``.
    - ``value_covariance`` has shape ``[O, N_v, N_v]``.
    - ``jacobian_mean`` has shape ``[N_j, O, D]``.
    - ``jacobian_covariance`` has shape ``[O, N_j * D, N_j * D]``.
    - ``value_jacobian_covariance`` has shape ``[O, N_v, N_j * D]``.
    """

    value_mean: Tensor
    value_covariance: Tensor
    jacobian_mean: Tensor
    jacobian_covariance: Tensor
    value_jacobian_covariance: Tensor
    value_inputs: Tensor
    jacobian_inputs: Tensor
    jacobian_dims: Tensor


def _to_output_matrix(value: Tensor, *, dtype: torch.dtype, device: torch.device) -> Tensor:
    """将输出整理为 ``[n_samples, n_outputs]``。"""
    value = torch.as_tensor(value, dtype=dtype, device=device)
    if value.ndim == 1:
        value = value.unsqueeze(-1)
    if value.ndim != 2:
        raise ValueError("GP 输出必须是一维或二维张量")
    return value


class IndependentOutputGP:
    """
    独立 GP。
    每个输出分量拥有独立核超参数，但共享同一组输入样本。对于标量输出，
    ``output_dim=1``；对于场输出代理，该模型通常拟合 PCA/POD 系数。
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        config: Optional[GPModelConfig] = None,
        dtype: torch.dtype = torch.float64,
        device: Optional[torch.device | str] = None,
    ) -> None:
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.config = GPModelConfig() if config is None else config
        self.dtype = dtype
        self.device = torch.device("cpu") if device is None else torch.device(device)
        self.model = None
        self.is_fitted = False
        self.fit_time_sec = 0.0
        self._rbf_derivative_training_cache: Optional[dict[str, Tensor]] = None

    def _check_dependencies(self) -> None:
        if _BOTORCH_IMPORT_ERROR is not None:
            raise ImportError("训练 GP 需要 botorch 和 gpytorch") from _BOTORCH_IMPORT_ERROR

    def _to_input_matrix(self, value: Tensor) -> Tensor:
        """将输入整理为 ``[n_samples, input_dim]``。"""
        value = torch.as_tensor(value, dtype=self.dtype, device=self.device)
        if value.ndim == 1:
            if self.input_dim == 1:
                value = value.reshape(-1, 1)
            elif value.numel() == self.input_dim:
                value = value.reshape(1, self.input_dim)
            else:
                raise ValueError(
                    f"一维输入长度为 {value.numel()}，无法匹配 input_dim={self.input_dim}"
                )
        if value.ndim != 2:
            raise ValueError("GP 输入必须是一维或二维张量")
        if value.shape[1] != self.input_dim:
            raise ValueError(
                f"GP 输入维度不匹配: expected {self.input_dim}, got {value.shape[1]}"
            )
        return value

    def _build_covar_module(self):
        """构建批量核函数，使每个输出拥有独立超参数。"""
        batch_shape = torch.Size([]) if self.output_dim == 1 else torch.Size([self.output_dim])
        ard_dims = self.input_dim if self.config.use_ard else None
        lengthscale_constraint = GreaterThan(self.config.min_lengthscale)

        if self.config.kernel == "rbf":
            base_kernel = RBFKernel(
                ard_num_dims=ard_dims,
                batch_shape=batch_shape,
                lengthscale_constraint=lengthscale_constraint,
            )
        elif self.config.kernel == "matern":
            base_kernel = MaternKernel(
                nu=self.config.matern_nu,
                ard_num_dims=ard_dims,
                batch_shape=batch_shape,
                lengthscale_constraint=lengthscale_constraint,
            )
        else:
            raise ValueError(f"未知 GP 核函数: {self.config.kernel}")
        return ScaleKernel(base_kernel, batch_shape=batch_shape)

    def fit(
        self,
        input_train: Tensor,
        output_train: Tensor,
        train_yvar: Optional[Tensor] = None,
    ) -> "IndependentOutputGP":
        """训练 GP。"""
        self._check_dependencies()
        input_train = self._to_input_matrix(input_train)
        output_train = _to_output_matrix(output_train, dtype=self.dtype, device=self.device)
        if input_train.shape[0] != output_train.shape[0]:
            raise ValueError("GP 输入和输出的样本数不一致")
        if output_train.shape[1] != self.output_dim:
            raise ValueError(
                f"GP 输出维度不匹配: expected {self.output_dim}, got {output_train.shape[1]}"
            )

        if train_yvar is not None:
            train_yvar = _to_output_matrix(train_yvar, dtype=self.dtype, device=self.device)
        elif not self.config.learn_noise:
            noise = max(float(self.config.deterministic_noise), 1e-12)
            train_yvar = torch.full_like(output_train, noise)

        kwargs = {
            "train_X": input_train,
            "train_Y": output_train,
            "covar_module": self._build_covar_module(),
        }
        if train_yvar is not None:
            kwargs["train_Yvar"] = train_yvar
        if self.config.normalize_inputs:
            kwargs["input_transform"] = Normalize(d=self.input_dim)
        if self.config.standardize_outputs:
            kwargs["outcome_transform"] = Standardize(m=self.output_dim)

        start_time = time.perf_counter()
        self.model = SingleTaskGP(**kwargs).to(device=self.device, dtype=self.dtype)
        mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)

        self.model.train()
        self.model.likelihood.train()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fit_gpytorch_mll(mll)
            except Exception:
                self._fit_adam(mll)

        self.model.eval()
        self.model.likelihood.eval()
        self.is_fitted = True
        self._rbf_derivative_training_cache = None
        self.fit_time_sec = time.perf_counter() - start_time
        return self

    def _fit_adam(self, mll) -> None:
        """L-BFGS 失败时使用 Adam 回退。"""
        assert self.model is not None
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.adam_lr)
        train_x = self.model.train_inputs[0]
        train_y = self.model.train_targets
        for _ in range(int(self.config.adam_steps)):
            optimizer.zero_grad(set_to_none=True)
            output = self.model(train_x)
            loss = -mll(output, train_y)
            loss.sum().backward()
            optimizer.step()

    def predict(self, inputs: Tensor, include_noise: bool = False) -> tuple[Tensor, Tensor]:
        """返回 GP 输出的均值和方差。"""
        if not self.is_fitted:
            raise RuntimeError("GP 尚未训练")
        inputs = self._to_input_matrix(inputs)
        assert self.model is not None
        with torch.no_grad(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            posterior = self.model.posterior(inputs, observation_noise=include_noise)
            mean = posterior.mean
            variance = posterior.variance.clamp_min(0.0)
        return mean, variance

    def _raw_posterior_covariance(self, posterior) -> Tensor:
        covariance = posterior.distribution.covariance_matrix
        if hasattr(covariance, "to_dense"):
            covariance = covariance.to_dense()
        return torch.as_tensor(covariance, dtype=self.dtype, device=self.device)

    def _covariance_by_output(self, posterior, *, n_points: int) -> Tensor:
        """Normalize BoTorch posterior covariance to ``[output_dim, n, n]``."""
        covariance = self._raw_posterior_covariance(posterior)
        variance = torch.as_tensor(posterior.variance, dtype=self.dtype, device=self.device)
        output_dim = int(self.output_dim)
        n_points = int(n_points)

        if covariance.ndim == 3 and covariance.shape[0] == output_dim and covariance.shape[1:] == (n_points, n_points):
            return covariance
        if covariance.ndim == 2 and output_dim == 1 and covariance.shape == (n_points, n_points):
            return covariance.unsqueeze(0)

        if covariance.ndim == 2 and covariance.shape == (n_points * output_dim, n_points * output_dim):
            interleaved = torch.stack(
                [covariance[o::output_dim, o::output_dim] for o in range(output_dim)],
                dim=0,
            )
            blocked = torch.stack(
                [
                    covariance[o * n_points : (o + 1) * n_points, o * n_points : (o + 1) * n_points]
                    for o in range(output_dim)
                ],
                dim=0,
            )
            target_diag = variance.T.reshape(output_dim, n_points)
            interleaved_error = torch.sum(torch.abs(torch.diagonal(interleaved, dim1=-2, dim2=-1) - target_diag))
            blocked_error = torch.sum(torch.abs(torch.diagonal(blocked, dim1=-2, dim2=-1) - target_diag))
            return interleaved if interleaved_error <= blocked_error else blocked

        raise RuntimeError(
            "Unsupported posterior covariance shape: "
            f"{tuple(covariance.shape)} for mean shape {tuple(posterior.mean.shape)}"
        )

    def posterior_full(self, inputs: Tensor, include_noise: bool = False) -> tuple[Tensor, Tensor]:
        """Return posterior mean and full covariance grouped by independent output.

        The covariance has shape ``[output_dim, n_inputs, n_inputs]``.
        Existing ``predict`` remains the marginal-variance convenience API.
        """
        if not self.is_fitted:
            raise RuntimeError("GP 尚未训练")
        inputs = self._to_input_matrix(inputs)
        assert self.model is not None
        with torch.no_grad(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            posterior = self.model.posterior(inputs, observation_noise=include_noise)
            mean = posterior.mean
            covariance = self._covariance_by_output(posterior, n_points=inputs.shape[0])
        return mean, covariance

    def predict_mean(self, inputs: Tensor) -> Tensor:
        """只返回 GP 均值，用于高频似然评估。"""
        if not self.is_fitted:
            raise RuntimeError("GP 尚未训练")
        inputs = self._to_input_matrix(inputs)
        assert self.model is not None
        with torch.no_grad(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.model.posterior(inputs).mean

    def mean_jacobian(self, inputs: Tensor) -> Tensor:
        """
        计算 GP 均值关于输入变量的雅可比。

        返回形状为 ``[batch, output_dim, input_dim]``。
        """
        if not self.is_fitted:
            raise RuntimeError("GP 尚未训练")
        inputs = self._to_input_matrix(inputs).detach().clone().requires_grad_(True)
        assert self.model is not None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mean = self.model.posterior(inputs).mean

        _, output_dim = mean.shape
        if output_dim == 1:
            grad = torch.autograd.grad(
                mean[:, 0].sum(),
                inputs,
                create_graph=False,
                retain_graph=False,
            )[0]
            return grad.unsqueeze(1).detach()

        gradients = []
        for output_index in range(output_dim):
            grad = torch.autograd.grad(
                mean[:, output_index].sum(),
                inputs,
                retain_graph=output_index < output_dim - 1,
                create_graph=False,
            )[0]
            gradients.append(grad)
        return torch.stack(gradients, dim=1).detach()

    def _posterior_cross_covariance_by_output(self, left_inputs: Tensor, right_inputs: Tensor) -> Tensor:
        """Return posterior cross-covariance ``Cov[f(left), f(right)]`` as ``[O, n_l, n_r]``."""
        left_inputs = self._to_input_matrix(left_inputs)
        right_inputs = self._to_input_matrix(right_inputs)
        assert self.model is not None
        combined = torch.cat([left_inputs, right_inputs], dim=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            posterior = self.model.posterior(combined, observation_noise=False)
            covariance = self._covariance_by_output(posterior, n_points=combined.shape[0])
        return covariance[:, : left_inputs.shape[0], left_inputs.shape[0] :]

    def _finite_difference_step(self, inputs: Tensor, dim_index: int) -> Tensor:
        coordinate = inputs[:, int(dim_index)]
        scale = torch.clamp(torch.max(torch.abs(coordinate)), min=1.0)
        return torch.as_tensor(1e-4, dtype=self.dtype, device=self.device) * scale

    def _shift_dimension(self, inputs: Tensor, dim_index: int, step: Tensor) -> Tensor:
        shifted = inputs.detach().clone()
        shifted[:, int(dim_index)] = shifted[:, int(dim_index)] + step
        return shifted

    def _posterior_mean_finite_difference(
        self,
        inputs: Tensor,
        jacobian_dims: Tensor,
    ) -> Tensor:
        """Finite-difference fallback for GP posterior mean gradients."""
        gradients = torch.empty(
            inputs.shape[0],
            self.output_dim,
            jacobian_dims.numel(),
            dtype=self.dtype,
            device=self.device,
        )
        assert self.model is not None
        for dim_position, dim_index_tensor in enumerate(jacobian_dims):
            dim_index = int(dim_index_tensor.item())
            step = self._finite_difference_step(inputs, dim_index)
            plus = self._shift_dimension(inputs, dim_index, step)
            minus = self._shift_dimension(inputs, dim_index, -step)
            with torch.no_grad(), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mean_plus = self.model.posterior(plus).mean
                mean_minus = self.model.posterior(minus).mean
            gradients[:, :, dim_position] = (mean_plus - mean_minus) / (2.0 * step)
        return gradients

    def _covariance_derivatives_finite_difference(
        self,
        value_inputs: Tensor,
        jacobian_inputs: Tensor,
        jacobian_dims: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Finite-difference derivatives of posterior covariance.

        BoTorch/GPyTorch kernels may route covariance through ``torch.cdist``;
        in current PyTorch builds second derivatives of that path are not
        implemented.  Central differences of the posterior cross-covariance are
        slower but avoid relying on second-order autograd and preserve the full
        value-gradient and gradient-gradient covariance blocks.
        """
        n_value = int(value_inputs.shape[0])
        n_jac = int(jacobian_inputs.shape[0])
        n_dims = int(jacobian_dims.numel())
        output_dim = int(self.output_dim)

        value_jacobian_cov = torch.zeros(
            output_dim,
            n_value,
            n_jac,
            n_dims,
            dtype=self.dtype,
            device=self.device,
        )
        jacobian_cov = torch.zeros(
            output_dim,
            n_jac,
            n_dims,
            n_jac,
            n_dims,
            dtype=self.dtype,
            device=self.device,
        )

        for dim_position, dim_index_tensor in enumerate(jacobian_dims):
            dim_index = int(dim_index_tensor.item())
            step = self._finite_difference_step(jacobian_inputs, dim_index)
            right_plus = self._shift_dimension(jacobian_inputs, dim_index, step)
            right_minus = self._shift_dimension(jacobian_inputs, dim_index, -step)
            cross_plus = self._posterior_cross_covariance_by_output(value_inputs, right_plus)
            cross_minus = self._posterior_cross_covariance_by_output(value_inputs, right_minus)
            value_jacobian_cov[:, :, :, dim_position] = (cross_plus - cross_minus) / (2.0 * step)

        for left_dim_position, left_dim_tensor in enumerate(jacobian_dims):
            left_dim = int(left_dim_tensor.item())
            left_step = self._finite_difference_step(jacobian_inputs, left_dim)
            left_plus = self._shift_dimension(jacobian_inputs, left_dim, left_step)
            left_minus = self._shift_dimension(jacobian_inputs, left_dim, -left_step)
            for right_dim_position, right_dim_tensor in enumerate(jacobian_dims):
                right_dim = int(right_dim_tensor.item())
                right_step = self._finite_difference_step(jacobian_inputs, right_dim)
                right_plus = self._shift_dimension(jacobian_inputs, right_dim, right_step)
                right_minus = self._shift_dimension(jacobian_inputs, right_dim, -right_step)
                mixed = (
                    self._posterior_cross_covariance_by_output(left_plus, right_plus)
                    - self._posterior_cross_covariance_by_output(left_plus, right_minus)
                    - self._posterior_cross_covariance_by_output(left_minus, right_plus)
                    + self._posterior_cross_covariance_by_output(left_minus, right_minus)
                ) / (4.0 * left_step * right_step)
                jacobian_cov[:, :, left_dim_position, :, right_dim_position] = mixed

        jacobian_covariance = jacobian_cov.reshape(output_dim, n_jac * n_dims, n_jac * n_dims)
        jacobian_covariance = 0.5 * (jacobian_covariance + jacobian_covariance.transpose(-1, -2))
        value_jacobian_covariance = value_jacobian_cov.reshape(output_dim, n_value, n_jac * n_dims)
        return value_jacobian_covariance, jacobian_covariance

    def _input_derivative_scale(self, jacobian_dims: Tensor) -> Tensor:
        assert self.model is not None
        if self.config.normalize_inputs and hasattr(self.model, "input_transform"):
            transform = self.model.input_transform
            coefficient = getattr(transform, "coefficient", None)
            if coefficient is not None:
                coefficient = torch.as_tensor(coefficient, dtype=self.dtype, device=self.device).reshape(-1)
                if coefficient.numel() == self.input_dim:
                    selected = coefficient.index_select(0, jacobian_dims)
                    return torch.reciprocal(torch.clamp(selected, min=torch.finfo(self.dtype).tiny))
        return torch.ones(jacobian_dims.numel(), dtype=self.dtype, device=self.device)

    def _output_covariance_scale(self) -> Tensor:
        assert self.model is not None
        if self.config.standardize_outputs and hasattr(self.model, "outcome_transform"):
            stdvs = getattr(self.model.outcome_transform, "stdvs", None)
            if stdvs is not None:
                stdvs = torch.as_tensor(stdvs, dtype=self.dtype, device=self.device).reshape(-1)
                if stdvs.numel() == self.output_dim:
                    return stdvs.square()
        return torch.ones(self.output_dim, dtype=self.dtype, device=self.device)

    def _transformed_query_inputs(self, inputs: Tensor) -> Tensor:
        inputs = self._to_input_matrix(inputs)
        assert self.model is not None
        if self.config.normalize_inputs and hasattr(self.model, "transform_inputs"):
            with torch.no_grad():
                return self.model.transform_inputs(inputs).detach()
        return inputs.detach()

    def _training_inputs_by_output(self) -> Tensor:
        assert self.model is not None
        train_x = torch.as_tensor(self.model.train_inputs[0], dtype=self.dtype, device=self.device).detach()
        if train_x.ndim == 2:
            train_x = train_x.reshape(1, train_x.shape[0], train_x.shape[1])
            if self.output_dim > 1:
                train_x = train_x.expand(self.output_dim, -1, -1)
        if train_x.ndim != 3 or train_x.shape[0] != self.output_dim or train_x.shape[-1] != self.input_dim:
            raise RuntimeError(f"Unsupported transformed training input shape: {tuple(train_x.shape)}")
        return train_x

    def _rbf_hyperparameters_by_output(self) -> tuple[Tensor, Tensor, Tensor]:
        assert self.model is not None
        covar = self.model.covar_module
        lengthscale = covar.base_kernel.lengthscale.detach().to(dtype=self.dtype, device=self.device)
        outputscale = covar.outputscale.detach().to(dtype=self.dtype, device=self.device)
        if lengthscale.ndim == 2:
            lengthscale = lengthscale.reshape(1, -1)
        elif lengthscale.ndim == 3:
            lengthscale = lengthscale.reshape(lengthscale.shape[0], -1)
        else:
            raise RuntimeError(f"Unsupported RBF lengthscale shape: {tuple(lengthscale.shape)}")
        if lengthscale.shape[0] == 1 and self.output_dim > 1:
            lengthscale = lengthscale.expand(self.output_dim, -1)
        if lengthscale.shape != (self.output_dim, self.input_dim):
            raise RuntimeError(f"RBF lengthscale shape mismatch: {tuple(lengthscale.shape)}")
        outputscale = outputscale.reshape(-1)
        if outputscale.numel() == 1 and self.output_dim > 1:
            outputscale = outputscale.expand(self.output_dim)
        if outputscale.numel() != self.output_dim:
            raise RuntimeError(f"RBF outputscale shape mismatch: {tuple(outputscale.shape)}")
        noise = self.model.likelihood.noise.detach().to(dtype=self.dtype, device=self.device)
        if noise.ndim == 1:
            noise = noise.reshape(1, -1)
            if self.output_dim > 1:
                noise = noise.expand(self.output_dim, -1)
        if noise.ndim != 2 or noise.shape[0] != self.output_dim:
            raise RuntimeError(f"Likelihood noise shape mismatch: {tuple(noise.shape)}")
        return lengthscale, outputscale, noise

    def _rbf_kernel_matrix(self, left: Tensor, right: Tensor, *, lengthscale: Tensor, outputscale: Tensor) -> Tensor:
        scaled = (left.unsqueeze(1) - right.unsqueeze(0)) / lengthscale.reshape(1, 1, -1)
        return outputscale.reshape(()) * torch.exp(-0.5 * torch.sum(scaled.square(), dim=-1))

    def _rbf_kernel_matrix_batched(
        self,
        left: Tensor,
        right: Tensor,
        *,
        lengthscale: Tensor,
        outputscale: Tensor,
    ) -> Tensor:
        scaled = (left.unsqueeze(2) - right.unsqueeze(1)) / lengthscale.reshape(1, 1, 1, -1)
        return outputscale.reshape(()) * torch.exp(-0.5 * torch.sum(scaled.square(), dim=-1))

    def _supports_analytic_derivative_kernel(self) -> bool:
        if not self.config.analytic_derivative_covariance:
            return False
        if self.config.kernel == "rbf":
            return True
        return self.config.kernel == "matern" and abs(float(self.config.matern_nu) - 2.5) < 1e-12

    def _matern52_kernel_terms(
        self,
        left: Tensor,
        right: Tensor,
        *,
        lengthscale: Tensor,
        outputscale: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        scaled = (left.unsqueeze(1) - right.unsqueeze(0)) / lengthscale.reshape(1, 1, -1)
        q = torch.sum(scaled.square(), dim=-1)
        rho = torch.sqrt(torch.clamp(q, min=0.0))
        sqrt5 = torch.as_tensor(5.0, dtype=self.dtype, device=self.device).sqrt()
        exp_term = torch.exp(-sqrt5 * rho)
        outputscale = outputscale.reshape(())
        kernel = outputscale * (1.0 + sqrt5 * rho + (5.0 / 3.0) * q) * exp_term
        d_k_d_q = outputscale * (-(5.0 / 6.0)) * (1.0 + sqrt5 * rho) * exp_term
        d2_k_d_q2 = outputscale * (25.0 / 12.0) * exp_term
        return kernel, d_k_d_q, d2_k_d_q2

    def _matern52_kernel_terms_batched(
        self,
        left: Tensor,
        right: Tensor,
        *,
        lengthscale: Tensor,
        outputscale: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        scaled = (left.unsqueeze(2) - right.unsqueeze(1)) / lengthscale.reshape(1, 1, 1, -1)
        q = torch.sum(scaled.square(), dim=-1)
        rho = torch.sqrt(torch.clamp(q, min=0.0))
        sqrt5 = torch.as_tensor(5.0, dtype=self.dtype, device=self.device).sqrt()
        exp_term = torch.exp(-sqrt5 * rho)
        outputscale = outputscale.reshape(())
        kernel = outputscale * (1.0 + sqrt5 * rho + (5.0 / 3.0) * q) * exp_term
        d_k_d_q = outputscale * (-(5.0 / 6.0)) * (1.0 + sqrt5 * rho) * exp_term
        d2_k_d_q2 = outputscale * (25.0 / 12.0) * exp_term
        return kernel, d_k_d_q, d2_k_d_q2

    def _analytic_kernel_matrix(
        self,
        left: Tensor,
        right: Tensor,
        *,
        lengthscale: Tensor,
        outputscale: Tensor,
    ) -> Tensor:
        if self.config.kernel == "rbf":
            return self._rbf_kernel_matrix(left, right, lengthscale=lengthscale, outputscale=outputscale)
        if self.config.kernel == "matern" and abs(float(self.config.matern_nu) - 2.5) < 1e-12:
            return self._matern52_kernel_terms(
                left,
                right,
                lengthscale=lengthscale,
                outputscale=outputscale,
            )[0]
        raise NotImplementedError("analytic derivative covariance supports RBF and Matern nu=2.5 only")

    def _analytic_kernel_matrix_batched(
        self,
        left: Tensor,
        right: Tensor,
        *,
        lengthscale: Tensor,
        outputscale: Tensor,
    ) -> Tensor:
        if self.config.kernel == "rbf":
            return self._rbf_kernel_matrix_batched(left, right, lengthscale=lengthscale, outputscale=outputscale)
        if self.config.kernel == "matern" and abs(float(self.config.matern_nu) - 2.5) < 1e-12:
            return self._matern52_kernel_terms_batched(
                left,
                right,
                lengthscale=lengthscale,
                outputscale=outputscale,
            )[0]
        raise NotImplementedError("analytic derivative covariance supports RBF and Matern nu=2.5 only")

    def _analytic_value_right_derivative(
        self,
        left: Tensor,
        right: Tensor,
        *,
        lengthscale: Tensor,
        outputscale: Tensor,
        derivative_dims: Tensor,
        derivative_scale: Tensor,
    ) -> Tensor:
        diff = left[:, None, :].index_select(2, derivative_dims) - right[None, :, :].index_select(2, derivative_dims)
        lengthscale_dims = lengthscale.index_select(0, derivative_dims)
        inv_l2 = torch.reciprocal(torch.clamp(lengthscale_dims.square(), min=torch.finfo(self.dtype).tiny))
        if self.config.kernel == "rbf":
            kernel = self._rbf_kernel_matrix(left, right, lengthscale=lengthscale, outputscale=outputscale)
            return kernel.unsqueeze(-1) * diff * (derivative_scale * inv_l2).reshape(1, 1, -1)
        _, d_k_d_q, _ = self._matern52_kernel_terms(
            left,
            right,
            lengthscale=lengthscale,
            outputscale=outputscale,
        )
        return -2.0 * d_k_d_q.unsqueeze(-1) * diff * (derivative_scale * inv_l2).reshape(1, 1, -1)

    def _analytic_value_right_derivative_batched(
        self,
        left: Tensor,
        right: Tensor,
        *,
        lengthscale: Tensor,
        outputscale: Tensor,
        derivative_dims: Tensor,
        derivative_scale: Tensor,
    ) -> Tensor:
        diff = left[:, :, None, :].index_select(3, derivative_dims) - right[:, None, :, :].index_select(3, derivative_dims)
        lengthscale_dims = lengthscale.index_select(0, derivative_dims)
        inv_l2 = torch.reciprocal(torch.clamp(lengthscale_dims.square(), min=torch.finfo(self.dtype).tiny))
        if self.config.kernel == "rbf":
            kernel = self._rbf_kernel_matrix_batched(left, right, lengthscale=lengthscale, outputscale=outputscale)
            return kernel.unsqueeze(-1) * diff * (derivative_scale * inv_l2).reshape(1, 1, 1, -1)
        _, d_k_d_q, _ = self._matern52_kernel_terms_batched(
            left,
            right,
            lengthscale=lengthscale,
            outputscale=outputscale,
        )
        return -2.0 * d_k_d_q.unsqueeze(-1) * diff * (derivative_scale * inv_l2).reshape(1, 1, 1, -1)

    def _analytic_prior_second_derivative(
        self,
        left: Tensor,
        right: Tensor,
        *,
        lengthscale: Tensor,
        outputscale: Tensor,
        derivative_dims: Tensor,
        derivative_scale: Tensor,
    ) -> Tensor:
        n_dims = int(derivative_dims.numel())
        diff = left[:, None, :].index_select(2, derivative_dims) - right[None, :, :].index_select(2, derivative_dims)
        lengthscale_dims = lengthscale.index_select(0, derivative_dims)
        inv_l2 = torch.reciprocal(torch.clamp(lengthscale_dims.square(), min=torch.finfo(self.dtype).tiny))
        eye = torch.eye(n_dims, dtype=self.dtype, device=self.device).reshape(1, 1, n_dims, n_dims)
        if self.config.kernel == "rbf":
            kernel = self._rbf_kernel_matrix(left, right, lengthscale=lengthscale, outputscale=outputscale)
            prior_second = (
                eye * inv_l2.reshape(1, 1, n_dims, 1)
                - diff.unsqueeze(-1)
                * diff.unsqueeze(-2)
                * inv_l2.reshape(1, 1, n_dims, 1)
                * inv_l2.reshape(1, 1, 1, n_dims)
            )
            prior_second = kernel.reshape(left.shape[0], right.shape[0], 1, 1) * prior_second
        else:
            _, d_k_d_q, d2_k_d_q2 = self._matern52_kernel_terms(
                left,
                right,
                lengthscale=lengthscale,
                outputscale=outputscale,
            )
            prior_second = (
                -4.0
                * d2_k_d_q2.unsqueeze(-1).unsqueeze(-1)
                * diff.unsqueeze(-1)
                * diff.unsqueeze(-2)
                * inv_l2.reshape(1, 1, n_dims, 1)
                * inv_l2.reshape(1, 1, 1, n_dims)
                - 2.0
                * d_k_d_q.unsqueeze(-1).unsqueeze(-1)
                * eye
                * inv_l2.reshape(1, 1, n_dims, 1)
            )
        return (
            prior_second
            * derivative_scale.reshape(1, 1, n_dims, 1)
            * derivative_scale.reshape(1, 1, 1, n_dims)
        )

    def _analytic_prior_second_derivative_batched(
        self,
        left: Tensor,
        right: Tensor,
        *,
        lengthscale: Tensor,
        outputscale: Tensor,
        derivative_dims: Tensor,
        derivative_scale: Tensor,
    ) -> Tensor:
        n_dims = int(derivative_dims.numel())
        diff = left[:, :, None, :].index_select(3, derivative_dims) - right[:, None, :, :].index_select(3, derivative_dims)
        lengthscale_dims = lengthscale.index_select(0, derivative_dims)
        inv_l2 = torch.reciprocal(torch.clamp(lengthscale_dims.square(), min=torch.finfo(self.dtype).tiny))
        eye = torch.eye(n_dims, dtype=self.dtype, device=self.device).reshape(1, 1, 1, n_dims, n_dims)
        if self.config.kernel == "rbf":
            kernel = self._rbf_kernel_matrix_batched(left, right, lengthscale=lengthscale, outputscale=outputscale)
            prior_second = (
                eye * inv_l2.reshape(1, 1, 1, n_dims, 1)
                - diff.unsqueeze(-1)
                * diff.unsqueeze(-2)
                * inv_l2.reshape(1, 1, 1, n_dims, 1)
                * inv_l2.reshape(1, 1, 1, 1, n_dims)
            )
            prior_second = kernel.reshape(left.shape[0], left.shape[1], right.shape[1], 1, 1) * prior_second
        else:
            _, d_k_d_q, d2_k_d_q2 = self._matern52_kernel_terms_batched(
                left,
                right,
                lengthscale=lengthscale,
                outputscale=outputscale,
            )
            prior_second = (
                -4.0
                * d2_k_d_q2.unsqueeze(-1).unsqueeze(-1)
                * diff.unsqueeze(-1)
                * diff.unsqueeze(-2)
                * inv_l2.reshape(1, 1, 1, n_dims, 1)
                * inv_l2.reshape(1, 1, 1, 1, n_dims)
                - 2.0
                * d_k_d_q.unsqueeze(-1).unsqueeze(-1)
                * eye
                * inv_l2.reshape(1, 1, 1, n_dims, 1)
            )
        return (
            prior_second
            * derivative_scale.reshape(1, 1, 1, n_dims, 1)
            * derivative_scale.reshape(1, 1, 1, 1, n_dims)
        )

    def _rbf_derivative_training_terms(self) -> dict[str, Tensor]:
        """Return cached training-side terms for analytic derivative covariances."""
        cache = self._rbf_derivative_training_cache
        if cache is not None:
            return cache
        if not self._supports_analytic_derivative_kernel():
            raise NotImplementedError("analytic derivative covariance supports RBF and Matern nu=2.5 only")
        if not self.is_fitted:
            raise RuntimeError("GP 灏忔碍婀拋顓犵矊")
        train_x = self._training_inputs_by_output()
        lengthscales, outputscales, noises = self._rbf_hyperparameters_by_output()
        output_cov_scale = self._output_covariance_scale()
        n_train = int(train_x.shape[1])
        eye_train = torch.eye(n_train, dtype=self.dtype, device=self.device)
        k_invs = torch.empty(
            self.output_dim,
            n_train,
            n_train,
            dtype=self.dtype,
            device=self.device,
        )
        for output_index in range(self.output_dim):
            k_xx = self._analytic_kernel_matrix(
                train_x[output_index],
                train_x[output_index],
                lengthscale=lengthscales[output_index],
                outputscale=outputscales[output_index],
            )
            k_xx = k_xx + torch.diag(noises[output_index])
            jitter = 1e-10
            last_error: Optional[RuntimeError] = None
            for _ in range(8):
                try:
                    chol = torch.linalg.cholesky(k_xx + eye_train * jitter)
                    break
                except RuntimeError as exc:
                    last_error = exc
                    jitter *= 10.0
            else:
                raise RuntimeError("analytic RBF derivative covariance Cholesky failed") from last_error
            k_invs[output_index] = torch.cholesky_solve(eye_train, chol)
        cache = {
            "train_x": train_x,
            "lengthscales": lengthscales,
            "outputscales": outputscales,
            "output_cov_scale": output_cov_scale,
            "k_invs": k_invs,
        }
        self._rbf_derivative_training_cache = cache
        return cache

    def value_jacobian_posterior_batch_rbf(
        self,
        value_inputs: Tensor,
        *,
        jacobian_inputs: Tensor,
        jacobian_dims: Sequence[int] | Tensor,
        include_value_noise: bool = False,
    ) -> GPValueJacobianPosterior:
        """Batched exact value/Jacobian posterior for the analytic kernel path.

        ``value_inputs`` has shape ``[B, N_v, D]`` and ``jacobian_inputs`` has
        shape ``[B, N_j, D]``.  The returned tensors carry the same leading
        batch dimension.  This is algebraically the same posterior used by the
        single-theta path; it only batches the fixed-kernel linear algebra.
        """
        if not self._supports_analytic_derivative_kernel():
            raise NotImplementedError(
                "batched value/Jacobian posterior supports analytic RBF and Matern nu=2.5 only"
            )
        if include_value_noise:
            raise NotImplementedError("batched value/Jacobian posterior currently expects include_value_noise=False")
        if not self.is_fitted:
            raise RuntimeError("GP 灏氭湭璁粌")
        value_inputs = torch.as_tensor(value_inputs, dtype=self.dtype, device=self.device)
        jacobian_inputs = torch.as_tensor(jacobian_inputs, dtype=self.dtype, device=self.device)
        if value_inputs.ndim != 3 or jacobian_inputs.ndim != 3:
            raise ValueError("batched posterior inputs must have shape [B, N, input_dim]")
        if value_inputs.shape[0] != jacobian_inputs.shape[0]:
            raise ValueError("value_inputs and jacobian_inputs must have the same batch size")
        if value_inputs.shape[-1] != self.input_dim or jacobian_inputs.shape[-1] != self.input_dim:
            raise ValueError("batched posterior input dimension mismatch")

        batch_size = int(value_inputs.shape[0])
        n_value = int(value_inputs.shape[1])
        n_jac = int(jacobian_inputs.shape[1])
        derivative_dims = torch.as_tensor(jacobian_dims, dtype=torch.long, device=self.device).reshape(-1)
        if derivative_dims.numel() == 0:
            raise ValueError("jacobian_dims cannot be empty")
        n_dims = int(derivative_dims.numel())

        value_flat = value_inputs.reshape(batch_size * n_value, self.input_dim)
        jacobian_flat = jacobian_inputs.reshape(batch_size * n_jac, self.input_dim)
        value_mean_flat, value_covariance_full = self.posterior_full(value_flat, include_noise=False)
        value_mean = value_mean_flat.reshape(batch_size, n_value, self.output_dim)
        jacobian_mean_full = self.mean_jacobian(jacobian_flat).reshape(
            batch_size,
            n_jac,
            self.output_dim,
            self.input_dim,
        )
        jacobian_mean = jacobian_mean_full.index_select(-1, derivative_dims)

        value_z = self._transformed_query_inputs(value_flat).reshape(batch_size, n_value, self.input_dim)
        jacobian_z = self._transformed_query_inputs(jacobian_flat).reshape(batch_size, n_jac, self.input_dim)
        training_terms = self._rbf_derivative_training_terms()
        train_x = training_terms["train_x"]
        lengthscales = training_terms["lengthscales"]
        outputscales = training_terms["outputscales"]
        output_cov_scale = training_terms["output_cov_scale"]
        k_invs = training_terms["k_invs"]
        derivative_scale = self._input_derivative_scale(derivative_dims)

        value_covariance = torch.empty(
            batch_size,
            self.output_dim,
            n_value,
            n_value,
            dtype=self.dtype,
            device=self.device,
        )
        value_jacobian_covariance = torch.empty(
            batch_size,
            self.output_dim,
            n_value,
            n_jac * n_dims,
            dtype=self.dtype,
            device=self.device,
        )
        jacobian_covariance = torch.empty(
            batch_size,
            self.output_dim,
            n_jac * n_dims,
            n_jac * n_dims,
            dtype=self.dtype,
            device=self.device,
        )

        value_block_indices = torch.arange(
            batch_size * n_value,
            dtype=torch.long,
            device=self.device,
        ).reshape(batch_size, n_value)
        for output_index in range(self.output_dim):
            x_train = train_x[output_index]
            lengthscale = lengthscales[output_index]
            outputscale = outputscales[output_index]
            output_factor = output_cov_scale[output_index]
            k_inv = k_invs[output_index]
            x_train_batch = x_train.reshape(1, x_train.shape[0], self.input_dim).expand(batch_size, -1, -1)

            k_vx = self._analytic_kernel_matrix_batched(
                value_z,
                x_train_batch,
                lengthscale=lengthscale,
                outputscale=outputscale,
            )
            cov_full = value_covariance_full[output_index]
            value_covariance[:, output_index] = cov_full[
                value_block_indices[:, :, None],
                value_block_indices[:, None, :],
            ]

            d_right_vj = self._analytic_value_right_derivative_batched(
                value_z,
                jacobian_z,
                lengthscale=lengthscale,
                outputscale=outputscale,
                derivative_dims=derivative_dims,
                derivative_scale=derivative_scale,
            )
            d_right_xj = self._analytic_value_right_derivative_batched(
                x_train_batch,
                jacobian_z,
                lengthscale=lengthscale,
                outputscale=outputscale,
                derivative_dims=derivative_dims,
                derivative_scale=derivative_scale,
            )
            value_jac_correction = torch.einsum("bvn,nm,bmjd->bvjd", k_vx, k_inv, d_right_xj)
            value_jac = (d_right_vj - value_jac_correction).reshape(batch_size, n_value, n_jac * n_dims)
            value_jacobian_covariance[:, output_index] = output_factor * value_jac

            prior_second = self._analytic_prior_second_derivative_batched(
                jacobian_z,
                jacobian_z,
                lengthscale=lengthscale,
                outputscale=outputscale,
                derivative_dims=derivative_dims,
                derivative_scale=derivative_scale,
            )
            d_left_jx = self._analytic_value_right_derivative_batched(
                x_train_batch,
                jacobian_z,
                lengthscale=lengthscale,
                outputscale=outputscale,
                derivative_dims=derivative_dims,
                derivative_scale=derivative_scale,
            ).permute(0, 2, 1, 3)
            posterior_correction = torch.einsum("band,nm,bmcj->bacdj", d_left_jx, k_inv, d_right_xj)
            jac_cov = (prior_second - posterior_correction).permute(0, 1, 3, 2, 4).reshape(
                batch_size,
                n_jac * n_dims,
                n_jac * n_dims,
            )
            jacobian_covariance[:, output_index] = output_factor * 0.5 * (
                jac_cov + jac_cov.transpose(-1, -2)
            )

        return GPValueJacobianPosterior(
            value_mean=value_mean.detach(),
            value_covariance=value_covariance.detach(),
            jacobian_mean=jacobian_mean.detach(),
            jacobian_covariance=jacobian_covariance.detach(),
            value_jacobian_covariance=value_jacobian_covariance.detach(),
            value_inputs=value_inputs.detach(),
            jacobian_inputs=jacobian_inputs.detach(),
            jacobian_dims=derivative_dims.detach(),
        )

    def _covariance_derivatives_rbf_analytic(
        self,
        value_inputs: Tensor,
        jacobian_inputs: Tensor,
        jacobian_dims: Tensor,
    ) -> Optional[tuple[Tensor, Tensor]]:
        if not self._supports_analytic_derivative_kernel():
            return None
        if not self.is_fitted:
            raise RuntimeError("GP 灏氭湭璁粌")
        assert self.model is not None

        value_z = self._transformed_query_inputs(value_inputs)
        jacobian_z = self._transformed_query_inputs(jacobian_inputs)
        training_terms = self._rbf_derivative_training_terms()
        train_x = training_terms["train_x"]
        lengthscales = training_terms["lengthscales"]
        outputscales = training_terms["outputscales"]
        output_cov_scale = training_terms["output_cov_scale"]
        k_invs = training_terms["k_invs"]
        derivative_dims = torch.as_tensor(jacobian_dims, dtype=torch.long, device=self.device).reshape(-1)
        derivative_scale = self._input_derivative_scale(derivative_dims)

        n_value = int(value_z.shape[0])
        n_jac = int(jacobian_z.shape[0])
        n_dims = int(derivative_dims.numel())
        value_jacobian_cov = torch.empty(
            self.output_dim,
            n_value,
            n_jac * n_dims,
            dtype=self.dtype,
            device=self.device,
        )
        jacobian_covariance = torch.empty(
            self.output_dim,
            n_jac * n_dims,
            n_jac * n_dims,
            dtype=self.dtype,
            device=self.device,
        )

        for output_index in range(self.output_dim):
            x_train = train_x[output_index]
            lengthscale = lengthscales[output_index]
            outputscale = outputscales[output_index]
            output_factor = output_cov_scale[output_index]
            k_inv = k_invs[output_index]

            d_right_vj = self._analytic_value_right_derivative(
                value_z,
                jacobian_z,
                lengthscale=lengthscale,
                outputscale=outputscale,
                derivative_dims=derivative_dims,
                derivative_scale=derivative_scale,
            )

            k_vx = self._analytic_kernel_matrix(value_z, x_train, lengthscale=lengthscale, outputscale=outputscale)
            d_right_xj = self._analytic_value_right_derivative(
                x_train,
                jacobian_z,
                lengthscale=lengthscale,
                outputscale=outputscale,
                derivative_dims=derivative_dims,
                derivative_scale=derivative_scale,
            )
            value_correction = torch.einsum("vn,nm,mjd->vjd", k_vx, k_inv, d_right_xj)
            value_jac = (d_right_vj - value_correction).reshape(n_value, n_jac * n_dims)

            prior_second = self._analytic_prior_second_derivative(
                jacobian_z,
                jacobian_z,
                lengthscale=lengthscale,
                outputscale=outputscale,
                derivative_dims=derivative_dims,
                derivative_scale=derivative_scale,
            )
            d_left_jx = self._analytic_value_right_derivative(
                x_train,
                jacobian_z,
                lengthscale=lengthscale,
                outputscale=outputscale,
                derivative_dims=derivative_dims,
                derivative_scale=derivative_scale,
            ).permute(1, 0, 2)
            posterior_correction = torch.einsum("and,nm,mbj->abdj", d_left_jx, k_inv, d_right_xj)
            jac_cov = (prior_second - posterior_correction).permute(0, 2, 1, 3).reshape(n_jac * n_dims, n_jac * n_dims)

            value_jacobian_cov[output_index] = output_factor * value_jac
            jacobian_covariance[output_index] = output_factor * 0.5 * (jac_cov + jac_cov.T)

        return value_jacobian_cov.detach(), jacobian_covariance.detach()

    def value_jacobian_posterior(
        self,
        value_inputs: Tensor,
        *,
        jacobian_inputs: Optional[Tensor] = None,
        jacobian_dims: Optional[Sequence[int] | Tensor] = None,
        include_value_noise: bool = False,
    ) -> GPValueJacobianPosterior:
        """Return the joint posterior of GP values and selected input gradients.

        The derivative covariance is obtained by differentiating the finite
        posterior cross-covariance with separate value and Jacobian input
        tensors.  This keeps the first and second kernel arguments distinct,
        which is necessary for correct gradient covariance.
        """
        if not self.is_fitted:
            raise RuntimeError("GP 尚未训练")
        value_inputs = self._to_input_matrix(value_inputs)
        jacobian_inputs = value_inputs if jacobian_inputs is None else self._to_input_matrix(jacobian_inputs)
        if jacobian_dims is None:
            jacobian_dims_tensor = torch.arange(self.input_dim, dtype=torch.long, device=self.device)
        else:
            jacobian_dims_tensor = torch.as_tensor(jacobian_dims, dtype=torch.long, device=self.device).reshape(-1)
        if jacobian_dims_tensor.numel() == 0:
            raise ValueError("jacobian_dims cannot be empty")
        if torch.any(jacobian_dims_tensor < 0) or torch.any(jacobian_dims_tensor >= self.input_dim):
            raise ValueError("jacobian_dims contains an out-of-range input dimension")

        value_mean, value_covariance = self.posterior_full(value_inputs, include_noise=include_value_noise)

        jacobian_inputs_for_mean = jacobian_inputs.detach().clone().requires_grad_(True)
        assert self.model is not None
        n_jac = int(jacobian_inputs.shape[0])
        output_dim = int(self.output_dim)
        n_dims = int(jacobian_dims_tensor.numel())
        jacobian_mean = torch.empty(
            n_jac,
            output_dim,
            n_dims,
            dtype=self.dtype,
            device=self.device,
        )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                jacobian_mean_values = self.model.posterior(jacobian_inputs_for_mean).mean
            for output_index in range(output_dim):
                grad = torch.autograd.grad(
                    jacobian_mean_values[:, output_index].sum(),
                    jacobian_inputs_for_mean,
                    retain_graph=output_index < output_dim - 1,
                    create_graph=False,
                )[0]
                jacobian_mean[:, output_index, :] = grad.index_select(1, jacobian_dims_tensor)
        except (NotImplementedError, RuntimeError):
            jacobian_mean = self._posterior_mean_finite_difference(
                jacobian_inputs,
                jacobian_dims_tensor,
            )

        analytic_covariances = self._covariance_derivatives_rbf_analytic(
            value_inputs,
            jacobian_inputs,
            jacobian_dims_tensor,
        )
        if analytic_covariances is None:
            value_jacobian_covariance, jacobian_covariance = self._covariance_derivatives_finite_difference(
                value_inputs,
                jacobian_inputs,
                jacobian_dims_tensor,
            )
        else:
            value_jacobian_covariance, jacobian_covariance = analytic_covariances

        return GPValueJacobianPosterior(
            value_mean=value_mean.detach(),
            value_covariance=value_covariance.detach(),
            jacobian_mean=jacobian_mean.detach(),
            jacobian_covariance=jacobian_covariance.detach(),
            value_jacobian_covariance=value_jacobian_covariance.detach(),
            value_inputs=value_inputs.detach(),
            jacobian_inputs=jacobian_inputs.detach(),
            jacobian_dims=jacobian_dims_tensor.detach(),
        )

    def hyperparameters(self) -> dict[str, Tensor | float | str]:
        """返回主要 GP 超参数。"""
        if not self.is_fitted:
            raise RuntimeError("GP 尚未训练")
        assert self.model is not None
        covar = self.model.covar_module
        base = covar.base_kernel
        result: dict[str, Tensor | float | str] = {
            "kernel": self.config.kernel,
            "analytic_derivative_covariance": bool(self._supports_analytic_derivative_kernel()),
            "outputscale": covar.outputscale.detach().cpu(),
            "lengthscale": base.lengthscale.detach().cpu(),
            "fit_time_sec": float(self.fit_time_sec),
        }
        if hasattr(self.model.likelihood, "noise"):
            result["noise"] = self.model.likelihood.noise.detach().cpu()
        return result
