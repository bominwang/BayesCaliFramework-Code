# -*- coding: utf-8 -*-
"""Dense block kernels for full Bayesian KOH."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

Tensor = torch.Tensor


@dataclass
class FullKOHKernelParams:
    eta_lengthscale: Tensor
    eta_outputscale: Tensor
    delta_lengthscale: Tensor
    delta_outputscale: Tensor
    obs_noise_var: Tensor
    sim_noise_var: Tensor


class FullKOHBlockKernel:
    """KOH block covariance.

    The stacked training data are ordered as field observations followed by
    simulator observations.  The eta kernel is evaluated on the full
    ``[x, theta]`` inputs for both blocks.  The delta and observation-noise
    kernels are only active on the field block.  The simulator-noise kernel is
    only active on the simulator block.
    """

    def __init__(
        self,
        *,
        dim_x: int,
        dim_theta: int,
        kernel: Literal["rbf", "matern32", "matern52"] = "rbf",
        jitter: float = 1e-8,
    ) -> None:
        self.dim_x = int(dim_x)
        self.dim_theta = int(dim_theta)
        self.input_dim = self.dim_x + self.dim_theta
        self.kernel = kernel
        self.jitter = float(jitter)
        if self.kernel not in {"rbf", "matern32", "matern52"}:
            raise ValueError("kernel must be 'rbf', 'matern32', or 'matern52'")

    @staticmethod
    def _as_scalar(value: Tensor, *, dtype: torch.dtype, device: torch.device) -> Tensor:
        return torch.as_tensor(value, dtype=dtype, device=device).reshape(()).clamp_min(torch.finfo(dtype).tiny)

    def _stationary_kernel(
        self,
        left: Tensor,
        right: Tensor,
        *,
        lengthscale: Tensor,
        outputscale: Tensor,
    ) -> Tensor:
        lengthscale = torch.as_tensor(lengthscale, dtype=left.dtype, device=left.device).reshape(1, 1, -1)
        outputscale = self._as_scalar(outputscale, dtype=left.dtype, device=left.device)
        scaled = (left.unsqueeze(1) - right.unsqueeze(0)) / lengthscale.clamp_min(torch.finfo(left.dtype).tiny)
        r2 = torch.sum(scaled.square(), dim=-1).clamp_min(0.0)
        if self.kernel == "rbf":
            return outputscale * torch.exp(-0.5 * r2)
        r = torch.sqrt(r2 + torch.finfo(left.dtype).eps)
        if self.kernel == "matern32":
            sqrt3 = torch.sqrt(torch.tensor(3.0, dtype=left.dtype, device=left.device))
            return outputscale * (1.0 + sqrt3 * r) * torch.exp(-sqrt3 * r)
        sqrt5 = torch.sqrt(torch.tensor(5.0, dtype=left.dtype, device=left.device))
        return outputscale * (1.0 + sqrt5 * r + (5.0 / 3.0) * r2) * torch.exp(-sqrt5 * r)

    def eta_covariance(self, left: Tensor, right: Tensor, params: FullKOHKernelParams) -> Tensor:
        return self._stationary_kernel(
            left,
            right,
            lengthscale=params.eta_lengthscale,
            outputscale=params.eta_outputscale,
        )

    def delta_covariance(self, left_x: Tensor, right_x: Tensor, params: FullKOHKernelParams) -> Tensor:
        return self._stationary_kernel(
            left_x,
            right_x,
            lengthscale=params.delta_lengthscale,
            outputscale=params.delta_outputscale,
        )

    def training_covariance(
        self,
        inputs: Tensor,
        *,
        n_field: int,
        params: FullKOHKernelParams,
        use_discrepancy: bool = True,
    ) -> Tensor:
        n_total = int(inputs.shape[0])
        n_field = int(n_field)
        if n_field < 0 or n_field > n_total:
            raise ValueError("invalid n_field")
        covariance = self.eta_covariance(inputs, inputs, params)
        if use_discrepancy and n_field > 0:
            x_field = inputs[:n_field, : self.dim_x]
            covariance[:n_field, :n_field] = covariance[:n_field, :n_field] + self.delta_covariance(
                x_field,
                x_field,
                params,
            )
        obs_noise = self._as_scalar(params.obs_noise_var, dtype=inputs.dtype, device=inputs.device)
        sim_noise = self._as_scalar(params.sim_noise_var, dtype=inputs.dtype, device=inputs.device)
        if n_field > 0:
            covariance[:n_field, :n_field] = covariance[:n_field, :n_field] + obs_noise * torch.eye(
                n_field,
                dtype=inputs.dtype,
                device=inputs.device,
            )
        n_sim = n_total - n_field
        if n_sim > 0:
            covariance[n_field:, n_field:] = covariance[n_field:, n_field:] + sim_noise * torch.eye(
                n_sim,
                dtype=inputs.dtype,
                device=inputs.device,
            )
        covariance = 0.5 * (covariance + covariance.T)
        covariance = covariance + self.jitter * torch.eye(n_total, dtype=inputs.dtype, device=inputs.device)
        return covariance

    def zeta_cross_covariance(
        self,
        train_inputs: Tensor,
        target_inputs: Tensor,
        *,
        n_field: int,
        params: FullKOHKernelParams,
        use_discrepancy: bool = True,
    ) -> Tensor:
        cross = self.eta_covariance(train_inputs, target_inputs, params)
        if use_discrepancy and int(n_field) > 0:
            x_field = train_inputs[: int(n_field), : self.dim_x]
            x_target = target_inputs[:, : self.dim_x]
            cross[: int(n_field), :] = cross[: int(n_field), :] + self.delta_covariance(
                x_field,
                x_target,
                params,
            )
        return cross

    def zeta_target_covariance(
        self,
        target_inputs: Tensor,
        *,
        params: FullKOHKernelParams,
        use_discrepancy: bool = True,
        include_obs_noise: bool = False,
    ) -> Tensor:
        covariance = self.eta_covariance(target_inputs, target_inputs, params)
        if use_discrepancy:
            x_target = target_inputs[:, : self.dim_x]
            covariance = covariance + self.delta_covariance(x_target, x_target, params)
        if include_obs_noise:
            noise = self._as_scalar(params.obs_noise_var, dtype=target_inputs.dtype, device=target_inputs.device)
            covariance = covariance + noise * torch.eye(
                target_inputs.shape[0],
                dtype=target_inputs.dtype,
                device=target_inputs.device,
            )
        return 0.5 * (covariance + covariance.T)

    def eta_target_covariance(self, target_inputs: Tensor, params: FullKOHKernelParams) -> Tensor:
        return self.eta_covariance(target_inputs, target_inputs, params)

    def delta_target_covariance(self, target_inputs: Tensor, params: FullKOHKernelParams) -> Tensor:
        x_target = target_inputs[:, : self.dim_x]
        return self.delta_covariance(x_target, x_target, params)

    def eta_cross_covariance(self, train_inputs: Tensor, target_inputs: Tensor, params: FullKOHKernelParams) -> Tensor:
        return self.eta_covariance(train_inputs, target_inputs, params)

    def delta_cross_covariance(
        self,
        train_inputs: Tensor,
        target_inputs: Tensor,
        *,
        n_field: int,
        params: FullKOHKernelParams,
    ) -> Tensor:
        cross = torch.zeros(
            train_inputs.shape[0],
            target_inputs.shape[0],
            dtype=train_inputs.dtype,
            device=train_inputs.device,
        )
        if int(n_field) > 0:
            x_field = train_inputs[: int(n_field), : self.dim_x]
            x_target = target_inputs[:, : self.dim_x]
            cross[: int(n_field), :] = self.delta_covariance(x_field, x_target, params)
        return cross
