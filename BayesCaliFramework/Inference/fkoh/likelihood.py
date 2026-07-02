# -*- coding: utf-8 -*-
"""Full Bayesian KOH joint GP likelihood."""
from __future__ import annotations

import math
from typing import Optional

import torch

from .dataset import FullKOHData
from .kernel import FullKOHBlockKernel, FullKOHKernelParams
from .prior import FullKOHParameterPrior

Tensor = torch.Tensor


def _stable_cholesky(matrix: Tensor, *, jitter: float = 1e-10, max_tries: int = 8) -> Tensor:
    eye = torch.eye(matrix.shape[0], dtype=matrix.dtype, device=matrix.device)
    last_error: Optional[RuntimeError] = None
    jitter_value = float(jitter)
    matrix = 0.5 * (matrix + matrix.T)
    for _ in range(int(max_tries)):
        try:
            return torch.linalg.cholesky(matrix + jitter_value * eye)
        except RuntimeError as exc:
            last_error = exc
            jitter_value *= 10.0
    raise RuntimeError("FKOH Cholesky failed") from last_error


class FullKOHLikelihood:
    """Conjugate GP marginal likelihood for the full KOH model."""

    def __init__(
        self,
        *,
        data: FullKOHData,
        parameter_prior: FullKOHParameterPrior,
        kernel: FullKOHBlockKernel,
        use_discrepancy: bool = True,
    ) -> None:
        self.data = data
        self.parameter_prior = parameter_prior
        self.kernel = kernel
        self.use_discrepancy = bool(use_discrepancy)
        self.device = data.device
        self.dtype = data.dtype
        self.y = data.y_stacked.to(dtype=self.dtype, device=self.device)
        self.n_total = int(self.y.numel())

    def _kernel_params_from_state(self, state: Tensor) -> tuple[Tensor, FullKOHKernelParams]:
        unpacked = self.parameter_prior.unpack(state)
        params = FullKOHKernelParams(
            eta_lengthscale=unpacked.eta_lengthscale,
            eta_outputscale=unpacked.eta_outputscale,
            delta_lengthscale=unpacked.delta_lengthscale,
            delta_outputscale=unpacked.delta_outputscale,
            obs_noise_var=unpacked.obs_noise_var,
            sim_noise_var=unpacked.sim_noise_var,
        )
        return unpacked.theta, params

    def _log_likelihood_one(self, state: Tensor) -> Tensor:
        theta, params = self._kernel_params_from_state(state)
        inputs = self.data.stacked_inputs(theta)
        covariance = self.kernel.training_covariance(
            inputs,
            n_field=self.data.n_field,
            params=params,
            use_discrepancy=self.use_discrepancy,
        )
        chol = _stable_cholesky(covariance)
        alpha = torch.cholesky_solve(self.y.reshape(-1, 1), chol)
        quadratic = torch.sum(self.y.reshape(1, -1) @ alpha)
        logdet = 2.0 * torch.sum(torch.log(torch.diagonal(chol)))
        return -0.5 * (self.n_total * math.log(2.0 * math.pi) + logdet + quadratic)

    def log_likelihood_batch(self, state_batch: Tensor) -> Tensor:
        state_batch = torch.as_tensor(state_batch, dtype=self.dtype, device=self.device)
        if state_batch.ndim == 1:
            state_batch = state_batch.reshape(1, -1)
        values = [self._log_likelihood_one(state_batch[idx]) for idx in range(state_batch.shape[0])]
        return torch.stack(values).reshape(-1, 1)

    def log_likelihood(self, state: Tensor) -> float:
        return float(self.log_likelihood_batch(state).reshape(-1)[0].item())

    def predict_zeta(
        self,
        state: Tensor,
        X_target: Tensor,
        *,
        include_obs_noise: bool = False,
    ) -> dict[str, Tensor]:
        theta, params = self._kernel_params_from_state(state)
        train_inputs = self.data.stacked_inputs(theta)
        target_inputs = self.data.target_inputs(theta, X_target)
        Kxx = self.kernel.training_covariance(
            train_inputs,
            n_field=self.data.n_field,
            params=params,
            use_discrepancy=self.use_discrepancy,
        )
        Kxt = self.kernel.zeta_cross_covariance(
            train_inputs,
            target_inputs,
            n_field=self.data.n_field,
            params=params,
            use_discrepancy=self.use_discrepancy,
        )
        Ktt = self.kernel.zeta_target_covariance(
            target_inputs,
            params=params,
            use_discrepancy=self.use_discrepancy,
            include_obs_noise=include_obs_noise,
        )
        chol = _stable_cholesky(Kxx)
        alpha = torch.cholesky_solve(self.y.reshape(-1, 1), chol)
        mean = (Kxt.T @ alpha)[:, 0]
        covariance = Ktt - Kxt.T @ torch.cholesky_solve(Kxt, chol)
        covariance = 0.5 * (covariance + covariance.T)
        variance = torch.clamp(torch.diagonal(covariance), min=0.0)

        eta_cross = self.kernel.eta_cross_covariance(train_inputs, target_inputs, params)
        eta_tt = self.kernel.eta_target_covariance(target_inputs, params)
        eta_covariance = eta_tt - eta_cross.T @ torch.cholesky_solve(eta_cross, chol)
        eta_variance = torch.clamp(torch.diagonal(0.5 * (eta_covariance + eta_covariance.T)), min=0.0)

        delta_cross = self.kernel.delta_cross_covariance(
            train_inputs,
            target_inputs,
            n_field=self.data.n_field,
            params=params,
        )
        delta_tt = self.kernel.delta_target_covariance(target_inputs, params) if self.use_discrepancy else torch.zeros_like(Ktt)
        delta_covariance = delta_tt - delta_cross.T @ torch.cholesky_solve(delta_cross, chol)
        delta_variance = torch.clamp(torch.diagonal(0.5 * (delta_covariance + delta_covariance.T)), min=0.0)

        return {
            "mean": mean,
            "variance": variance,
            "covariance": covariance,
            "emulator_variance": eta_variance,
            "discrepancy_variance": delta_variance,
            "emulator_discrepancy_cross_variance": variance - eta_variance - delta_variance,
        }
