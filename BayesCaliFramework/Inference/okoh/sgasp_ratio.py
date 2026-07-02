# -*- coding: utf-8 -*-
"""S-GaSP ratio hierarchy for angular RTKOH closures."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from BayesCaliFramework.Discrepancy import AngularRTKOHDiscrepancy

from ..prior import PriorConfig, ThetaPrior

Tensor = torch.Tensor


@dataclass
class AngularRTKOHSGASPState:
    theta: Tensor
    log_lambda_ratio: Tensor
    lambda_ratio: Tensor
    outputscale: Tensor


class AngularRTKOHSGASPRatioPrior:
    """Prior over ``[theta, log(lambda)]`` for strict S-GaSP scaling.

    Here ``lambda = sigma0^2 / (n sigma_delta^2)`` follows the S-GaSP ratio
    parameterization.  The discrepancy variance used by the closed kernel is
    therefore ``sigma_delta^2 = sigma0^2 / (n lambda)``.
    """

    def __init__(
        self,
        *,
        theta_prior: ThetaPrior | Sequence[PriorConfig] | Sequence[tuple[float, float]],
        lambda_ratio_bounds: tuple[float, float],
        obs_noise_var: float,
        n_observations: int,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> None:
        self.theta_prior = self._build_theta_prior(theta_prior)
        lower, upper = float(lambda_ratio_bounds[0]), float(lambda_ratio_bounds[1])
        if not (0.0 < lower < upper):
            raise ValueError("lambda_ratio_bounds must satisfy 0 < lower < upper")
        self.lambda_ratio_bounds = (lower, upper)
        self.log_lambda_ratio_bounds = (math.log(lower), math.log(upper))
        self.obs_noise_var = float(obs_noise_var)
        self.n_observations = int(n_observations)
        if self.obs_noise_var <= 0.0:
            raise ValueError("obs_noise_var must be positive for S-GaSP ratio scaling")
        if self.n_observations <= 0:
            raise ValueError("n_observations must be positive")
        self.dtype = dtype
        self.device = torch.device("cpu") if device is None else torch.device(device)

    @staticmethod
    def _build_theta_prior(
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

    @property
    def dim_theta(self) -> int:
        return self.theta_prior.dim_theta

    @property
    def dim_state(self) -> int:
        return self.dim_theta + 1

    def outputscale_from_lambda_ratio(self, lambda_ratio: Tensor | float) -> Tensor:
        ratio = torch.as_tensor(lambda_ratio, dtype=self.dtype, device=self.device)
        ratio = torch.clamp(ratio, min=torch.finfo(self.dtype).tiny)
        return self.obs_noise_var / (float(self.n_observations) * ratio)

    def sample_torch(
        self,
        n_samples: int,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> Tensor:
        dtype = self.dtype if dtype is None else dtype
        device_obj = self.device if device is None else torch.device(device)
        theta = self.theta_prior.sample_torch(int(n_samples), dtype=dtype, device=device_obj)
        lo, hi = self.log_lambda_ratio_bounds
        log_lambda = torch.empty(int(n_samples), 1, dtype=dtype, device=device_obj).uniform_(lo, hi)
        return torch.cat([theta, log_lambda], dim=1)

    def log_prob_torch(self, state: Tensor) -> Tensor:
        state = torch.as_tensor(state, dtype=self.dtype, device=self.device)
        if state.ndim == 1:
            state = state.reshape(1, -1)
        if state.shape[1] != self.dim_state:
            raise ValueError(f"state dimension mismatch: expected {self.dim_state}, got {state.shape[1]}")
        theta = state[:, : self.dim_theta]
        log_lambda = state[:, self.dim_theta]
        theta_logp = self.theta_prior.log_prob_torch(theta)
        lo, hi = self.log_lambda_ratio_bounds
        in_bounds = (log_lambda >= lo) & (log_lambda <= hi)
        log_lambda_logp = torch.where(
            in_bounds,
            torch.full_like(log_lambda, -math.log(hi - lo)),
            torch.full_like(log_lambda, -torch.inf),
        )
        return theta_logp + log_lambda_logp

    def unpack(self, state: Tensor) -> AngularRTKOHSGASPState:
        state = torch.as_tensor(state, dtype=self.dtype, device=self.device).reshape(-1)
        if state.numel() != self.dim_state:
            raise ValueError(f"state dimension mismatch: expected {self.dim_state}, got {state.numel()}")
        theta = state[: self.dim_theta]
        log_lambda = state[self.dim_theta].reshape(())
        lambda_ratio = torch.exp(log_lambda)
        return AngularRTKOHSGASPState(
            theta=theta,
            log_lambda_ratio=log_lambda,
            lambda_ratio=lambda_ratio,
            outputscale=self.outputscale_from_lambda_ratio(lambda_ratio),
        )

    def unpack_batch(self, state_batch: Tensor) -> tuple[Tensor, Tensor]:
        state_batch = torch.as_tensor(state_batch, dtype=self.dtype, device=self.device)
        if state_batch.ndim == 1:
            state_batch = state_batch.reshape(1, -1)
        if state_batch.shape[1] != self.dim_state:
            raise ValueError(f"state dimension mismatch: expected {self.dim_state}, got {state_batch.shape[1]}")
        theta = state_batch[:, : self.dim_theta]
        lambda_ratio = torch.exp(state_batch[:, self.dim_theta])
        outputscale = self.outputscale_from_lambda_ratio(lambda_ratio)
        return theta, outputscale

    def lambda_ratio_samples(self, state_batch: Tensor) -> Tensor:
        state_batch = torch.as_tensor(state_batch, dtype=self.dtype, device=self.device)
        if state_batch.ndim == 1:
            state_batch = state_batch.reshape(1, -1)
        return torch.exp(state_batch[:, self.dim_theta])

    def outputscale_numpy(self, state_batch: Tensor) -> np.ndarray:
        _, outputscale = self.unpack_batch(state_batch)
        return outputscale.detach().cpu().numpy()


class AngularRTKOHSGASPRatioLikelihood:
    """Angular RTKOH likelihood with S-GaSP ratio-controlled discrepancy scale."""

    def __init__(
        self,
        *,
        discrepancy: AngularRTKOHDiscrepancy,
        parameter_prior: AngularRTKOHSGASPRatioPrior,
    ) -> None:
        if not discrepancy.is_fitted:
            raise ValueError("discrepancy must be initialized before constructing the likelihood")
        self.discrepancy = discrepancy
        self.parameter_prior = parameter_prior
        self.device = discrepancy.device
        self.dtype = discrepancy.dtype
        self.n_obs = int(discrepancy.y_field.shape[0])
        self.dim_theta = int(parameter_prior.dim_theta)
        if self.dim_theta != int(discrepancy.dim_theta):
            raise ValueError("parameter prior theta dimension does not match discrepancy")

    def log_likelihood_batch(self, state_batch: Tensor) -> Tensor:
        state_batch = torch.as_tensor(state_batch, dtype=self.dtype, device=self.device)
        if state_batch.ndim == 1:
            state_batch = state_batch.reshape(1, -1)
        theta_batch, outputscale_batch = self.parameter_prior.unpack_batch(state_batch)
        return self.discrepancy.log_likelihood_batch(
            theta_batch,
            outputscale=outputscale_batch,
        ).reshape(-1, 1)

    def log_likelihood(self, state: Tensor) -> float:
        return float(self.log_likelihood_batch(state).reshape(-1)[0].item())

    def residual_at_state(self, state: Tensor) -> Tensor:
        unpacked = self.parameter_prior.unpack(state)
        ogp_state = self.discrepancy.build_orthogonal_state(
            unpacked.theta,
            outputscale=unpacked.outputscale,
        )
        return ogp_state.residual.clone()

    def residual_at_theta(self, theta: Tensor, lambda_ratio: Tensor | float) -> Tensor:
        outputscale = self.parameter_prior.outputscale_from_lambda_ratio(lambda_ratio)
        ogp_state = self.discrepancy.build_orthogonal_state(theta, outputscale=outputscale)
        return ogp_state.residual.clone()
