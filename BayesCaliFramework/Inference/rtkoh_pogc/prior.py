# -*- coding: utf-8 -*-
"""Joint-state prior for hierarchical POGC-RTKOH."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from ..prior import PriorConfig, ThetaPrior
from ..scale_prior import VarianceScalePrior

Tensor = torch.Tensor


@dataclass
class RTKOHPOGCState:
    theta: Tensor
    log_sigma_delta2: Tensor
    sigma_delta2: Tensor


class RTKOHPOGCParameterPrior:
    """Prior over ``[theta, log(sigma_delta^2)]``.

    The finite log-uniform prior is the computational version of Jeffreys'
    prior for a positive variance scale.
    """

    def __init__(
        self,
        *,
        theta_prior: ThetaPrior | Sequence[PriorConfig] | Sequence[tuple[float, float]],
        sigma_delta2_bounds: tuple[float, float],
        scale_prior: str = "loguniform",
        scale_reference_std: float | None = None,
        scale_kappa_ref: float = 1.0,
        pc_tail_probability: float = 0.1,
        pc_tail_scale: float = 1.0,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> None:
        self.theta_prior = self._build_theta_prior(theta_prior)
        lower, upper = float(sigma_delta2_bounds[0]), float(sigma_delta2_bounds[1])
        if not (0.0 < lower < upper):
            raise ValueError("sigma_delta2_bounds must satisfy 0 < lower < upper")
        self.sigma_delta2_bounds = (lower, upper)
        self.log_sigma_delta2_bounds = (math.log(lower), math.log(upper))
        self.dtype = dtype
        self.device = torch.device("cpu") if device is None else torch.device(device)
        self.sigma_delta2_prior = VarianceScalePrior(
            prior=scale_prior,
            variance_bounds=self.sigma_delta2_bounds,
            reference_std=scale_reference_std,
            kappa_ref=scale_kappa_ref,
            pc_tail_probability=pc_tail_probability,
            pc_tail_scale=pc_tail_scale,
            dtype=dtype,
            device=self.device,
        )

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
        return int(self.theta_prior.dim_theta)

    @property
    def dim_state(self) -> int:
        return self.dim_theta + 1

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
        log_sigma = self.sigma_delta2_prior.sample_log_variance(
            int(n_samples),
            dtype=dtype,
            device=device_obj,
        )
        return torch.cat([theta, log_sigma], dim=1)

    def log_prob_torch(self, state: Tensor) -> Tensor:
        state = torch.as_tensor(state, dtype=self.dtype, device=self.device)
        if state.ndim == 1:
            state = state.reshape(1, -1)
        if state.shape[1] != self.dim_state:
            raise ValueError(f"state dimension mismatch: expected {self.dim_state}, got {state.shape[1]}")
        theta = state[:, : self.dim_theta]
        log_sigma = state[:, self.dim_theta]
        theta_logp = self.theta_prior.log_prob_torch(theta)
        sigma_logp = self.sigma_delta2_prior.log_prob_log_variance(log_sigma)
        return theta_logp + sigma_logp

    def unpack(self, state: Tensor) -> RTKOHPOGCState:
        state = torch.as_tensor(state, dtype=self.dtype, device=self.device).reshape(-1)
        if state.numel() != self.dim_state:
            raise ValueError(f"state dimension mismatch: expected {self.dim_state}, got {state.numel()}")
        theta = state[: self.dim_theta]
        log_sigma = state[self.dim_theta].reshape(())
        return RTKOHPOGCState(
            theta=theta,
            log_sigma_delta2=log_sigma,
            sigma_delta2=torch.exp(log_sigma),
        )

    def unpack_batch(self, state_batch: Tensor) -> tuple[Tensor, Tensor]:
        state_batch = torch.as_tensor(state_batch, dtype=self.dtype, device=self.device)
        if state_batch.ndim == 1:
            state_batch = state_batch.reshape(1, -1)
        if state_batch.shape[1] != self.dim_state:
            raise ValueError(f"state dimension mismatch: expected {self.dim_state}, got {state_batch.shape[1]}")
        theta = state_batch[:, : self.dim_theta]
        sigma_delta2 = torch.exp(state_batch[:, self.dim_theta])
        return theta, sigma_delta2

    def sigma_delta2_numpy(self, state_batch: Tensor) -> np.ndarray:
        _, sigma_delta2 = self.unpack_batch(state_batch)
        return sigma_delta2.detach().cpu().numpy()
