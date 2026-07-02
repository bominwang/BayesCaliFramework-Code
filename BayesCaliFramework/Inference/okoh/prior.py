# -*- coding: utf-8 -*-
"""Joint-state prior for hierarchical OKOH."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from ..scale_prior import VarianceScalePrior
from ..prior import PriorConfig, ThetaPrior

Tensor = torch.Tensor


@dataclass
class OKOHState:
    theta: Tensor
    log_outputscale: Tensor
    outputscale: Tensor


class OKOHParameterPrior:
    """Prior over ``[theta, log(sigma_delta^2)]``.

    A uniform prior on ``log(sigma_delta^2)`` is the finite-bound version of
    Jeffreys' prior ``p(sigma_delta^2) proportional to 1 / sigma_delta^2``.
    """

    def __init__(
        self,
        *,
        theta_prior: ThetaPrior | Sequence[PriorConfig] | Sequence[tuple[float, float]],
        outputscale_bounds: tuple[float, float],
        scale_prior: str = "loguniform",
        scale_reference_std: float | None = None,
        scale_kappa_ref: float = 1.0,
        pc_tail_probability: float = 0.1,
        pc_tail_scale: float = 1.0,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> None:
        self.theta_prior = self._build_theta_prior(theta_prior)
        lower, upper = float(outputscale_bounds[0]), float(outputscale_bounds[1])
        if not (0.0 < lower < upper):
            raise ValueError("outputscale_bounds must satisfy 0 < lower < upper")
        self.outputscale_bounds = (lower, upper)
        self.log_outputscale_bounds = (math.log(lower), math.log(upper))
        self.dtype = dtype
        self.device = torch.device("cpu") if device is None else torch.device(device)
        self.outputscale_prior = VarianceScalePrior(
            prior=scale_prior,
            variance_bounds=self.outputscale_bounds,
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
        return self.theta_prior.dim_theta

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
        device = self.device if device is None else torch.device(device)
        theta = self.theta_prior.sample_torch(int(n_samples), dtype=dtype, device=device)
        log_outputscale = self.outputscale_prior.sample_log_variance(
            int(n_samples),
            dtype=dtype,
            device=device,
        )
        return torch.cat([theta, log_outputscale], dim=1)

    def log_prob_torch(self, state: Tensor) -> Tensor:
        state = torch.as_tensor(state, dtype=self.dtype, device=self.device)
        if state.ndim == 1:
            state = state.reshape(1, -1)
        if state.shape[1] != self.dim_state:
            raise ValueError(f"state dimension mismatch: expected {self.dim_state}, got {state.shape[1]}")
        theta = state[:, : self.dim_theta]
        log_outputscale = state[:, self.dim_theta]
        theta_logp = self.theta_prior.log_prob_torch(theta)
        outputscale_logp = self.outputscale_prior.log_prob_log_variance(log_outputscale)
        return theta_logp + outputscale_logp

    def unpack(self, state: Tensor) -> OKOHState:
        state = torch.as_tensor(state, dtype=self.dtype, device=self.device).reshape(-1)
        if state.numel() != self.dim_state:
            raise ValueError(f"state dimension mismatch: expected {self.dim_state}, got {state.numel()}")
        theta = state[: self.dim_theta]
        log_outputscale = state[self.dim_theta].reshape(())
        return OKOHState(
            theta=theta,
            log_outputscale=log_outputscale,
            outputscale=torch.exp(log_outputscale),
        )

    def unpack_batch(self, state_batch: Tensor) -> tuple[Tensor, Tensor]:
        state_batch = torch.as_tensor(state_batch, dtype=self.dtype, device=self.device)
        if state_batch.ndim == 1:
            state_batch = state_batch.reshape(1, -1)
        if state_batch.shape[1] != self.dim_state:
            raise ValueError(f"state dimension mismatch: expected {self.dim_state}, got {state_batch.shape[1]}")
        theta = state_batch[:, : self.dim_theta]
        outputscale = torch.exp(state_batch[:, self.dim_theta])
        return theta, outputscale

    def outputscale_numpy(self, state_batch: Tensor) -> np.ndarray:
        _, outputscale = self.unpack_batch(state_batch)
        return outputscale.detach().cpu().numpy()
