# -*- coding: utf-8 -*-
"""Joint-state priors for full Bayesian KOH."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch

from ..prior import PriorConfig, ThetaPrior
from .dataset import FullKOHData

Tensor = torch.Tensor


@dataclass
class PositivePriorConfig:
    lower: float
    upper: float
    dist_type: str = "log_uniform"

    def __post_init__(self) -> None:
        if self.dist_type != "log_uniform":
            raise ValueError("Only log_uniform positive priors are currently supported")
        if not (0.0 < self.lower < self.upper):
            raise ValueError("Positive log-uniform prior requires 0 < lower < upper")

    def sample(self, n_samples: int) -> np.ndarray:
        log_lower = math.log(self.lower)
        log_upper = math.log(self.upper)
        return np.exp(np.random.uniform(log_lower, log_upper, int(n_samples)))

    def log_prob_torch(self, value: Tensor) -> Tensor:
        value = torch.as_tensor(value)
        in_bounds = (value >= self.lower) & (value <= self.upper)
        log_width = math.log(math.log(self.upper) - math.log(self.lower))
        component = -torch.log(torch.clamp(value, min=torch.finfo(value.dtype).tiny)) - log_width
        return torch.where(in_bounds, component, torch.full_like(value, -torch.inf))


@dataclass
class FullKOHState:
    theta: Tensor
    eta_lengthscale: Tensor
    eta_outputscale: Tensor
    delta_lengthscale: Tensor
    delta_outputscale: Tensor
    obs_noise_var: Tensor
    sim_noise_var: Tensor


@dataclass
class FullKOHStateSpec:
    dim_theta: int
    dim_x: int
    has_obs_noise_state: bool
    has_sim_noise_state: bool

    @property
    def dim_eta_input(self) -> int:
        return self.dim_x + self.dim_theta

    @property
    def dim_state(self) -> int:
        total = self.dim_theta
        total += self.dim_eta_input + 1
        total += self.dim_x + 1
        total += 1 if self.has_obs_noise_state else 0
        total += 1 if self.has_sim_noise_state else 0
        return total


class FullKOHParameterPrior:
    """Independent prior over theta and KOH GP hyperparameters."""

    def __init__(
        self,
        *,
        theta_prior: ThetaPrior | Sequence[PriorConfig] | Sequence[tuple[float, float]],
        eta_lengthscale_priors: Sequence[PositivePriorConfig],
        eta_outputscale_prior: PositivePriorConfig,
        delta_lengthscale_priors: Sequence[PositivePriorConfig],
        delta_outputscale_prior: PositivePriorConfig,
        obs_noise_prior: Optional[PositivePriorConfig] = None,
        sim_noise_prior: Optional[PositivePriorConfig] = None,
        obs_noise_var: Optional[float] = None,
        sim_noise_var: Optional[float] = None,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> None:
        self.theta_prior = self._build_theta_prior(theta_prior)
        self.dtype = dtype
        self.device = torch.device("cpu") if device is None else torch.device(device)
        self.eta_lengthscale_priors = list(eta_lengthscale_priors)
        self.eta_outputscale_prior = eta_outputscale_prior
        self.delta_lengthscale_priors = list(delta_lengthscale_priors)
        self.delta_outputscale_prior = delta_outputscale_prior
        self.obs_noise_prior = obs_noise_prior
        self.sim_noise_prior = sim_noise_prior
        self.static_obs_noise_var = None if obs_noise_var is None else float(obs_noise_var)
        self.static_sim_noise_var = None if sim_noise_var is None else float(sim_noise_var)

        dim_eta_input = len(self.eta_lengthscale_priors)
        dim_x = len(self.delta_lengthscale_priors)
        dim_theta = self.theta_prior.dim_theta
        if dim_eta_input != dim_x + dim_theta:
            raise ValueError("eta lengthscale prior count must equal dim_x + dim_theta")
        self.spec = FullKOHStateSpec(
            dim_theta=dim_theta,
            dim_x=dim_x,
            has_obs_noise_state=self.static_obs_noise_var is None,
            has_sim_noise_state=self.static_sim_noise_var is None,
        )
        if self.spec.has_obs_noise_state and self.obs_noise_prior is None:
            raise ValueError("obs_noise_prior is required when obs_noise_var is not fixed")
        if self.spec.has_sim_noise_state and self.sim_noise_prior is None:
            raise ValueError("sim_noise_prior is required when sim_noise_var is not fixed")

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

    @classmethod
    def from_data(
        cls,
        *,
        theta_prior: ThetaPrior | Sequence[PriorConfig] | Sequence[tuple[float, float]],
        data: FullKOHData,
        obs_noise_var: Optional[float] = None,
        sim_noise_var: Optional[float] = 1e-8,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> "FullKOHParameterPrior":
        built_theta = cls._build_theta_prior(theta_prior)
        lower, upper, _, _ = built_theta.bounds_tensors(dtype=dtype, device=data.device)
        x_range, theta_range = data.input_ranges(lower, upper)
        eta_ranges = torch.cat([x_range, theta_range], dim=0).detach().cpu().numpy()
        delta_ranges = x_range.detach().cpu().numpy()
        y_scale = data.output_variance_scale()

        def length_prior(scale: float) -> PositivePriorConfig:
            base = max(float(scale), 1e-6)
            return PositivePriorConfig(0.02 * base, 5.0 * base)

        eta_lengthscale_priors = [length_prior(value) for value in eta_ranges]
        delta_lengthscale_priors = [length_prior(value) for value in delta_ranges]
        output_lower = max(1e-8, 1e-4 * y_scale)
        output_upper = max(1e-6, 1e4 * y_scale)
        noise_lower = max(1e-12, 1e-8 * y_scale)
        noise_upper = max(1e-10, 1e1 * y_scale)
        return cls(
            theta_prior=built_theta,
            eta_lengthscale_priors=eta_lengthscale_priors,
            eta_outputscale_prior=PositivePriorConfig(output_lower, output_upper),
            delta_lengthscale_priors=delta_lengthscale_priors,
            delta_outputscale_prior=PositivePriorConfig(output_lower, output_upper),
            obs_noise_prior=None if obs_noise_var is not None else PositivePriorConfig(noise_lower, noise_upper),
            sim_noise_prior=None if sim_noise_var is not None else PositivePriorConfig(noise_lower, noise_upper),
            obs_noise_var=obs_noise_var,
            sim_noise_var=sim_noise_var,
            dtype=dtype,
            device=device,
        )

    def sample_torch(self, n_samples: int, *, dtype: torch.dtype | None = None, device=None) -> Tensor:
        dtype = self.dtype if dtype is None else dtype
        device = self.device if device is None else torch.device(device)
        blocks = [
            self.theta_prior.sample_torch(int(n_samples), dtype=dtype, device=device),
            torch.as_tensor(
                np.column_stack([prior.sample(int(n_samples)) for prior in self.eta_lengthscale_priors]),
                dtype=dtype,
                device=device,
            ),
            torch.as_tensor(self.eta_outputscale_prior.sample(int(n_samples)), dtype=dtype, device=device).reshape(-1, 1),
            torch.as_tensor(
                np.column_stack([prior.sample(int(n_samples)) for prior in self.delta_lengthscale_priors]),
                dtype=dtype,
                device=device,
            ),
            torch.as_tensor(self.delta_outputscale_prior.sample(int(n_samples)), dtype=dtype, device=device).reshape(-1, 1),
        ]
        if self.spec.has_obs_noise_state:
            assert self.obs_noise_prior is not None
            blocks.append(torch.as_tensor(self.obs_noise_prior.sample(int(n_samples)), dtype=dtype, device=device).reshape(-1, 1))
        if self.spec.has_sim_noise_state:
            assert self.sim_noise_prior is not None
            blocks.append(torch.as_tensor(self.sim_noise_prior.sample(int(n_samples)), dtype=dtype, device=device).reshape(-1, 1))
        return torch.cat(blocks, dim=1)

    def unpack(self, state: Tensor) -> FullKOHState:
        state = torch.as_tensor(state, dtype=self.dtype, device=self.device)
        if state.ndim != 1:
            state = state.reshape(-1)
        if state.numel() != self.spec.dim_state:
            raise ValueError(f"state dimension mismatch: expected {self.spec.dim_state}, got {state.numel()}")
        cursor = 0
        theta = state[cursor : cursor + self.spec.dim_theta]
        cursor += self.spec.dim_theta
        eta_lengthscale = state[cursor : cursor + self.spec.dim_eta_input]
        cursor += self.spec.dim_eta_input
        eta_outputscale = state[cursor]
        cursor += 1
        delta_lengthscale = state[cursor : cursor + self.spec.dim_x]
        cursor += self.spec.dim_x
        delta_outputscale = state[cursor]
        cursor += 1
        if self.spec.has_obs_noise_state:
            obs_noise_var = state[cursor]
            cursor += 1
        else:
            obs_noise_var = torch.tensor(self.static_obs_noise_var, dtype=self.dtype, device=self.device)
        if self.spec.has_sim_noise_state:
            sim_noise_var = state[cursor]
        else:
            sim_noise_var = torch.tensor(self.static_sim_noise_var, dtype=self.dtype, device=self.device)
        return FullKOHState(
            theta=theta,
            eta_lengthscale=eta_lengthscale,
            eta_outputscale=eta_outputscale,
            delta_lengthscale=delta_lengthscale,
            delta_outputscale=delta_outputscale,
            obs_noise_var=obs_noise_var,
            sim_noise_var=sim_noise_var,
        )

    def log_prob_torch(self, state_batch: Tensor) -> Tensor:
        state_batch = torch.as_tensor(state_batch, dtype=self.dtype, device=self.device)
        if state_batch.ndim == 1:
            state_batch = state_batch.reshape(1, -1)
        if state_batch.shape[1] != self.spec.dim_state:
            raise ValueError(f"state dimension mismatch: expected {self.spec.dim_state}, got {state_batch.shape[1]}")
        logp = self.theta_prior.log_prob_torch(state_batch[:, : self.spec.dim_theta]).to(dtype=self.dtype, device=self.device)
        cursor = self.spec.dim_theta
        for idx, prior in enumerate(self.eta_lengthscale_priors):
            logp = logp + prior.log_prob_torch(state_batch[:, cursor + idx])
        cursor += self.spec.dim_eta_input
        logp = logp + self.eta_outputscale_prior.log_prob_torch(state_batch[:, cursor])
        cursor += 1
        for idx, prior in enumerate(self.delta_lengthscale_priors):
            logp = logp + prior.log_prob_torch(state_batch[:, cursor + idx])
        cursor += self.spec.dim_x
        logp = logp + self.delta_outputscale_prior.log_prob_torch(state_batch[:, cursor])
        cursor += 1
        if self.spec.has_obs_noise_state:
            assert self.obs_noise_prior is not None
            logp = logp + self.obs_noise_prior.log_prob_torch(state_batch[:, cursor])
            cursor += 1
        if self.spec.has_sim_noise_state:
            assert self.sim_noise_prior is not None
            logp = logp + self.sim_noise_prior.log_prob_torch(state_batch[:, cursor])
        return logp.reshape(-1, 1)
