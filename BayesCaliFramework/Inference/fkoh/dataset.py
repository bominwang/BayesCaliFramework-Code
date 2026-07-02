# -*- coding: utf-8 -*-
"""Dataset container for full Bayesian KOH."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

Tensor = torch.Tensor


def _as_2d(value: Tensor, *, dtype: torch.dtype, device: torch.device, name: str) -> Tensor:
    tensor = torch.as_tensor(value, dtype=dtype, device=device)
    if tensor.ndim == 1:
        tensor = tensor.reshape(-1, 1)
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be a 1D or 2D tensor")
    return tensor


def _as_vector(value: Tensor, *, dtype: torch.dtype, device: torch.device, name: str) -> Tensor:
    tensor = torch.as_tensor(value, dtype=dtype, device=device).reshape(-1)
    if tensor.numel() == 0:
        raise ValueError(f"{name} cannot be empty")
    return tensor


@dataclass
class FullKOHData:
    """Stacked field/simulator data for the KOH joint GP.

    The stacked order is always field observations first, then simulator runs.
    Simulator data can be supplied either as paired rows or as a grid over
    ``sim_theta`` and ``X_sim``.
    """

    X_field: Tensor
    y_field: Tensor
    X_sim: Tensor
    theta_sim: Tensor
    y_sim: Tensor
    dtype: torch.dtype = torch.float64
    device: torch.device | str | None = None

    def __post_init__(self) -> None:
        self.device = torch.device("cpu") if self.device is None else torch.device(self.device)
        self.X_field = _as_2d(self.X_field, dtype=self.dtype, device=self.device, name="X_field")
        self.y_field = _as_vector(self.y_field, dtype=self.dtype, device=self.device, name="y_field")
        if self.X_field.shape[0] != self.y_field.numel():
            raise ValueError("X_field row count must match y_field length")

        X_sim = _as_2d(self.X_sim, dtype=self.dtype, device=self.device, name="X_sim")
        theta_sim = _as_2d(self.theta_sim, dtype=self.dtype, device=self.device, name="theta_sim")
        y_sim_raw = torch.as_tensor(self.y_sim, dtype=self.dtype, device=self.device)

        if y_sim_raw.ndim == 2 and y_sim_raw.shape == (theta_sim.shape[0], X_sim.shape[0]):
            x_rep = X_sim.repeat(theta_sim.shape[0], 1)
            theta_rep = theta_sim.repeat_interleave(X_sim.shape[0], dim=0)
            y_flat = y_sim_raw.reshape(-1)
        else:
            y_flat = y_sim_raw.reshape(-1)
            if X_sim.shape[0] != theta_sim.shape[0] or X_sim.shape[0] != y_flat.numel():
                raise ValueError(
                    "Paired simulator data require X_sim, theta_sim, and y_sim to have matching row counts; "
                    "grid simulator data require y_sim shape [n_theta, n_x]."
                )
            x_rep = X_sim
            theta_rep = theta_sim

        if X_sim.shape[1] != self.X_field.shape[1]:
            raise ValueError("X_sim and X_field must have the same x dimension")

        self.X_sim = x_rep
        self.theta_sim = theta_rep
        self.y_sim = y_flat
        self.dim_x = int(self.X_field.shape[1])
        self.dim_theta = int(self.theta_sim.shape[1])
        self.n_field = int(self.y_field.numel())
        self.n_sim = int(self.y_sim.numel())
        self.y_stacked = torch.cat([self.y_field, self.y_sim], dim=0)

    @classmethod
    def from_tensors(
        cls,
        *,
        X_field: Tensor,
        y_field: Tensor,
        theta_sim: Tensor,
        y_sim: Tensor,
        X_sim: Optional[Tensor] = None,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> "FullKOHData":
        if X_sim is None:
            X_sim = X_field
        return cls(
            X_field=X_field,
            y_field=y_field,
            X_sim=X_sim,
            theta_sim=theta_sim,
            y_sim=y_sim,
            dtype=dtype,
            device=device,
        )

    def field_inputs(self, theta: Tensor) -> Tensor:
        theta = torch.as_tensor(theta, dtype=self.dtype, device=self.device).reshape(1, -1)
        if theta.shape[1] != self.dim_theta:
            raise ValueError(f"theta dimension mismatch: expected {self.dim_theta}, got {theta.shape[1]}")
        theta_rep = theta.expand(self.n_field, -1)
        return torch.cat([self.X_field, theta_rep], dim=1)

    @property
    def simulator_inputs(self) -> Tensor:
        return torch.cat([self.X_sim, self.theta_sim], dim=1)

    def stacked_inputs(self, theta: Tensor) -> Tensor:
        return torch.cat([self.field_inputs(theta), self.simulator_inputs], dim=0)

    def target_inputs(self, theta: Tensor, X_target: Tensor) -> Tensor:
        X_target = _as_2d(X_target, dtype=self.dtype, device=self.device, name="X_target")
        if X_target.shape[1] != self.dim_x:
            raise ValueError(f"X_target dimension mismatch: expected {self.dim_x}, got {X_target.shape[1]}")
        theta = torch.as_tensor(theta, dtype=self.dtype, device=self.device).reshape(1, -1)
        if theta.shape[1] != self.dim_theta:
            raise ValueError(f"theta dimension mismatch: expected {self.dim_theta}, got {theta.shape[1]}")
        return torch.cat([X_target, theta.expand(X_target.shape[0], -1)], dim=1)

    def output_variance_scale(self) -> float:
        variance = torch.var(self.y_stacked, unbiased=False).detach().cpu().item()
        return max(float(variance), 1e-8)

    def input_ranges(self, theta_lower: Tensor, theta_upper: Tensor) -> tuple[Tensor, Tensor]:
        x_all = torch.cat([self.X_field, self.X_sim], dim=0)
        x_range = torch.clamp(torch.max(x_all, dim=0).values - torch.min(x_all, dim=0).values, min=1e-6)
        theta_range = torch.clamp(theta_upper - theta_lower, min=1e-6)
        return x_range, theta_range
