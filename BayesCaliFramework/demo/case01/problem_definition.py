# -*- coding: utf-8 -*-
"""Case01: one-dimensional bimodal calibration benchmark.

This demo follows the inadequate simulator benchmark used in the calibration
literature:

    zeta(x) = x,
    eta(x, theta) = (1 - theta) (x + 0.15) + x sin(2 theta x),

with x in [0, 1] and theta in [-0.5, 1.5].  The deterministic L2 mismatch has
two local minima, so this case is useful for checking posterior mode weights
and for comparing ordinary, scaled, deterministic-orthogonal, and randomized
tangent-space discrepancy priors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import torch

Tensor = torch.Tensor

THETA_BOUNDS = (-0.5, 1.5)
X_BOUNDS = (0.0, 1.0)
OBS_NOISE_STD = 0.03
EMULATOR_NUGGET = 1e-8
DEFAULT_N_OBS = 11
DEFAULT_N_SIM = 32
MODE_SPLIT = 0.5


def _tensor(
    value: Tensor | float | Sequence[float],
    *,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device | str] = None,
) -> Tensor:
    return torch.as_tensor(value, dtype=dtype, device=device)


def _as_packed_x_theta(x_theta: Tensor | Sequence[Tensor | float]) -> Tensor:
    """Return packed simulator inputs with last dimension [x, theta]."""
    if isinstance(x_theta, (tuple, list)):
        if len(x_theta) != 2:
            raise ValueError("simulator input tuple must be (x, theta)")
        x, theta = x_theta
        x_t = _tensor(x)
        theta_t = _tensor(theta)
        x_t, theta_t = torch.broadcast_tensors(x_t, theta_t)
        return torch.stack([x_t, theta_t], dim=-1)

    packed = _tensor(x_theta)
    if packed.ndim == 0 or packed.shape[-1] != 2:
        raise ValueError("simulator input must have shape [..., 2]")
    return packed


def pack_x_theta(x: Tensor | float | Sequence[float], theta: Tensor | float | Sequence[float]) -> Tensor:
    """Pack x and theta into the simulator input shape [..., 2]."""
    x_t = _tensor(x)
    theta_t = _tensor(theta)
    x_t, theta_t = torch.broadcast_tensors(x_t, theta_t)
    return torch.stack([x_t, theta_t], dim=-1)


def eta_truth(x: Tensor | float | Sequence[float]) -> Tensor:
    """Physical truth zeta(x)."""
    return _tensor(x)


def eta_simulator(x_theta: Tensor | Sequence[Tensor | float]) -> Tensor:
    """Inadequate simulator eta(x, theta)."""
    packed = _as_packed_x_theta(x_theta)
    x = packed[..., 0]
    theta = packed[..., 1]
    return (1.0 - theta) * (x + 0.15) + x * torch.sin(2.0 * theta * x)


def deta_dtheta_simulator(x_theta: Tensor | Sequence[Tensor | float]) -> Tensor:
    """Analytic tangent d eta(x, theta) / d theta."""
    packed = _as_packed_x_theta(x_theta)
    x = packed[..., 0]
    theta = packed[..., 1]
    return -(x + 0.15) + 2.0 * x.square() * torch.cos(2.0 * theta * x)


def make_observation_points(
    n: int = DEFAULT_N_OBS,
    *,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device | str] = None,
) -> Tensor:
    """Interior Chebyshev nodes on [0, 1]."""
    if n <= 0:
        raise ValueError("n must be positive")
    i = torch.arange(1, n + 1, dtype=dtype, device=device)
    nodes = 0.5 * (1.0 + torch.cos((2.0 * i - 1.0) * math.pi / (2.0 * n)))
    return nodes.reshape(-1, 1)


def make_uniform_grid(
    n: int,
    *,
    include_boundary: bool = True,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device | str] = None,
) -> Tensor:
    if n <= 0:
        raise ValueError("n must be positive")
    if include_boundary:
        return torch.linspace(0.0, 1.0, int(n), dtype=dtype, device=device).reshape(-1, 1)
    i = torch.arange(1, n + 1, dtype=dtype, device=device)
    return (i / float(n + 1)).reshape(-1, 1)


def make_field_sobol_design(
    n: int,
    *,
    theta_bounds: tuple[float, float] = THETA_BOUNDS,
    seed: Optional[int] = None,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device | str] = None,
) -> Tensor:
    """Sobol design in the joint (x, theta) simulator input space."""
    if n <= 0:
        raise ValueError("n must be positive")
    engine = torch.quasirandom.SobolEngine(2, scramble=True, seed=seed)
    unit = engine.draw(int(n)).to(dtype=dtype, device=device)
    x = unit[:, 0:1]
    lower, upper = theta_bounds
    theta = lower + (upper - lower) * unit[:, 1:2]
    return torch.cat([x, theta], dim=1)


def deterministic_l2_mismatch(theta: Tensor | float | Sequence[float], n_grid: int = 2001) -> Tensor:
    """Numerical L2 mismatch int_0^1 (zeta(x)-eta(x, theta))^2 dx."""
    theta_t = _tensor(theta)
    x = torch.linspace(0.0, 1.0, int(n_grid), dtype=theta_t.dtype, device=theta_t.device)
    theta_expanded = theta_t.reshape(-1, 1)
    x_expanded = x.reshape(1, -1).expand(theta_expanded.shape[0], -1)
    y = eta_simulator(pack_x_theta(x_expanded, theta_expanded))
    err = (eta_truth(x_expanded) - y).square()
    return torch.trapezoid(err, x, dim=1).reshape(theta_t.shape)


def least_squares_pseudo_true(n_theta: int = 20001, n_grid: int = 2001) -> Tensor:
    """Global grid minimizer of the deterministic L2 simulator-truth mismatch."""
    theta_grid = torch.linspace(THETA_BOUNDS[0], THETA_BOUNDS[1], int(n_theta), dtype=torch.float64)
    mismatch = deterministic_l2_mismatch(theta_grid, n_grid=int(n_grid))
    return theta_grid[int(torch.argmin(mismatch))]


@dataclass(frozen=True)
class Case01Spec:
    theta_bounds: tuple[float, float] = THETA_BOUNDS
    x_bounds: tuple[float, float] = X_BOUNDS
    obs_noise_std: float = OBS_NOISE_STD
    emulator_nugget: float = EMULATOR_NUGGET
    n_observations: int = DEFAULT_N_OBS
    n_simulator_samples: int = DEFAULT_N_SIM
    mode_split: float = MODE_SPLIT

    def observation_points(
        self,
        n: Optional[int] = None,
        *,
        dtype: torch.dtype = torch.float64,
        device: Optional[torch.device | str] = None,
    ) -> Tensor:
        return make_observation_points(self.n_observations if n is None else int(n), dtype=dtype, device=device)

    def truth_at(self, x: Tensor | float | Sequence[float]) -> Tensor:
        return eta_truth(x)

    def simulator_at(self, x_theta: Tensor | Sequence[Tensor | float]) -> Tensor:
        return eta_simulator(x_theta)


CASE01 = Case01Spec()

__all__ = [
    "CASE01",
    "Case01Spec",
    "DEFAULT_N_OBS",
    "DEFAULT_N_SIM",
    "EMULATOR_NUGGET",
    "MODE_SPLIT",
    "OBS_NOISE_STD",
    "THETA_BOUNDS",
    "X_BOUNDS",
    "deta_dtheta_simulator",
    "deterministic_l2_mismatch",
    "eta_simulator",
    "eta_truth",
    "least_squares_pseudo_true",
    "make_field_sobol_design",
    "make_observation_points",
    "make_uniform_grid",
    "pack_x_theta",
]
