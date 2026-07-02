# -*- coding: utf-8 -*-
"""Case02: one-parameter Poisson/Fourier calibration benchmark.

The physical response is the steady 1D Poisson solution

    zeta(x) = sin(pi x) + sin(2 pi x) + 0.1 sin(3 pi x),  x in [0, 1],

and the simulator keeps only the first two Fourier modes,

    eta(x, theta) = (theta - 1)^2 sin(pi x) + (theta - 2)^2 sin(2 pi x),

with theta in [0, 3].  The case is deliberately low-dimensional but
structurally inadequate: different theta regions explain different dominant
Fourier modes, while the residual third mode must be carried by discrepancy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch

Tensor = torch.Tensor

PI = math.pi
THETA_BOUNDS = (0.0, 3.0)
X_BOUNDS = (0.0, 1.0)
OBS_NOISE_STD = 0.02
EMULATOR_NUGGET = 1e-8
DEFAULT_N_OBS = 8
DEFAULT_N_SIM = 32
DEFAULT_N_QUAD = 200
INTERNAL_QUADRATURE_N = 400
MODE_SPLIT = 1.5


def _tensor(
    value: Tensor | float | Sequence[float],
    *,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device | str] = None,
) -> Tensor:
    return torch.as_tensor(value, dtype=dtype, device=device)


def _as_packed_x_theta(x_theta: Tensor | Sequence[Tensor | float]) -> Tensor:
    """Return simulator inputs with last dimension [x, theta]."""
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
    """Pack x and theta into simulator input shape [..., 2]."""
    x_t = _tensor(x)
    theta_t = _tensor(theta)
    x_t, theta_t = torch.broadcast_tensors(x_t, theta_t)
    return torch.stack([x_t, theta_t], dim=-1)


def phi1(x: Tensor | float | Sequence[float]) -> Tensor:
    return math.sqrt(2.0) * torch.sin(PI * _tensor(x))


def phi2(x: Tensor | float | Sequence[float]) -> Tensor:
    return math.sqrt(2.0) * torch.sin(2.0 * PI * _tensor(x))


def phi3(x: Tensor | float | Sequence[float]) -> Tensor:
    return math.sqrt(2.0) * torch.sin(3.0 * PI * _tensor(x))


def f_truth(x: Tensor | float | Sequence[float]) -> Tensor:
    """Poisson source corresponding to eta_truth."""
    x_t = _tensor(x)
    return (
        PI**2 * torch.sin(PI * x_t)
        + 4.0 * PI**2 * torch.sin(2.0 * PI * x_t)
        + 0.9 * PI**2 * torch.sin(3.0 * PI * x_t)
    )


def f_simulator(x_theta: Tensor | Sequence[Tensor | float]) -> Tensor:
    """Poisson source corresponding to eta_simulator."""
    packed = _as_packed_x_theta(x_theta)
    x = packed[..., 0]
    theta = packed[..., 1]
    return (
        PI**2 * (theta - 1.0).square() * torch.sin(PI * x)
        + 4.0 * PI**2 * (theta - 2.0).square() * torch.sin(2.0 * PI * x)
    )


def eta_truth(x: Tensor | float | Sequence[float]) -> Tensor:
    """Physical truth zeta(x)."""
    x_t = _tensor(x)
    return torch.sin(PI * x_t) + torch.sin(2.0 * PI * x_t) + 0.1 * torch.sin(3.0 * PI * x_t)


def eta_simulator(x_theta: Tensor | Sequence[Tensor | float]) -> Tensor:
    """Inadequate simulator eta(x, theta)."""
    packed = _as_packed_x_theta(x_theta)
    x = packed[..., 0]
    theta = packed[..., 1]
    return (theta - 1.0).square() * torch.sin(PI * x) + (theta - 2.0).square() * torch.sin(2.0 * PI * x)


def deta_dtheta_simulator(x_theta: Tensor | Sequence[Tensor | float]) -> Tensor:
    """Analytic tangent d eta(x, theta) / d theta."""
    packed = _as_packed_x_theta(x_theta)
    x = packed[..., 0]
    theta = packed[..., 1]
    return 2.0 * (theta - 1.0) * torch.sin(PI * x) + 2.0 * (theta - 2.0) * torch.sin(2.0 * PI * x)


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
    nodes = 0.5 * (1.0 + torch.cos((2.0 * i - 1.0) * PI / (2.0 * n)))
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
    lower, upper = X_BOUNDS
    if include_boundary:
        return torch.linspace(lower, upper, int(n), dtype=dtype, device=device).reshape(-1, 1)
    i = torch.arange(1, n + 1, dtype=dtype, device=device)
    return (lower + (upper - lower) * i / float(n + 1)).reshape(-1, 1)


def make_gauss_legendre_quadrature(
    n: int = DEFAULT_N_QUAD,
    *,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device | str] = None,
) -> tuple[Tensor, Tensor]:
    """Gauss-Legendre rule on [0, 1] for function-space inner products."""
    if n <= 0:
        raise ValueError("n must be positive")
    nodes, weights = np.polynomial.legendre.leggauss(int(n))
    x = 0.5 * (nodes + 1.0)
    w = 0.5 * weights
    return (
        torch.as_tensor(x, dtype=dtype, device=device).reshape(-1, 1),
        torch.as_tensor(w, dtype=dtype, device=device).reshape(-1),
    )


def make_theta_sobol_design(
    n: int,
    *,
    theta_bounds: tuple[float, float] = THETA_BOUNDS,
    seed: Optional[int] = None,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device | str] = None,
) -> Tensor:
    """Sobol design in theta space."""
    if n <= 0:
        raise ValueError("n must be positive")
    lower, upper = theta_bounds
    engine = torch.quasirandom.SobolEngine(1, scramble=True, seed=seed)
    unit = engine.draw(int(n)).to(dtype=dtype, device=device)
    return (lower + (upper - lower) * unit).reshape(-1, 1)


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
    lower_x, upper_x = X_BOUNDS
    lower_theta, upper_theta = theta_bounds
    engine = torch.quasirandom.SobolEngine(2, scramble=True, seed=seed)
    unit = engine.draw(int(n)).to(dtype=dtype, device=device)
    x = lower_x + (upper_x - lower_x) * unit[:, 0:1]
    theta = lower_theta + (upper_theta - lower_theta) * unit[:, 1:2]
    return torch.cat([x, theta], dim=1)


def deterministic_l2_mismatch(theta: Tensor | float | Sequence[float], n_grid: int = 2001) -> Tensor:
    """Numerical L2 mismatch int_0^1 (zeta(x)-eta(x, theta))^2 dx."""
    theta_t = _tensor(theta)
    x = torch.linspace(X_BOUNDS[0], X_BOUNDS[1], int(n_grid), dtype=theta_t.dtype, device=theta_t.device)
    theta_expanded = theta_t.reshape(-1, 1)
    x_expanded = x.reshape(1, -1).expand(theta_expanded.shape[0], -1)
    y = eta_simulator(pack_x_theta(x_expanded, theta_expanded))
    err = (eta_truth(x_expanded) - y).square()
    return torch.trapezoid(err, x, dim=1).reshape(theta_t.shape)


@dataclass(frozen=True)
class Case02Spec:
    theta_bounds: tuple[float, float] = THETA_BOUNDS
    x_bounds: tuple[float, float] = X_BOUNDS
    obs_noise_std: float = OBS_NOISE_STD
    emulator_nugget: float = EMULATOR_NUGGET
    n_observations: int = DEFAULT_N_OBS
    n_simulator_samples: int = DEFAULT_N_SIM
    n_quadrature: int = DEFAULT_N_QUAD
    mode_split: float = MODE_SPLIT

    def observation_points(
        self,
        n: Optional[int] = None,
        *,
        dtype: torch.dtype = torch.float64,
        device: Optional[torch.device | str] = None,
    ) -> Tensor:
        return make_observation_points(self.n_observations if n is None else int(n), dtype=dtype, device=device)

    def quadrature_rule(
        self,
        n: Optional[int] = None,
        *,
        dtype: torch.dtype = torch.float64,
        device: Optional[torch.device | str] = None,
    ) -> tuple[Tensor, Tensor]:
        return make_gauss_legendre_quadrature(
            self.n_quadrature if n is None else int(n),
            dtype=dtype,
            device=device,
        )

    def internal_quadrature_rule(
        self,
        *,
        dtype: torch.dtype = torch.float64,
        device: Optional[torch.device | str] = None,
    ) -> tuple[Tensor, Tensor]:
        return make_gauss_legendre_quadrature(INTERNAL_QUADRATURE_N, dtype=dtype, device=device)

    def truth_at(self, x: Tensor | float | Sequence[float]) -> Tensor:
        return eta_truth(x)

    def simulator_at(self, x_theta: Tensor | Sequence[Tensor | float]) -> Tensor:
        return eta_simulator(x_theta)


CASE02 = Case02Spec()

__all__ = [
    "CASE02",
    "Case02Spec",
    "DEFAULT_N_OBS",
    "DEFAULT_N_QUAD",
    "DEFAULT_N_SIM",
    "EMULATOR_NUGGET",
    "INTERNAL_QUADRATURE_N",
    "MODE_SPLIT",
    "OBS_NOISE_STD",
    "PI",
    "THETA_BOUNDS",
    "X_BOUNDS",
    "deta_dtheta_simulator",
    "deterministic_l2_mismatch",
    "eta_simulator",
    "eta_truth",
    "f_simulator",
    "f_truth",
    "make_field_sobol_design",
    "make_gauss_legendre_quadrature",
    "make_observation_points",
    "make_theta_sobol_design",
    "make_uniform_grid",
    "pack_x_theta",
    "phi1",
    "phi2",
    "phi3",
]
