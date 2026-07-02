# -*- coding: utf-8 -*-
"""Case03: MIT Boiling calibration benchmark.

This case follows the MIT Boiling model used in
"Bayesian calibration with adaptive model discrepancy".
The effective calibration input is the wall superheat DTsup (1D), the
calibration parameter vector has three dimensions, and the simulator output is
scalar heat flux.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import torch

Tensor = torch.Tensor


@dataclass(frozen=True)
class Case03Spec:
    name: str
    x_bounds: tuple[float, float]
    theta_bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    theta_nominal: tuple[float, float, float]
    observation_x: tuple[float, ...]
    observation_y: tuple[float, ...]
    paper_observation_count: int = 8


CASE03 = Case03Spec(
    name="case03_mit_boiling",
    x_bounds=(0.0, 35.0),
    theta_bounds=((-0.5, 1.75), (0.0, 1.5), (0.0, 1.5)),
    theta_nominal=(0.5, 0.5, 0.5),
    observation_x=(17.3991, 25.2666, 27.3343, 30.0576, 31.3689, 31.6210, 32.3775),
    observation_y=(7.841e5, 1.4746e6, 1.98e6, 2.7382e6, 3.4318e6, 3.8156e6, 4.2807e6),
    paper_observation_count=8,
)

MITB_PHYSICAL_CONSTANTS = {
    "p_bar": 4.0,
    "vel": 1.22,
    "DTsub": 55.5,
    "Dh": 1.956e-2,
    "Tsat": 1.436125e2,
    "rhof": 9.667158e2,
    "muf": 3.214146e-4,
    "rhog": 2.162668e0,
    "cpf": 4.202403e3,
    "kf": 6.721438e-1,
    "hfg": 2.133333e6,
    "sigma": 5.009629e-2,
    "fric": 1.930011e-2,
}

DEFAULT_N_SIM = 32
DEFAULT_OBSERVATION_NOISE_STD = 0.05
EMULATOR_NUGGET = 1e-8


def _tensor(
    value: Tensor | float | Sequence[float],
    *,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device | str] = None,
) -> Tensor:
    return torch.as_tensor(value, dtype=dtype, device=device)


def _x_column(
    x: Tensor | float | Sequence[float],
    *,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device | str] = None,
) -> Tensor:
    x_t = _tensor(x, dtype=dtype, device=device)
    if x_t.ndim == 0:
        x_t = x_t.reshape(1, 1)
    elif x_t.ndim == 1:
        x_t = x_t.reshape(-1, 1)
    if x_t.ndim != 2 or x_t.shape[1] != 1:
        raise ValueError("x must have shape [n, 1] or [n]")
    return x_t


def _theta_matrix(
    theta: Tensor | Sequence[float],
    *,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device | str] = None,
) -> Tensor:
    theta_t = _tensor(theta, dtype=dtype, device=device)
    if theta_t.ndim == 1:
        if theta_t.numel() != 3:
            raise ValueError("theta must contain the three calibration parameters")
        theta_t = theta_t.reshape(1, 3)
    if theta_t.ndim != 2 or theta_t.shape[1] != 3:
        raise ValueError("theta must have shape [n, 3]")
    return theta_t


def pack_x_theta(
    x: Tensor | float | Sequence[float],
    theta: Tensor | Sequence[float],
) -> Tensor:
    x_t = _x_column(x)
    theta_t = _theta_matrix(theta, dtype=x_t.dtype, device=x_t.device)
    if x_t.shape[0] == theta_t.shape[0]:
        return torch.cat([x_t, theta_t], dim=1)
    if theta_t.shape[0] == 1:
        return torch.cat([x_t, theta_t.expand(x_t.shape[0], -1)], dim=1)
    if x_t.shape[0] == 1:
        return torch.cat([x_t.expand(theta_t.shape[0], -1), theta_t], dim=1)
    raise ValueError("x and theta sample counts cannot be paired or broadcast")


def _as_packed_x_theta(x_theta: Tensor | Sequence[Tensor | float]) -> Tensor:
    if isinstance(x_theta, (tuple, list)):
        if len(x_theta) == 2:
            return pack_x_theta(x_theta[0], x_theta[1])
        if len(x_theta) == 4:
            x, theta1, theta2, theta3 = x_theta
            x_t = _tensor(x)
            t1 = _tensor(theta1, dtype=x_t.dtype, device=x_t.device)
            t2 = _tensor(theta2, dtype=x_t.dtype, device=x_t.device)
            t3 = _tensor(theta3, dtype=x_t.dtype, device=x_t.device)
            x_t, t1, t2, t3 = torch.broadcast_tensors(x_t, t1, t2, t3)
            return torch.stack([x_t, t1, t2, t3], dim=-1)
        raise ValueError("input tuple must be (x, theta) or (x, theta1, theta2, theta3)")

    packed = _tensor(x_theta)
    if packed.ndim == 1 and packed.numel() == 4:
        packed = packed.reshape(1, 4)
    if packed.ndim == 0 or packed.shape[-1] != 4:
        raise ValueError("packed simulator input must have shape [..., 4]")
    return packed


def _normalize_theta(theta: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    theta1 = theta[..., 0]
    theta2 = theta[..., 1]
    theta3 = theta[..., 2]
    par0 = 20.0 + 40.0 * theta1
    par1 = 9.45e-6 + 18.9e-6 * theta2
    par2 = 0.375 + 0.75 * theta3
    return par0, par1, par2


def mit_boiling_simulator(x_theta: Tensor | Sequence[Tensor | float]) -> Tensor:
    """MIT Boiling model from the FMP paper.

    The effective calibration input is the wall superheat DTsup, and theta
    contains the three normalized calibration parameters.
    """
    packed = _as_packed_x_theta(x_theta)
    dt_sup = packed[..., 0]
    theta = packed[..., 1:4]
    angle_deg, d_scale, power = _normalize_theta(theta)

    const = MITB_PHYSICAL_CONSTANTS
    p = torch.as_tensor(const["p_bar"], dtype=dt_sup.dtype, device=dt_sup.device)
    vel = torch.as_tensor(const["vel"], dtype=dt_sup.dtype, device=dt_sup.device)
    dt_sub = torch.as_tensor(const["DTsub"], dtype=dt_sup.dtype, device=dt_sup.device)
    dh = torch.as_tensor(const["Dh"], dtype=dt_sup.dtype, device=dt_sup.device)
    tsat = torch.as_tensor(const["Tsat"], dtype=dt_sup.dtype, device=dt_sup.device)
    rhof = torch.as_tensor(const["rhof"], dtype=dt_sup.dtype, device=dt_sup.device)
    muf = torch.as_tensor(const["muf"], dtype=dt_sup.dtype, device=dt_sup.device)
    rhog = torch.as_tensor(const["rhog"], dtype=dt_sup.dtype, device=dt_sup.device)
    cpf = torch.as_tensor(const["cpf"], dtype=dt_sup.dtype, device=dt_sup.device)
    kf = torch.as_tensor(const["kf"], dtype=dt_sup.dtype, device=dt_sup.device)
    hfg = torch.as_tensor(const["hfg"], dtype=dt_sup.dtype, device=dt_sup.device)
    sigma = torch.as_tensor(const["sigma"], dtype=dt_sup.dtype, device=dt_sup.device)
    fric = torch.as_tensor(const["fric"], dtype=dt_sup.dtype, device=dt_sup.device)
    pi = torch.as_tensor(math.pi, dtype=dt_sup.dtype, device=dt_sup.device)

    dt_sup = torch.clamp(dt_sup, min=1e-12)
    angle = angle_deg * pi / 180.0
    re = rhof * vel * dh / muf
    pr = muf * cpf / kf
    jasub = rhof * cpf * dt_sub / (rhog * hfg)
    jasup = rhof * cpf * dt_sup / (rhog * hfg)
    etaf = kf / (rhof * cpf)
    nu_d = ((fric / 8.0) * (re - 1000.0) * pr) / (1.0 + 12.7 * torch.sqrt(fric / 8.0) * (torch.pow(pr, 2.0 / 3.0) - 1.0))
    hfc = nu_d * kf / dh
    dd = d_scale * torch.pow((rhof - rhog) / rhog, 0.27) * torch.pow(jasup, power) * torch.pow(1.0 + jasub, -0.3) * torch.pow(vel, -0.26)
    twait = 6.1e-3 * torch.pow(jasub, 0.6317) / dt_sup
    chi = torch.clamp(0.05 * dt_sub / dt_sup, min=0.0)
    c1 = 1.243 / torch.sqrt(pr)
    c2 = 1.954 * chi
    c3 = -torch.minimum(torch.abs(c2), 0.5 * c1)
    k_val = (c1 + c3) * jasup * torch.sqrt(etaf)
    tgrowth = torch.pow(0.25 * dd / torch.clamp(k_val, min=1e-30), 2.0)
    freq = 1.0 / torch.clamp(twait + tgrowth, min=1e-30)
    n0 = freq * tgrowth * 3.1415 * torch.pow(0.5 * dd, 2.0)

    p_pa = p * 1e5
    tg = tsat + dt_sup + 273.15
    ttsat = tsat + 273.15
    rhoplus = torch.log10((rhof - rhog) / rhog)
    frhoplus = -0.01064 + 0.48246 * rhoplus - 0.22712 * torch.pow(rhoplus, 2.0) + 0.05468 * torch.pow(rhoplus, 3.0)
    rc = (2.0 * sigma * (1.0 + (rhog / rhof))) / (
        p_pa * (torch.exp(hfg * (tg - ttsat) / (462.0 * tg * ttsat)) - 1.0)
    )
    npp = 4.72e5 * (1.0 - torch.exp(-(torch.pow(angle, 2.0)) / (8.0 * (0.722 ** 2.0)))) * (
        torch.exp(frhoplus * (2.5e-6) / torch.clamp(rc, min=1e-30)) - 1.0
    )
    prod = n0 * npp
    nppb = torch.where(
        prod < torch.exp(torch.tensor(-1.0, dtype=dt_sup.dtype, device=dt_sup.device)),
        npp,
        torch.where(
            prod < torch.exp(torch.tensor(1.0, dtype=dt_sup.dtype, device=dt_sup.device)),
            (0.2689 * prod + 0.2690) / torch.clamp(n0, min=1e-30),
            (torch.log(torch.clamp(prod, min=1e-30)) - torch.log(torch.log(torch.clamp(prod, min=1.0 + 1e-12)))) / torch.clamp(n0, min=1e-30),
        ),
    )
    ca = (muf * k_val) / (sigma * torch.sqrt(torch.clamp(tgrowth, min=1e-30)))
    ca0 = 2.16e-4 * torch.pow(dt_sup, 1.216)
    rappd = torch.maximum(0.1237 * torch.pow(torch.clamp(ca, min=1e-30), -0.373) * torch.sin(angle), torch.ones_like(dt_sup))
    dinception = rappd * dd
    dml = dinception / 2.0
    deltaml = 4e-6 * torch.sqrt(torch.clamp(ca / torch.clamp(ca0, min=1e-30), min=1e-30))
    phiml = rhof * hfg * freq * nppb * (
        deltaml * torch.pow(dml, 2.0) * (3.1415 / 12.0) * (2.0 - (torch.pow(rappd, 2.0) + rappd))
    )
    phiinception = 1.33 * 3.1415 * torch.pow(dinception / 2.0, 3.0) * rhog * hfg * freq * nppb
    phie = phiml + phiinception
    dlo = 1.2 * dd
    asl = (dlo + dd) / (2.0 * torch.sqrt(torch.clamp(nppb, min=1e-30)))
    tstar = torch.minimum(torch.pow(kf, 2.0) / (torch.pow(hfc, 2.0) * 3.1415 * etaf), twait)
    ssl = torch.minimum(torch.ones_like(asl), asl * nppb * tstar * freq)
    phisc = 2.0 * hfc * ssl * (dt_sup + dt_sub)
    phifc = (1.0 - ssl) * hfc * (dt_sup + dt_sub)
    return (phisc + phifc + phie).reshape(-1)


def eta_simulator(x_theta: Tensor | Sequence[Tensor | float]) -> Tensor:
    return mit_boiling_simulator(x_theta)


def deta_dtheta_simulator(x_theta: Tensor | Sequence[Tensor | float]) -> Tensor:
    packed = _as_packed_x_theta(x_theta).to(dtype=torch.float64)
    packed = packed.clone().detach().requires_grad_(True)
    flux = mit_boiling_simulator(packed)
    grads = []
    for i in range(int(flux.shape[0])):
        grad = torch.autograd.grad(flux[i], packed, retain_graph=True, create_graph=False)[0][i, 1:4]
        grads.append(grad)
    return torch.stack(grads, dim=0)


def make_observation_points(
    n: int | None = None,
    *,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device | str] = None,
) -> Tensor:
    del n
    return _tensor(CASE03.observation_x, dtype=dtype, device=device).reshape(-1, 1)


def make_observation_values(
    *,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device | str] = None,
) -> Tensor:
    return _tensor(CASE03.observation_y, dtype=dtype, device=device).reshape(-1, 1)


def make_uniform_grid(
    n: int,
    *,
    include_boundary: bool = True,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device | str] = None,
) -> Tensor:
    if n <= 0:
        raise ValueError("n must be positive")
    lower, upper = CASE03.x_bounds
    if include_boundary:
        return torch.linspace(lower, upper, int(n), dtype=dtype, device=device).reshape(-1, 1)
    i = torch.arange(1, n + 1, dtype=dtype, device=device)
    return (lower + (upper - lower) * i / float(n + 1)).reshape(-1, 1)


def make_field_sobol_design(
    n: int,
    *,
    theta_bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = CASE03.theta_bounds,
    seed: Optional[int] = None,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device | str] = None,
) -> Tensor:
    if n <= 0:
        raise ValueError("n must be positive")
    engine = torch.quasirandom.SobolEngine(4, scramble=True, seed=seed)
    unit = engine.draw(int(n)).to(dtype=dtype, device=device)
    x = CASE03.x_bounds[0] + (CASE03.x_bounds[1] - CASE03.x_bounds[0]) * unit[:, 0:1]
    theta_cols = []
    for col, bounds in enumerate(theta_bounds, start=1):
        lb, ub = bounds
        theta_cols.append(lb + (ub - lb) * unit[:, col : col + 1])
    return torch.cat([x, *theta_cols], dim=1)


def observation_dataset(
    *,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device | str] = None,
) -> tuple[Tensor, Tensor]:
    return make_observation_points(dtype=dtype, device=device), make_observation_values(dtype=dtype, device=device)
