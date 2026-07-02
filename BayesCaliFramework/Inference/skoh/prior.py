# -*- coding: utf-8 -*-
"""Joint posterior state prior for slow-simulator S-GaSP."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from ..prior import PriorConfig, ThetaPrior

Tensor = torch.Tensor


@dataclass
class SGASPState:
    theta: Tensor
    inverse_lengthscale: Tensor
    sigma2_delta: Tensor
    nugget_ratio: Tensor

    @property
    def lengthscale(self) -> Tensor:
        return torch.reciprocal(torch.clamp(self.inverse_lengthscale, min=torch.finfo(self.inverse_lengthscale.dtype).tiny))

    @property
    def nugget_variance(self) -> Tensor:
        return self.sigma2_delta * self.nugget_ratio


@dataclass
class SGASPStateSpec:
    dim_theta: int
    dim_x: int

    @property
    def dim_state(self) -> int:
        return self.dim_theta + self.dim_x + 2

    @property
    def log_sigma2_index(self) -> int:
        return self.dim_theta + self.dim_x

    @property
    def log_eta_index(self) -> int:
        return self.dim_theta + self.dim_x + 1


class SGASPParameterPrior:
    """
    Prior for the transformed S-GaSP state.

    The sampled state is ``[theta, log(psi_delta), log(sigma_delta^2), log(eta)]``.
    The jointly robust prior from Gu and Wang is applied to ``psi_delta`` and
    ``eta``.  The paper uses the improper prior ``1 / sigma_delta^2``; in this
    log-parameterization this is flat, so a broad computational log-domain is
    used only to initialize and stabilize TMCMC.
    """

    def __init__(
        self,
        *,
        theta_prior: ThetaPrior | Sequence[PriorConfig] | Sequence[tuple[float, float]],
        dim_x: int,
        c_values: Sequence[float] | Tensor,
        robust_a: float | None = None,
        robust_b: float = 1.0,
        sigma2_bounds: tuple[float, float],
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> None:
        self.theta_prior = self._build_theta_prior(theta_prior)
        self.dim_x = int(dim_x)
        self.dtype = dtype
        self.device = torch.device("cpu") if device is None else torch.device(device)
        c_tensor = torch.as_tensor(c_values, dtype=self.dtype, device=self.device).reshape(-1)
        if c_tensor.numel() != self.dim_x:
            raise ValueError(f"c_values must have length {self.dim_x}")
        if torch.any(c_tensor <= 0):
            raise ValueError("S-GaSP robust-prior C_i values must be positive")
        self.c_values = c_tensor
        self.robust_a = float(0.5 - self.dim_x if robust_a is None else robust_a)
        self.robust_b = float(robust_b)
        if self.robust_b <= 0:
            raise ValueError("robust_b must be positive")
        lower, upper = float(sigma2_bounds[0]), float(sigma2_bounds[1])
        if not (0.0 < lower < upper):
            raise ValueError("sigma2_bounds must satisfy 0 < lower < upper")
        self.sigma2_bounds = (lower, upper)
        self.log_sigma2_bounds = (math.log(lower), math.log(upper))
        self.spec = SGASPStateSpec(dim_theta=self.theta_prior.dim_theta, dim_x=self.dim_x)
        if self.robust_a + self.dim_x + 1.0 <= 0.0:
            raise ValueError("jointly robust prior is not normalizable for the requested a")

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
    def from_observations(
        cls,
        *,
        theta_prior: ThetaPrior | Sequence[PriorConfig] | Sequence[tuple[float, float]],
        X_obs: Tensor,
        y_field: Tensor,
        robust_a: float | None = None,
        robust_b: float = 1.0,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> "SGASPParameterPrior":
        device_obj = torch.device("cpu") if device is None else torch.device(device)
        X = torch.as_tensor(X_obs, dtype=dtype, device=device_obj)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        n_obs, dim_x = int(X.shape[0]), int(X.shape[1])
        ranges = torch.clamp(torch.max(X, dim=0).values - torch.min(X, dim=0).values, min=1e-8)
        c_values = ranges * (float(n_obs) ** (-1.0 / float(dim_x)))
        y = torch.as_tensor(y_field, dtype=dtype, device=device_obj).reshape(-1)
        centered = y - torch.mean(y)
        scale = float(torch.mean(centered.square()).detach().cpu().item())
        if not math.isfinite(scale) or scale <= 0.0:
            scale = max(float(torch.mean(torch.abs(y)).detach().cpu().item()) ** 2, 1.0)
        sigma2_bounds = (max(1e-12, 1e-8 * scale), max(1e-10, 1e4 * scale))
        return cls(
            theta_prior=theta_prior,
            dim_x=dim_x,
            c_values=c_values,
            robust_a=robust_a,
            robust_b=robust_b,
            sigma2_bounds=sigma2_bounds,
            dtype=dtype,
            device=device_obj,
        )

    def sample_torch(self, n_samples: int, *, dtype: torch.dtype | None = None, device=None) -> Tensor:
        dtype = self.dtype if dtype is None else dtype
        device_obj = self.device if device is None else torch.device(device)
        n_samples = int(n_samples)
        theta = self.theta_prior.sample_torch(n_samples, dtype=dtype, device=device_obj)
        shape = self.robust_a + self.dim_x + 1.0
        total = np.random.gamma(shape=shape, scale=1.0 / self.robust_b, size=n_samples)
        proportions = np.random.dirichlet(np.ones(self.dim_x + 1, dtype=float), size=n_samples)
        u = total.reshape(-1, 1) * proportions
        c_np = self.c_values.detach().cpu().numpy().reshape(1, -1)
        inverse_lengthscale = np.clip(u[:, : self.dim_x] / c_np, 1e-300, np.inf)
        nugget_ratio = np.clip(u[:, self.dim_x], 1e-300, np.inf)
        log_sigma2 = np.random.uniform(
            self.log_sigma2_bounds[0],
            self.log_sigma2_bounds[1],
            size=(n_samples, 1),
        )
        blocks = [
            theta,
            torch.as_tensor(np.log(inverse_lengthscale), dtype=dtype, device=device_obj),
            torch.as_tensor(log_sigma2, dtype=dtype, device=device_obj),
            torch.as_tensor(np.log(nugget_ratio).reshape(-1, 1), dtype=dtype, device=device_obj),
        ]
        return torch.cat(blocks, dim=1)

    def unpack(self, state: Tensor) -> SGASPState:
        state = torch.as_tensor(state, dtype=self.dtype, device=self.device).reshape(-1)
        if state.numel() != self.spec.dim_state:
            raise ValueError(f"state dimension mismatch: expected {self.spec.dim_state}, got {state.numel()}")
        theta = state[: self.spec.dim_theta]
        log_psi = state[self.spec.dim_theta : self.spec.log_sigma2_index]
        log_sigma2 = state[self.spec.log_sigma2_index]
        log_eta = state[self.spec.log_eta_index]
        return SGASPState(
            theta=theta,
            inverse_lengthscale=torch.exp(log_psi),
            sigma2_delta=torch.exp(log_sigma2),
            nugget_ratio=torch.exp(log_eta),
        )

    def theta_from_state_batch(self, state_batch: Tensor) -> Tensor:
        state_batch = torch.as_tensor(state_batch, dtype=self.dtype, device=self.device)
        if state_batch.ndim == 1:
            state_batch = state_batch.reshape(1, -1)
        return state_batch[:, : self.spec.dim_theta]

    def log_prob_torch(self, state_batch: Tensor) -> Tensor:
        state_batch = torch.as_tensor(state_batch, dtype=self.dtype, device=self.device)
        if state_batch.ndim == 1:
            state_batch = state_batch.reshape(1, -1)
        if state_batch.shape[1] != self.spec.dim_state:
            raise ValueError(f"state dimension mismatch: expected {self.spec.dim_state}, got {state_batch.shape[1]}")
        logp = self.theta_prior.log_prob_torch(state_batch[:, : self.spec.dim_theta]).to(
            dtype=self.dtype,
            device=self.device,
        )
        log_psi = state_batch[:, self.spec.dim_theta : self.spec.log_sigma2_index]
        log_sigma2 = state_batch[:, self.spec.log_sigma2_index]
        log_eta = state_batch[:, self.spec.log_eta_index]
        finite = (
            torch.isfinite(logp)
            & torch.all(torch.isfinite(log_psi), dim=1)
            & torch.isfinite(log_sigma2)
            & torch.isfinite(log_eta)
            & torch.all((log_psi > -60.0) & (log_psi < 60.0), dim=1)
            & (log_eta > -60.0)
            & (log_eta < 60.0)
            & (log_sigma2 >= self.log_sigma2_bounds[0])
            & (log_sigma2 <= self.log_sigma2_bounds[1])
        )
        psi = torch.exp(torch.clamp(log_psi, min=-60.0, max=60.0))
        eta = torch.exp(torch.clamp(log_eta, min=-60.0, max=60.0))
        total = torch.sum(self.c_values.reshape(1, -1) * psi, dim=1) + eta
        robust_logp = self.robust_a * torch.log(torch.clamp(total, min=torch.finfo(self.dtype).tiny))
        robust_logp = robust_logp - self.robust_b * total
        jacobian_logp = torch.sum(log_psi, dim=1) + log_eta
        log_sigma_width = self.log_sigma2_bounds[1] - self.log_sigma2_bounds[0]
        sigma_logp = torch.full_like(log_sigma2, -math.log(log_sigma_width))
        out = logp + robust_logp + jacobian_logp + sigma_logp
        return torch.where(finite, out, torch.full_like(out, -torch.inf))

    def log_pdf(self, state_batch: Tensor) -> Tensor:
        return self.log_prob_torch(state_batch).reshape(-1, 1)
