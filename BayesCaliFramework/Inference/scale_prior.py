# -*- coding: utf-8 -*-
"""Shared positive variance-scale priors for hierarchical discrepancy models."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch

Tensor = torch.Tensor


@dataclass(frozen=True)
class VarianceScalePriorMetadata:
    prior: str
    variance_bounds: tuple[float, float]
    reference_std: Optional[float]
    kappa_ref: float
    pc_tail_probability: Optional[float]
    pc_tail_scale: Optional[float]


class VarianceScalePrior:
    """Prior for a raw variance multiplier through an average-field STD scale.

    The default ``pc`` prior is exponential on

        a = sqrt(raw_variance * kappa_ref),

    where ``a`` is the average discrepancy standard deviation implied by the
    projected covariance.  This keeps the prior comparable across kernels whose
    diagonal normalization differs after projection.
    """

    def __init__(
        self,
        *,
        prior: str,
        variance_bounds: tuple[float, float],
        reference_std: Optional[float] = None,
        kappa_ref: float = 1.0,
        pc_tail_probability: float = 0.1,
        pc_tail_scale: float = 1.0,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> None:
        prior_key = str(prior).strip().lower().replace("-", "_")
        if prior_key in {"log_uniform", "jeffreys"}:
            prior_key = "loguniform"
        if prior_key not in {"pc", "loguniform"}:
            raise ValueError("variance scale prior must be 'pc' or 'loguniform'")
        lower, upper = float(variance_bounds[0]), float(variance_bounds[1])
        if not (0.0 < lower < upper):
            raise ValueError("variance_bounds must satisfy 0 < lower < upper")
        self.prior = prior_key
        self.variance_bounds = (lower, upper)
        self.log_variance_bounds = (math.log(lower), math.log(upper))
        self.dtype = dtype
        self.device = torch.device("cpu") if device is None else torch.device(device)
        self.kappa_ref = max(float(kappa_ref), 1e-30)
        self.reference_std = None if reference_std is None else max(float(reference_std), 1e-30)
        self.pc_tail_probability = float(pc_tail_probability)
        self.pc_tail_scale = float(pc_tail_scale)
        if self.prior == "pc":
            if self.reference_std is None:
                raise ValueError("pc variance scale prior requires reference_std")
            if not (0.0 < self.pc_tail_probability < 1.0):
                raise ValueError("pc_tail_probability must be in (0, 1)")
            if not (self.pc_tail_scale > 0.0):
                raise ValueError("pc_tail_scale must be positive")
            self.pc_rate = -math.log(self.pc_tail_probability) / (
                self.pc_tail_scale * self.reference_std
            )
        else:
            self.pc_rate = None

    def metadata(self) -> VarianceScalePriorMetadata:
        return VarianceScalePriorMetadata(
            prior=self.prior,
            variance_bounds=self.variance_bounds,
            reference_std=self.reference_std,
            kappa_ref=float(self.kappa_ref),
            pc_tail_probability=None if self.prior != "pc" else float(self.pc_tail_probability),
            pc_tail_scale=None if self.prior != "pc" else float(self.pc_tail_scale),
        )

    def sample_log_variance(
        self,
        n_samples: int,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> Tensor:
        dtype = self.dtype if dtype is None else dtype
        device_obj = self.device if device is None else torch.device(device)
        n = int(n_samples)
        lo, hi = self.log_variance_bounds
        if self.prior == "loguniform":
            return torch.empty(n, 1, dtype=dtype, device=device_obj).uniform_(lo, hi)

        assert self.pc_rate is not None
        lower, upper = self.variance_bounds
        values: list[Tensor] = []
        remaining = n
        attempts = 0
        while remaining > 0 and attempts < 20:
            attempts += 1
            draw_count = max(remaining * 2, 32)
            uniform = torch.rand(draw_count, dtype=dtype, device=device_obj).clamp_min(torch.finfo(dtype).tiny)
            avg_std = -torch.log(uniform) / float(self.pc_rate)
            variance = avg_std.square() / float(self.kappa_ref)
            mask = (variance >= lower) & (variance <= upper)
            accepted = variance[mask]
            if accepted.numel() > 0:
                take = min(remaining, int(accepted.numel()))
                values.append(accepted[:take])
                remaining -= take
        if remaining > 0:
            uniform = torch.rand(remaining, dtype=dtype, device=device_obj).clamp_min(torch.finfo(dtype).tiny)
            avg_std = -torch.log(uniform) / float(self.pc_rate)
            variance = torch.clamp(avg_std.square() / float(self.kappa_ref), min=lower, max=upper)
            values.append(variance)
        return torch.log(torch.cat(values, dim=0).reshape(n, 1))

    def log_prob_log_variance(self, log_variance: Tensor) -> Tensor:
        log_variance = torch.as_tensor(log_variance, dtype=self.dtype, device=self.device).reshape(-1)
        lo, hi = self.log_variance_bounds
        in_bounds = (log_variance >= lo) & (log_variance <= hi)
        neg_inf = torch.full_like(log_variance, -torch.inf)
        if self.prior == "loguniform":
            log_width = math.log(hi - lo)
            return torch.where(in_bounds, torch.full_like(log_variance, -log_width), neg_inf)

        assert self.pc_rate is not None
        variance = torch.exp(log_variance)
        avg_std = torch.sqrt(torch.clamp(variance * float(self.kappa_ref), min=torch.finfo(self.dtype).tiny))
        log_density = (
            math.log(float(self.pc_rate))
            - float(self.pc_rate) * avg_std
            + torch.log(avg_std)
            - math.log(2.0)
        )
        return torch.where(in_bounds, log_density, neg_inf)
