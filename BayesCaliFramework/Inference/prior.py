# -*- coding: utf-8 -*-
"""
校准参数先验分布。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
import torch

Tensor = torch.Tensor


@dataclass
class PriorConfig:
    """单个标量校准参数的先验配置。"""

    param1: float
    param2: float
    dist_type: Literal["uniform", "gaussian"] = "uniform"

    def __post_init__(self) -> None:
        if self.dist_type not in {"uniform", "gaussian"}:
            raise ValueError("dist_type 必须是 'uniform' 或 'gaussian'")
        if self.dist_type == "uniform" and not self.param1 < self.param2:
            raise ValueError("uniform 先验需要 param1 < param2")
        if self.dist_type == "gaussian" and self.param2 <= 0:
            raise ValueError("gaussian 先验标准差必须为正")

    @property
    def mean(self) -> float:
        return self.param1 if self.dist_type == "gaussian" else 0.5 * (self.param1 + self.param2)

    @property
    def std(self) -> float:
        if self.dist_type == "gaussian":
            return self.param2
        return (self.param2 - self.param1) / math.sqrt(12.0)

    def sample(self, n_samples: int) -> np.ndarray:
        if self.dist_type == "uniform":
            return np.random.uniform(self.param1, self.param2, n_samples)
        return np.random.normal(self.param1, self.param2, n_samples)

    def log_prob_numpy(self, value: np.ndarray) -> np.ndarray:
        value = np.asarray(value)
        if self.dist_type == "uniform":
            in_bounds = (value >= self.param1) & (value <= self.param2)
            return np.where(in_bounds, -math.log(self.param2 - self.param1), -np.inf)
        z = (value - self.param1) / self.param2
        return -0.5 * z**2 - math.log(self.param2) - 0.5 * math.log(2.0 * math.pi)


class ThetaPrior:
    """独立校准参数联合先验。"""

    def __init__(self, configs: Sequence[PriorConfig]) -> None:
        if len(configs) == 0:
            raise ValueError("ThetaPrior 至少需要一个参数先验")
        self.configs = list(configs)
        self.dim_theta = len(self.configs)

    @classmethod
    def from_bounds(cls, bounds: Sequence[tuple[float, float]]) -> "ThetaPrior":
        return cls([PriorConfig(float(lb), float(ub), "uniform") for lb, ub in bounds])

    def sample(self, n_samples: int) -> np.ndarray:
        return np.column_stack([config.sample(n_samples) for config in self.configs])

    def sample_torch(
        self,
        n_samples: int,
        *,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> Tensor:
        return torch.as_tensor(self.sample(n_samples), dtype=dtype, device=device)

    def log_prob_numpy(self, theta: np.ndarray) -> np.ndarray:
        theta = np.atleast_2d(theta)
        if theta.shape[1] != self.dim_theta:
            raise ValueError(f"theta 维度不匹配: expected {self.dim_theta}, got {theta.shape[1]}")
        logp = np.zeros(theta.shape[0])
        for index, config in enumerate(self.configs):
            logp = logp + config.log_prob_numpy(theta[:, index])
        return logp

    def log_prob_torch(self, theta: Tensor) -> Tensor:
        theta = torch.as_tensor(theta)
        if theta.ndim == 1:
            theta = theta.unsqueeze(0)
        if theta.shape[1] != self.dim_theta:
            raise ValueError(f"theta 维度不匹配: expected {self.dim_theta}, got {theta.shape[1]}")

        logp = torch.zeros(theta.shape[0], dtype=theta.dtype, device=theta.device)
        gaussian_const = 0.5 * math.log(2.0 * math.pi)
        for index, config in enumerate(self.configs):
            value = theta[:, index]
            if config.dist_type == "uniform":
                in_bounds = (value >= config.param1) & (value <= config.param2)
                component = torch.full_like(value, -torch.inf)
                component = torch.where(
                    in_bounds,
                    torch.full_like(value, -math.log(config.param2 - config.param1)),
                    component,
                )
            else:
                sigma = torch.tensor(config.param2, dtype=theta.dtype, device=theta.device)
                z = (value - config.param1) / sigma
                component = -0.5 * z.square() - torch.log(sigma) - gaussian_const
            logp = logp + component
        return logp

    def bounds_numpy(self) -> np.ndarray:
        bounds = []
        for config in self.configs:
            if config.dist_type == "uniform":
                bounds.append((config.param1, config.param2))
            else:
                bounds.append((config.param1 - 4.0 * config.param2, config.param1 + 4.0 * config.param2))
        return np.asarray(bounds, dtype=float)

    def bounds_tensors(
        self,
        *,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """返回参数边界张量，供几何标准化和诊断使用。"""
        lower = []
        upper = []
        has_lower = []
        has_upper = []
        for config in self.configs:
            if config.dist_type == "uniform":
                lower.append(float(config.param1))
                upper.append(float(config.param2))
                has_lower.append(True)
                has_upper.append(True)
            else:
                lower.append(float(config.param1 - 4.0 * config.param2))
                upper.append(float(config.param1 + 4.0 * config.param2))
                has_lower.append(True)
                has_upper.append(True)
        return (
            torch.tensor(lower, dtype=dtype, device=device),
            torch.tensor(upper, dtype=dtype, device=device),
            torch.tensor(has_lower, dtype=torch.bool, device=device),
            torch.tensor(has_upper, dtype=torch.bool, device=device),
        )

    def characteristic_scales(
        self,
        *,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> Tensor:
        """返回每个校准参数的典型尺度，用于灵敏度几何标准化。"""
        scales = []
        for config in self.configs:
            if config.dist_type == "uniform":
                scales.append(max(float(config.param2 - config.param1), 1e-8))
            else:
                scales.append(max(float(config.param2), 1e-8))
        return torch.tensor(scales, dtype=dtype, device=device)

    def midpoint(
        self,
        *,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> Tensor:
        return torch.tensor([config.mean for config in self.configs], dtype=dtype, device=device)

    def __len__(self) -> int:
        return self.dim_theta
