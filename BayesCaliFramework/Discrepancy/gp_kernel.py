# -*- coding: utf-8 -*-
"""
偏差 GP 的公共核函数工具。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional

import torch

Tensor = torch.Tensor


@dataclass
class KernelConfig:
    """偏差 GP 核函数配置。"""

    kernel: Literal["rbf", "matern"] = "matern"
    matern_nu: float = 2.5
    ard: bool = True
    jitter: float = 1e-8


def as_2d_points(value: Tensor, *, dtype: torch.dtype, device: torch.device) -> Tensor:
    """将空间/物理输入点整理为二维张量。"""
    value = torch.as_tensor(value, dtype=dtype, device=device)
    if value.ndim == 1:
        value = value.reshape(-1, 1)
    if value.ndim != 2:
        raise ValueError("输入点必须是一维或二维张量")
    return value


def as_column(value: Tensor, *, dtype: torch.dtype, device: torch.device) -> Tensor:
    """将观测残差整理为列向量。"""
    value = torch.as_tensor(value, dtype=dtype, device=device)
    if value.ndim == 1:
        value = value.unsqueeze(-1)
    if value.ndim != 2 or value.shape[1] != 1:
        raise ValueError("当前偏差 GP 只支持标量场输出，残差必须为 [n] 或 [n, 1]")
    return value


def prepare_lengthscale(
    lengthscale: Tensor | float,
    *,
    dim_x: int,
    ard: bool,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    """整理 lengthscale 形状。"""
    lengthscale = torch.as_tensor(lengthscale, dtype=dtype, device=device).reshape(-1)
    if ard:
        if lengthscale.numel() == 1:
            lengthscale = lengthscale.repeat(dim_x)
        if lengthscale.numel() != dim_x:
            raise ValueError(f"ARD 核需要 {dim_x} 个 lengthscale")
    else:
        if lengthscale.numel() != 1:
            raise ValueError("各向同性核只需要一个 lengthscale")
    return torch.clamp(lengthscale, min=1e-12)


def default_lengthscale(points: Tensor, *, ard: bool = True) -> Tensor:
    """根据点集距离给出稳健的初始 lengthscale。"""
    points = as_2d_points(points, dtype=torch.float64, device=points.device)
    if points.shape[0] <= 1:
        base = torch.tensor(1.0, dtype=torch.float64, device=points.device)
    else:
        distance = torch.cdist(points, points)
        positive = distance[distance > 0]
        base = positive.median() if positive.numel() > 0 else torch.tensor(1.0, dtype=torch.float64, device=points.device)
        base = torch.clamp(base, min=1e-3)
    return base.repeat(points.shape[1]) if ard else base.reshape(1)


def covariance_kernel(
    X1: Tensor,
    X2: Optional[Tensor],
    *,
    lengthscale: Tensor,
    outputscale: Tensor | float = 1.0,
    config: KernelConfig,
) -> Tensor:
    """计算 RBF/Matern 协方差矩阵。"""
    X1 = as_2d_points(X1, dtype=torch.float64, device=X1.device)
    X2 = X1 if X2 is None else as_2d_points(X2, dtype=torch.float64, device=X1.device)
    lengthscale = prepare_lengthscale(
        lengthscale,
        dim_x=X1.shape[1],
        ard=config.ard,
        dtype=torch.float64,
        device=X1.device,
    )
    outputscale = torch.as_tensor(outputscale, dtype=torch.float64, device=X1.device).reshape(())

    if config.ard:
        scaled = (X1.unsqueeze(1) - X2.unsqueeze(0)) / lengthscale.reshape(1, 1, -1)
    else:
        scaled = (X1.unsqueeze(1) - X2.unsqueeze(0)) / lengthscale.reshape(1, 1, 1)
    sq_dist = torch.sum(scaled.square(), dim=-1)

    if config.kernel == "rbf":
        base = torch.exp(-0.5 * sq_dist)
    elif config.kernel == "matern":
        radius = torch.sqrt(torch.clamp(sq_dist, min=0.0))
        if abs(config.matern_nu - 0.5) < 1e-12:
            base = torch.exp(-radius)
        elif abs(config.matern_nu - 1.5) < 1e-12:
            scaled_radius = math.sqrt(3.0) * radius
            base = (1.0 + scaled_radius) * torch.exp(-scaled_radius)
        elif abs(config.matern_nu - 2.5) < 1e-12:
            scaled_radius = math.sqrt(5.0) * radius
            base = (1.0 + scaled_radius + (5.0 / 3.0) * sq_dist) * torch.exp(-scaled_radius)
        else:
            raise ValueError("Matern 核只支持 nu=0.5, 1.5, 2.5")
    else:
        raise ValueError(f"未知核函数: {config.kernel}")

    return outputscale * base


def symmetrize(matrix: Tensor) -> Tensor:
    """对称化矩阵，削弱浮点误差。"""
    return 0.5 * (matrix + matrix.transpose(-1, -2))


def stable_cholesky(matrix: Tensor, *, jitter: float = 1e-8, max_tries: int = 8) -> Tensor:
    """带自适应 jitter 的 Cholesky 分解。"""
    matrix = symmetrize(matrix)
    if not torch.isfinite(matrix).all():
        raise RuntimeError("协方差矩阵包含 NaN 或 Inf")
    identity = torch.eye(matrix.shape[-1], dtype=matrix.dtype, device=matrix.device)
    scale = torch.mean(torch.abs(torch.diagonal(matrix))).clamp_min(1.0)
    current_jitter = 0.0
    last_error: Optional[RuntimeError] = None
    for _ in range(max_tries):
        try:
            return torch.linalg.cholesky(matrix + current_jitter * identity)
        except RuntimeError as error:
            last_error = error
            current_jitter = float(jitter * scale.item()) if current_jitter == 0.0 else 10.0 * current_jitter

    try:
        eigenvalues = torch.linalg.eigvalsh(matrix)
        spectral_jitter = max(0.0, -float(eigenvalues.min().item())) + float(jitter * scale.item())
        return torch.linalg.cholesky(matrix + spectral_jitter * identity)
    except Exception:
        # 极端病态时 eigvalsh 本身也可能失败，直接使用较大的对角加载兜底。
        large_jitter = max(float(current_jitter), 1e-4 * float(scale.item()))
        for _ in range(6):
            try:
                return torch.linalg.cholesky(matrix + large_jitter * identity)
            except RuntimeError as error:
                last_error = error
                large_jitter *= 10.0
        raise RuntimeError("协方差矩阵 Cholesky 稳定化失败") from last_error


def covariance_kernel_batch(
    X1: Tensor,
    X2: Optional[Tensor],
    *,
    lengthscales: Tensor,
    outputscales: Tensor,
    config: KernelConfig,
) -> Tensor:
    """批量计算协方差矩阵，支持每个粒子独立的超参数。

    Args:
        X1: [n1, dim_x]
        X2: [n2, dim_x] 或 None（使用 X1）
        lengthscales: [n, dim_x] 或 [n, 1]（每粒子 lengthscale）
        outputscales: [n]（每粒子 outputscale）
        config: 核函数配置

    Returns:
        [n, n1, n2] 协方差矩阵批
    """
    X1 = as_2d_points(X1, dtype=torch.float64, device=X1.device)
    X2 = X1 if X2 is None else as_2d_points(X2, dtype=torch.float64, device=X1.device)
    lengthscales = torch.as_tensor(lengthscales, dtype=torch.float64, device=X1.device)
    outputscales = torch.as_tensor(outputscales, dtype=torch.float64, device=X1.device)

    # lengthscales: [n, dim_x] or [n, 1]
    if lengthscales.ndim == 1:
        lengthscales = lengthscales.unsqueeze(0)  # [1, dim_x]
    lengthscales = torch.clamp(lengthscales, min=1e-12)  # [n, dim_x]

    # diff: [n1, n2, dim_x] → scale by [n, 1, 1, dim_x] → [n, n1, n2, dim_x]
    diff = X1.unsqueeze(1) - X2.unsqueeze(0)  # [n1, n2, dim_x]
    # broadcast: [1, n1, n2, dim_x] / [n, 1, 1, dim_x]
    scaled = diff.unsqueeze(0) / lengthscales.reshape(-1, 1, 1, lengthscales.shape[-1])  # [n, n1, n2, dim_x]
    sq_dist = torch.sum(scaled.square(), dim=-1)  # [n, n1, n2]

    if config.kernel == "rbf":
        base = torch.exp(-0.5 * sq_dist)
    elif config.kernel == "matern":
        radius = torch.sqrt(torch.clamp(sq_dist, min=0.0))
        if abs(config.matern_nu - 0.5) < 1e-12:
            base = torch.exp(-radius)
        elif abs(config.matern_nu - 1.5) < 1e-12:
            scaled_radius = math.sqrt(3.0) * radius
            base = (1.0 + scaled_radius) * torch.exp(-scaled_radius)
        elif abs(config.matern_nu - 2.5) < 1e-12:
            scaled_radius = math.sqrt(5.0) * radius
            base = (1.0 + scaled_radius + (5.0 / 3.0) * sq_dist) * torch.exp(-scaled_radius)
        else:
            raise ValueError("Matern 核只支持 nu=0.5, 1.5, 2.5")
    else:
        raise ValueError(f"未知核函数: {config.kernel}")

    return outputscales.reshape(-1, 1, 1) * base  # [n, n1, n2]


def log_marginal_gaussian(residual: Tensor, covariance: Tensor, *, jitter: float = 1e-8) -> Tensor:
    """计算零均值高斯边际对数似然。"""
    residual = as_column(residual, dtype=covariance.dtype, device=covariance.device)
    chol = stable_cholesky(covariance, jitter=jitter)
    alpha = torch.cholesky_solve(residual, chol)
    quadratic = torch.sum(residual * alpha)
    logdet = 2.0 * torch.sum(torch.log(torch.diagonal(chol)))
    n = residual.shape[0]
    return -0.5 * (n * math.log(2.0 * math.pi) + logdet + quadratic)
