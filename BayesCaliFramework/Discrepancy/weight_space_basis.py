# -*- coding: utf-8 -*-
"""Nyström weight-space basis functions.

基函数只描述单位输出尺度的相关核；整体方差、谱收缩和几何约束由上层
discrepancy 模型处理。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import torch

from .gp_kernel import KernelConfig, as_2d_points, covariance_kernel, prepare_lengthscale, symmetrize

Tensor = torch.Tensor


@dataclass
class BasisDiagnostics:
    """Diagnostics for the retained Nyström basis."""

    support_size: int
    retained_rank: int
    min_eigenvalue: float
    max_eigenvalue: float


class WeightSpaceBasis:
    """Nyström feature map for a unit-outputscale covariance kernel."""

    def __init__(
        self,
        support_points: Tensor,
        *,
        kernel: Literal["rbf", "matern"] = "rbf",
        matern_nu: float = 2.5,
        ard: bool = True,
        eigenvalue_tol: float = 1e-10,
        jitter: float = 1e-8,
    ) -> None:
        support_points = as_2d_points(
            support_points,
            dtype=torch.float64,
            device=support_points.device,
        )
        self.support_points = support_points
        self.dim_x = int(support_points.shape[1])
        self.kernel_config = KernelConfig(kernel=kernel, matern_nu=matern_nu, ard=ard, jitter=jitter)
        self.ard = bool(ard)
        self.eigenvalue_tol = float(eigenvalue_tol)
        self.jitter = float(jitter)

        self.lengthscale: Optional[Tensor] = None
        self.eigenvectors: Optional[Tensor] = None
        self.eigenvalues: Optional[Tensor] = None
        self.retained_rank: Optional[int] = None
        self.diagnostics: Optional[BasisDiagnostics] = None
        self.is_fitted = False

    def _kernel_matrix(self, X1: Tensor, X2: Optional[Tensor], lengthscale: Tensor) -> Tensor:
        return covariance_kernel(
            as_2d_points(X1, dtype=torch.float64, device=self.support_points.device),
            None if X2 is None else as_2d_points(X2, dtype=torch.float64, device=self.support_points.device),
            lengthscale=lengthscale,
            outputscale=1.0,
            config=self.kernel_config,
        )

    def fit(self, lengthscale: Tensor | float, *, max_rank: Optional[int] = None) -> "WeightSpaceBasis":
        """Build and truncate the Nyström feature space."""
        lengthscale = prepare_lengthscale(
            lengthscale,
            dim_x=self.dim_x,
            ard=self.ard,
            dtype=torch.float64,
            device=self.support_points.device,
        )
        Kzz = self._kernel_matrix(self.support_points, None, lengthscale)
        Kzz = symmetrize(Kzz)
        Kzz = Kzz + self.jitter * torch.eye(
            Kzz.shape[0],
            dtype=torch.float64,
            device=self.support_points.device,
        )

        eigenvalues, eigenvectors = torch.linalg.eigh(Kzz)
        mask = eigenvalues > self.eigenvalue_tol
        eigenvalues = eigenvalues[mask]
        eigenvectors = eigenvectors[:, mask]

        order = torch.argsort(eigenvalues, descending=True)
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]

        if max_rank is not None:
            keep = min(int(max_rank), int(eigenvalues.numel()))
            eigenvalues = eigenvalues[:keep]
            eigenvectors = eigenvectors[:, :keep]
        if eigenvalues.numel() == 0:
            raise RuntimeError("Nyström basis retained no positive eigenvalues")

        self.lengthscale = lengthscale
        self.eigenvalues = eigenvalues
        self.eigenvectors = eigenvectors
        self.retained_rank = int(eigenvalues.numel())
        self.diagnostics = BasisDiagnostics(
            support_size=int(self.support_points.shape[0]),
            retained_rank=self.retained_rank,
            min_eigenvalue=float(eigenvalues.min().item()),
            max_eigenvalue=float(eigenvalues.max().item()),
        )
        self.is_fitted = True
        return self

    def features(self, X: Tensor) -> Tensor:
        """Return Phi(X) = K_XZ U Lambda^{-1/2}."""
        if not self.is_fitted:
            raise RuntimeError("WeightSpaceBasis has not been fitted")
        assert self.lengthscale is not None
        assert self.eigenvectors is not None
        assert self.eigenvalues is not None
        X = as_2d_points(X, dtype=torch.float64, device=self.support_points.device)
        Kxz = self._kernel_matrix(X, self.support_points, self.lengthscale)
        scaled = self.eigenvectors / torch.sqrt(self.eigenvalues).unsqueeze(0)
        return Kxz @ scaled
