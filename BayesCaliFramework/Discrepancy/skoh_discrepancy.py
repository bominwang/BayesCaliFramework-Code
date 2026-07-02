# -*- coding: utf-8 -*-
"""
Discretized SKOH discrepancy model.

该实现对应 Gu and Wang 的 discretized scaled KOH shrinkage process：

    R_z^a = R_delta - r_C(x)^T (R_C + N_C / lambda I)^(-1) r_C(x')

因此 SKOH 可以看成普通 KOH discrepancy covariance 的 L2-shrinkage 版本。
"""
from __future__ import annotations

from typing import Optional

import torch

from .gp_kernel import as_2d_points, covariance_kernel, symmetrize
from .koh_discrepancy import KOHDiscrepancy, KOHDiscrepancyConfig

Tensor = torch.Tensor


class SKOHDiscrepancy(KOHDiscrepancy):
    """Discretized scaled-KOH discrepancy GP."""

    def __init__(
        self,
        dim_x: int,
        config: Optional[KOHDiscrepancyConfig] = None,
        lengthscale: Optional[Tensor | float] = None,
        outputscale: Optional[Tensor | float] = None,
        mean_constant: float = 0.0,
        lambda_scale: Optional[float] = None,
        constraint_points: Optional[Tensor] = None,
    ) -> None:
        super().__init__(
            dim_x=dim_x,
            config=config,
            lengthscale=lengthscale,
            outputscale=outputscale,
            mean_constant=mean_constant,
        )
        self.lambda_scale = None if lambda_scale is None else float(lambda_scale)
        self.constraint_points: Optional[Tensor] = None
        self.n_constraints: Optional[int] = None
        self._constraint_cholesky: Optional[Tensor] = None
        if constraint_points is not None:
            self.set_constraint_points(constraint_points)

    def set_constraint_points(self, points: Tensor, lambda_scale: Optional[float] = None) -> "SKOHDiscrepancy":
        """设置 discretized SKOH 的约束点 x_C。"""
        points = as_2d_points(points, dtype=self.dtype, device=self.device)
        if points.shape[1] != self.dim_x:
            raise ValueError(f"constraint_points 维度不匹配: expected {self.dim_x}, got {points.shape[1]}")
        self.constraint_points = points
        self.n_constraints = int(points.shape[0])
        if lambda_scale is not None:
            self.lambda_scale = float(lambda_scale)
        if self.lambda_scale is None:
            self.lambda_scale = 0.5 * float(self.n_constraints)
        if self.lambda_scale <= 0:
            raise ValueError("lambda_scale must be positive")
        self._constraint_cholesky = None
        return self

    def _check_constraints(self) -> None:
        if self.constraint_points is None or self.n_constraints is None:
            raise RuntimeError("SKOH constraint points are not initialized")
        if self.lambda_scale is None or self.lambda_scale <= 0:
            raise RuntimeError("SKOH lambda_scale must be positive")

    def _correlation_with_params(
        self,
        X1: Tensor,
        X2: Optional[Tensor],
        *,
        lengthscale: Tensor,
    ) -> Tensor:
        return covariance_kernel(
            self._points(X1),
            None if X2 is None else self._points(X2),
            lengthscale=lengthscale,
            outputscale=torch.tensor(1.0, dtype=self.dtype, device=self.device),
            config=self.kernel_config,
        )

    def _scaled_correlation_with_params(
        self,
        X1: Tensor,
        X2: Optional[Tensor],
        *,
        lengthscale: Tensor,
    ) -> Tensor:
        """
        返回 SKOH 相关矩阵 R_z^a(X1, X2)。

        公式与论文 Lemma 2.4 Eq. (24)/(25) 一致。
        """
        self._check_constraints()
        assert self.constraint_points is not None
        assert self.n_constraints is not None

        X1 = self._points(X1)
        X2_points = X1 if X2 is None else self._points(X2)
        base = self._correlation_with_params(X1, X2_points, lengthscale=lengthscale)
        K_cc = self._correlation_with_params(self.constraint_points, None, lengthscale=lengthscale)
        K_cc = symmetrize(K_cc)
        ridge = float(self.n_constraints) / float(self.lambda_scale)
        K_tilde = K_cc + ridge * torch.eye(self.n_constraints, dtype=self.dtype, device=self.device)
        K_c1 = self._correlation_with_params(self.constraint_points, X1, lengthscale=lengthscale)
        K_c2 = K_c1 if X2 is None else self._correlation_with_params(self.constraint_points, X2_points, lengthscale=lengthscale)
        chol = self._stable_cholesky(K_tilde)
        correction = K_c1.T @ torch.cholesky_solve(K_c2, chol)
        scaled = base - correction
        return symmetrize(scaled) if X2 is None else scaled

    def _covariance_with_params(
        self,
        X1: Tensor,
        X2: Optional[Tensor],
        *,
        lengthscale: Tensor,
        outputscale: Tensor,
    ) -> Tensor:
        return outputscale * self._scaled_correlation_with_params(
            X1,
            X2,
            lengthscale=lengthscale,
        )

    def fit_empirical_bayes(
        self,
        *,
        X: Tensor,
        y: Tensor,
        eta_samples: Tensor,
        obs_noise_var: float,
        eta_cov_samples: Optional[Tensor] = None,
        constraint_points: Optional[Tensor] = None,
        lambda_scale: Optional[float] = None,
        n_restarts: int = 4,
        adam_steps: int = 200,
        lbfgs_steps: int = 40,
        seed: Optional[int] = None,
    ) -> "SKOHDiscrepancy":
        """
        通过 theta-prior-integrated marginal likelihood 估计 SKOH 超参数。

        默认 constraint_points = X，lambda_scale = n_constraints / 2。
        """
        X_prepared = self._points(X)
        if constraint_points is None:
            constraint_points = X_prepared
        self.set_constraint_points(constraint_points, lambda_scale=lambda_scale)
        super().fit_empirical_bayes(
            X=X_prepared,
            y=y,
            eta_samples=eta_samples,
            eta_cov_samples=eta_cov_samples,
            obs_noise_var=obs_noise_var,
            n_restarts=n_restarts,
            adam_steps=adam_steps,
            lbfgs_steps=lbfgs_steps,
            seed=seed,
        )
        self.fit_diagnostics.update(
            {
                "n_constraints": int(self.n_constraints),
                "lambda_scale": float(self.lambda_scale),
            }
        )
        return self

    def hyperparameters(self) -> dict[str, Tensor | float | str | int]:
        result = super().hyperparameters()
        result["model"] = "SKOH"
        result["n_constraints"] = int(self.n_constraints) if self.n_constraints is not None else 0
        result["lambda_scale"] = float(self.lambda_scale) if self.lambda_scale is not None else float("nan")
        return result
