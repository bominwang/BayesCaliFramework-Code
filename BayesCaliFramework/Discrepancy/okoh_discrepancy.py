# -*- coding: utf-8 -*-
"""
Plumlee 2017 / ProjKOH 硬正交 discrepancy GP.

该文件迁移旧版 ``ProjKOH/core`` 的 sampled modular orthogonal GP 逻辑。
与普通 KOH 不同，OKOH 的正交均值和协方差均依赖候选 theta，因此
posterior likelihood 不能省略 log-determinant 项。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import torch

from .gp_kernel import KernelConfig, as_2d_points, as_column, covariance_kernel, symmetrize
from .koh_discrepancy import ConditionalGaussian, KOHDiscrepancyConfig

Tensor = torch.Tensor
SensitivityFunction = Callable[[Tensor, Tensor], Tensor]
ObservationFunction = Callable[[Tensor], Tensor]

OKOH_FIXED_KERNEL = "rbf"
OKOH_FIXED_LENGTHSCALE = 0.5


@dataclass
class OrthogonalState:
    """某个 theta 下的正交 discrepancy 状态。"""

    theta: Tensor
    eta_mean: Tensor
    M_theta: Tensor
    W: Tensor
    w_field: Tensor
    r_field: Tensor
    A_theta: Tensor
    A_theta_inv: Tensor
    basis_operator: Tensor
    zeta_field: Tensor
    R_theta_field: Tensor
    discrepancy_covariance: Tensor
    observation_covariance: Tensor
    residual: Tensor
    cholesky: Tensor
    alpha: Tensor
    log_marginal_likelihood: Tensor
    weighted_singular_values: Tensor
    identifiable_rank: int


@dataclass
class OrthogonalProjectionState:
    """兼容外部诊断接口的投影状态摘要。"""

    quadrature_points: Tensor
    sensitivities: Tensor
    quadrature_weights: Tensor
    H: Tensor
    H_inverse: Tensor
    sensitivity_rank: int
    condition_number: float


class OKOHDiscrepancy:
    """
    theta-dependent sampled orthogonal GP discrepancy.

    外层负责提供：
    - ``observation_fn(theta)``: eta(X_f, theta)
    - ``sensitivity_fn(points, theta)``: d eta(points, theta) / d theta
    """

    def __init__(
        self,
        dim_x: int,
        dim_theta: int,
        observation_fn: ObservationFunction,
        sensitivity_fn: SensitivityFunction,
        observation_fn_batch: Optional[Callable[[Tensor], Tensor]] = None,
        sensitivity_fn_batch: Optional[Callable[[Tensor, Tensor], Tensor]] = None,
        config: Optional[KOHDiscrepancyConfig] = None,
        lengthscale: Optional[Tensor | float] = None,
        outputscale: Optional[Tensor | float] = None,
        projection_ridge: float = 1e-8,
        pinv_rcond: float = 1e-10,
    ) -> None:
        self.config = KOHDiscrepancyConfig() if config is None else config
        self.device = torch.device("cpu") if self.config.device is None else torch.device(self.config.device)
        self.dtype = self.config.dtype
        self.dim_x = int(dim_x)
        self.dim_theta = int(dim_theta)
        self.observation_fn = observation_fn
        self.sensitivity_fn = sensitivity_fn
        self.observation_fn_batch = observation_fn_batch
        self.sensitivity_fn_batch = sensitivity_fn_batch
        self.projection_ridge = float(projection_ridge)
        self.pinv_rcond = float(pinv_rcond)

        if self.config.mean_type != "zero":
            raise ValueError("OKOH/ProjKOH baseline 使用 Plumlee 的诱导均值 zeta_theta，mean_type 必须为 zero")

        self.kernel_config = KernelConfig(
            kernel=OKOH_FIXED_KERNEL,
            matern_nu=self.config.matern_nu,
            ard=self.config.ard,
            jitter=self.config.noise_constraint,
        )
        self.lengthscale: Optional[Tensor] = None
        self.outputscale: Optional[Tensor] = None
        self.integrated_log_marginal_likelihood: Optional[float] = None
        self.obs_noise_var: Optional[float] = None
        self.X_field: Optional[Tensor] = None
        self.y_field: Optional[Tensor] = None
        self.quadrature_points: Optional[Tensor] = None
        self.quadrature_weights: Optional[Tensor] = None
        self.n_quadrature: Optional[int] = None
        self.fit_diagnostics: dict[str, float | int] = {}
        self.is_fitted = False
        self._theta_samples: Optional[Tensor] = None
        self._state_cache: dict[tuple[float, ...], OrthogonalState] = {}
        self._fitted_kernel_blocks: Optional[tuple[Tensor, Tensor, Tensor, Tensor]] = None

        if lengthscale is not None and outputscale is not None:
            self.set_hyperparameters(lengthscale=lengthscale, outputscale=outputscale)

    @staticmethod
    def _theta_key(theta: Tensor) -> tuple[float, ...]:
        theta_cpu = theta.detach().cpu().reshape(-1).numpy()
        return tuple(float(f"{value:.12f}") for value in theta_cpu)

    @staticmethod
    def _stable_cholesky(covariance: Tensor, max_tries: int = 10) -> Tensor:
        covariance = symmetrize(covariance)
        identity = torch.eye(covariance.shape[-1], dtype=covariance.dtype, device=covariance.device)
        scale = torch.mean(torch.abs(torch.diagonal(covariance))).clamp_min(1.0)
        jitter = 0.0
        last_error: Optional[RuntimeError] = None
        for _ in range(max_tries):
            try:
                return torch.linalg.cholesky(covariance + jitter * identity)
            except RuntimeError as error:
                last_error = error
                jitter = float(1e-10 * scale.item()) if jitter == 0.0 else 10.0 * jitter

        eigenvalues = torch.linalg.eigvalsh(covariance)
        spectral_jitter = max(0.0, -float(eigenvalues.min().item())) + float(1e-8 * scale.item())
        try:
            return torch.linalg.cholesky(covariance + spectral_jitter * identity)
        except RuntimeError as error:
            raise RuntimeError("failed to stabilize covariance matrix for Cholesky factorization") from error

    def _points(self, X: Tensor) -> Tensor:
        X = as_2d_points(X, dtype=self.dtype, device=self.device)
        if X.shape[1] != self.dim_x:
            raise ValueError(f"x 维度不匹配: expected {self.dim_x}, got {X.shape[1]}")
        return X

    def _check_ready(self) -> None:
        if (
            self.lengthscale is None
            or self.X_field is None
            or self.y_field is None
            or self.quadrature_points is None
            or self.quadrature_weights is None
        ):
            raise RuntimeError("OKOHDiscrepancy 尚未完成拟合或初始化")

    def _check_data_ready(self) -> None:
        if (
            self.X_field is None
            or self.y_field is None
            or self.quadrature_points is None
            or self.quadrature_weights is None
        ):
            raise RuntimeError("OKOHDiscrepancy 尚未初始化观测数据和积分点")

    def set_hyperparameters(
        self,
        *,
        lengthscale: Tensor | float,
        outputscale: Tensor | float,
    ) -> "OKOHDiscrepancy":
        lengthscale_tensor = torch.as_tensor(lengthscale, dtype=self.dtype, device=self.device).reshape(-1)
        if self.config.ard:
            if lengthscale_tensor.numel() == 1:
                lengthscale_tensor = lengthscale_tensor.repeat(self.dim_x)
            if lengthscale_tensor.numel() != self.dim_x:
                raise ValueError(f"ARD kernel 需要 {self.dim_x} 个 lengthscale")
        elif lengthscale_tensor.numel() != 1:
            raise ValueError("非 ARD kernel 只需要一个 lengthscale")
        self.lengthscale = torch.clamp(lengthscale_tensor, min=1e-12)
        self.outputscale = torch.as_tensor(outputscale, dtype=self.dtype, device=self.device).reshape(())
        self._fitted_kernel_blocks = None
        self._state_cache.clear()
        return self

    def _correlation_matrix(
        self,
        X1: Tensor,
        X2: Optional[Tensor] = None,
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

    @staticmethod
    def _stable_cholesky_batch(covariances: Tensor, max_tries: int = 8) -> Tensor:
        """Batched Cholesky with the same jitter strategy used by single states."""
        covariances = symmetrize(covariances)
        batch = covariances.shape[0]
        n = covariances.shape[-1]
        identity = torch.eye(n, dtype=covariances.dtype, device=covariances.device).reshape(1, n, n)
        diagonal = torch.diagonal(covariances, dim1=-2, dim2=-1)
        scale = torch.mean(torch.abs(diagonal), dim=1).clamp_min(1.0)
        jitter = torch.zeros(batch, dtype=covariances.dtype, device=covariances.device)
        for attempt in range(max_tries):
            try:
                return torch.linalg.cholesky(covariances + jitter.reshape(batch, 1, 1) * identity)
            except RuntimeError:
                if attempt == 0:
                    jitter = 1e-10 * scale
                else:
                    jitter = 10.0 * torch.clamp(jitter, min=1e-30)

        rows = [
            OKOHDiscrepancy._stable_cholesky(covariances[i], max_tries=max_tries)
            for i in range(batch)
        ]
        return torch.stack(rows, dim=0)

    def _active_outputscale(self, outputscale: Optional[Tensor | float]) -> Tensor:
        if outputscale is None:
            if self.outputscale is None:
                raise RuntimeError("OKOH outputscale is hierarchical; pass outputscale for this posterior state")
            outputscale_tensor = self.outputscale
        else:
            outputscale_tensor = torch.as_tensor(outputscale, dtype=self.dtype, device=self.device).reshape(())
        return torch.clamp(outputscale_tensor, min=torch.finfo(self.dtype).tiny)

    def _kernel_blocks(
        self,
        *,
        lengthscale: Tensor,
        projection_ridge: float,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Kernel blocks shared by all theta values for fixed hyperparameters."""
        self._check_data_ready()
        assert self.X_field is not None
        assert self.quadrature_points is not None
        W = symmetrize(self._correlation_matrix(self.quadrature_points, lengthscale=lengthscale))
        w_field = self._correlation_matrix(self.X_field, self.quadrature_points, lengthscale=lengthscale)
        r_field = symmetrize(self._correlation_matrix(self.X_field, self.X_field, lengthscale=lengthscale))
        W_chol = self._stable_cholesky(
            W + projection_ridge * torch.eye(W.shape[0], dtype=self.dtype, device=self.device)
        )
        return W, w_field, r_field, W_chol

    def _active_kernel_blocks(
        self,
        *,
        lengthscale: Tensor,
        projection_ridge: float,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Reuse fitted kernel blocks when the fitted hyperparameters are active."""
        if (
            self.is_fitted
            and self.lengthscale is not None
            and self._fitted_kernel_blocks is not None
            and projection_ridge == self.projection_ridge
            and torch.allclose(lengthscale, self.lengthscale)
        ):
            return self._fitted_kernel_blocks
        return self._kernel_blocks(lengthscale=lengthscale, projection_ridge=projection_ridge)

    def _initial_hyperparameters(self, X: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        pairwise = torch.cdist(X, X)
        positive = pairwise[pairwise > 0]
        median_distance = positive.median().item() if positive.numel() > 0 else 1.0
        init_lengthscale = torch.full(
            (self.dim_x if self.config.ard else 1,),
            max(median_distance, 0.1),
            dtype=self.dtype,
            device=self.device,
        )
        centered_y = y - y.mean()
        init_outputscale = torch.tensor(max(centered_y.var().item(), 1e-3), dtype=self.dtype, device=self.device)
        return init_lengthscale, init_outputscale

    def _initialize_quadrature(
        self,
        X: Tensor,
        n_quadrature: Optional[int],
        quadrature_points: Optional[Tensor],
        quadrature_weights: Optional[Tensor],
        seed: Optional[int],
    ) -> None:
        if quadrature_points is None:
            if n_quadrature is None:
                n_quadrature = max(64, 4 * X.shape[0], 8 * self.dim_theta)
            if self.dim_x == 1:
                lower = torch.min(X, dim=0).values
                upper = torch.max(X, dim=0).values
                quadrature_points = torch.linspace(
                    float(lower.item()),
                    float(upper.item()),
                    int(n_quadrature),
                    dtype=self.dtype,
                    device=self.device,
                ).reshape(-1, 1)
            else:
                generator = torch.Generator(device="cpu")
                if seed is not None:
                    generator.manual_seed(int(seed))
                lower = torch.min(X, dim=0).values
                upper = torch.max(X, dim=0).values
                unit = torch.rand((int(n_quadrature), self.dim_x), generator=generator, dtype=self.dtype)
                quadrature_points = lower.unsqueeze(0) + (upper - lower).unsqueeze(0) * unit.to(self.device)
        quadrature_points = self._points(quadrature_points)

        if quadrature_weights is None:
            quadrature_weights = torch.full(
                (quadrature_points.shape[0],),
                1.0 / quadrature_points.shape[0],
                dtype=self.dtype,
                device=self.device,
            )
        else:
            quadrature_weights = torch.as_tensor(quadrature_weights, dtype=self.dtype, device=self.device).reshape(-1)
            if quadrature_weights.numel() != quadrature_points.shape[0]:
                raise ValueError("quadrature_weights 长度必须等于 quadrature_points 数量")
            quadrature_weights = quadrature_weights / torch.clamp(torch.sum(quadrature_weights), min=1e-30)

        self.quadrature_points = quadrature_points
        self.quadrature_weights = quadrature_weights
        self.n_quadrature = int(quadrature_points.shape[0])

    def _state_from_theta(
        self,
        theta: Tensor,
        *,
        lengthscale: Tensor,
        outputscale: Tensor,
        projection_ridge: float,
        use_cache: bool,
    ) -> OrthogonalState:
        self._check_data_ready()
        theta = torch.as_tensor(theta, dtype=self.dtype, device=self.device).reshape(-1)
        if theta.numel() != self.dim_theta:
            raise ValueError(f"theta 维度不匹配: expected {self.dim_theta}, got {theta.numel()}")
        outputscale = self._active_outputscale(outputscale)
        cache_key = self._theta_key(theta) + (float(outputscale.detach().cpu().item()),)
        if use_cache and cache_key in self._state_cache:
            cached = self._state_cache[cache_key]
            if torch.allclose(cached.theta, theta):
                return cached

        assert self.X_field is not None
        assert self.y_field is not None
        assert self.quadrature_points is not None
        assert self.quadrature_weights is not None
        W, w_field, r_field, W_chol = self._active_kernel_blocks(
            lengthscale=lengthscale,
            projection_ridge=projection_ridge,
        )

        eta_mean = as_column(self.observation_fn(theta), dtype=self.dtype, device=self.device)
        M_theta = torch.as_tensor(
            self.sensitivity_fn(self.quadrature_points, theta),
            dtype=self.dtype,
            device=self.device,
        )
        if M_theta.shape != (self.quadrature_points.shape[0], self.dim_theta):
            raise ValueError(
                "sensitivity_fn 返回形状必须为 "
                f"[{self.quadrature_points.shape[0]}, {self.dim_theta}], got {tuple(M_theta.shape)}"
            )

        # 与旧版 ProjKOH/core 保持一致：sampled modular OGP 使用未加权的
        # M_theta^T W M_theta；quadrature_weights 仅保留给诊断和后续扩展。
        A_theta = M_theta.T @ W @ M_theta
        A_theta = symmetrize(A_theta)
        A_reg = A_theta + float(projection_ridge) * torch.eye(self.dim_theta, dtype=self.dtype, device=self.device)
        A_inv = torch.linalg.solve(
            A_reg,
            torch.eye(self.dim_theta, dtype=self.dtype, device=self.device),
        )

        basis_operator = M_theta @ A_inv @ M_theta.T
        zeta_field = torch.zeros_like(eta_mean)
        R_theta_field = r_field - w_field @ basis_operator @ w_field.T
        R_theta_field = symmetrize(R_theta_field)
        discrepancy_covariance = outputscale * R_theta_field
        observation_covariance = discrepancy_covariance + float(self.obs_noise_var) * torch.eye(
            self.X_field.shape[0],
            dtype=self.dtype,
            device=self.device,
        )
        residual = self.y_field - eta_mean - zeta_field
        cholesky = self._stable_cholesky(observation_covariance)
        alpha = torch.cholesky_solve(residual, cholesky)
        quadratic = torch.sum(residual * alpha)
        logdet = 2.0 * torch.sum(torch.log(torch.diagonal(cholesky)))
        log_marginal = -0.5 * (
            self.X_field.shape[0] * math.log(2.0 * math.pi)
            + logdet
            + quadratic
        )

        singular_values = torch.linalg.svdvals(W_chol @ M_theta)
        if singular_values.numel() == 0:
            identifiable_rank = 0
        else:
            threshold = 1e-8 * max(float(singular_values.max().item()), 1.0)
            identifiable_rank = int(torch.sum(singular_values > threshold).item())

        state = OrthogonalState(
            theta=theta,
            eta_mean=eta_mean,
            M_theta=M_theta,
            W=W,
            w_field=w_field,
            r_field=r_field,
            A_theta=A_theta,
            A_theta_inv=A_inv,
            basis_operator=basis_operator,
            zeta_field=zeta_field,
            R_theta_field=R_theta_field,
            discrepancy_covariance=discrepancy_covariance,
            observation_covariance=observation_covariance,
            residual=residual,
            cholesky=cholesky,
            alpha=alpha,
            log_marginal_likelihood=log_marginal,
            weighted_singular_values=singular_values,
            identifiable_rank=identifiable_rank,
        )
        if use_cache:
            self._state_cache[cache_key] = state
        return state

    def _log_likelihood_batch_from_theta(
        self,
        theta_samples: Tensor,
        *,
        lengthscale: Tensor,
        outputscale: Tensor,
        projection_ridge: float,
    ) -> Tensor:
        """Batched OKOH Gaussian log likelihood for fixed hyperparameters."""
        self._check_data_ready()
        theta_samples = torch.as_tensor(theta_samples, dtype=self.dtype, device=self.device)
        if theta_samples.ndim == 1:
            theta_samples = theta_samples.reshape(1, -1)
        if theta_samples.ndim != 2 or theta_samples.shape[1] != self.dim_theta:
            raise ValueError(f"theta_samples must have shape [batch, {self.dim_theta}]")

        assert self.X_field is not None
        assert self.y_field is not None
        assert self.quadrature_points is not None

        W, w_field, r_field, _ = self._active_kernel_blocks(
            lengthscale=lengthscale,
            projection_ridge=projection_ridge,
        )
        if self.observation_fn_batch is not None:
            eta = torch.as_tensor(
                self.observation_fn_batch(theta_samples),
                dtype=self.dtype,
                device=self.device,
            )
            if eta.ndim == 3 and eta.shape[-1] == 1:
                eta = eta[..., 0]
        else:
            eta_rows = [
                as_column(self.observation_fn(theta_samples[i]), dtype=self.dtype, device=self.device)[:, 0]
                for i in range(theta_samples.shape[0])
            ]
            eta = torch.stack(eta_rows, dim=0)

        if self.sensitivity_fn_batch is not None:
            M = torch.as_tensor(
                self.sensitivity_fn_batch(self.quadrature_points, theta_samples),
                dtype=self.dtype,
                device=self.device,
            )
        else:
            sensitivity_rows = [
                torch.as_tensor(
                    self.sensitivity_fn(self.quadrature_points, theta_samples[i]),
                    dtype=self.dtype,
                    device=self.device,
                )
                for i in range(theta_samples.shape[0])
            ]
            M = torch.stack(sensitivity_rows, dim=0)
        if M.shape[1:] != (self.quadrature_points.shape[0], self.dim_theta):
            raise ValueError("sensitivity_fn returned an incompatible batched shape")

        A = torch.matmul(torch.matmul(M.transpose(1, 2), W.unsqueeze(0)), M)
        A = symmetrize(A)
        eye_p = torch.eye(self.dim_theta, dtype=self.dtype, device=self.device).unsqueeze(0)
        A_reg = A + float(projection_ridge) * eye_p
        A_inv = torch.linalg.solve(A_reg, eye_p.expand(theta_samples.shape[0], -1, -1))
        basis_operator = torch.matmul(torch.matmul(M, A_inv), M.transpose(1, 2))
        correction = torch.matmul(torch.matmul(w_field.unsqueeze(0), basis_operator), w_field.T.unsqueeze(0))
        R = symmetrize(r_field.unsqueeze(0) - correction)
        eye_n = torch.eye(self.X_field.shape[0], dtype=self.dtype, device=self.device).unsqueeze(0)
        outputscale_tensor = torch.as_tensor(outputscale, dtype=self.dtype, device=self.device)
        if outputscale_tensor.numel() == 1:
            outputscale_factor = self._active_outputscale(outputscale_tensor.reshape(())).reshape(1, 1, 1)
        else:
            outputscale_tensor = outputscale_tensor.reshape(-1)
            if outputscale_tensor.numel() != theta_samples.shape[0]:
                raise ValueError("outputscale must be scalar or have one value per theta")
            outputscale_factor = torch.clamp(outputscale_tensor, min=0.0).reshape(-1, 1, 1)
        covariance = outputscale_factor * R + float(self.obs_noise_var) * eye_n
        residual = self.y_field[:, 0].reshape(1, -1) - eta
        chol = self._stable_cholesky_batch(covariance)
        whitened = torch.linalg.solve_triangular(chol, residual.unsqueeze(-1), upper=False).squeeze(-1)
        quadratic = torch.sum(whitened.square(), dim=1)
        logdet = 2.0 * torch.sum(torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)), dim=1)
        return -0.5 * (
            self.X_field.shape[0] * math.log(2.0 * math.pi)
            + logdet
            + quadratic
        )

    def _integrated_log_marginal_likelihood(
        self,
        *,
        theta_samples: Tensor,
        lengthscale: Tensor,
        outputscale: Tensor,
        projection_ridge: float,
    ) -> Tensor:
        values = self._log_likelihood_batch_from_theta(
            theta_samples,
            lengthscale=lengthscale,
            outputscale=outputscale,
            projection_ridge=projection_ridge,
        )
        return torch.logsumexp(values, dim=0) - math.log(theta_samples.shape[0])

    def initialize_hierarchical(
        self,
        *,
        X: Tensor,
        y: Tensor,
        obs_noise_var: float,
        n_quadrature: Optional[int] = None,
        quadrature_points: Optional[Tensor] = None,
        quadrature_weights: Optional[Tensor] = None,
        projection_ridge: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> "OKOHDiscrepancy":
        """Initialize fixed OGP geometry; outputscale is sampled in the calibration posterior."""
        if seed is not None:
            torch.manual_seed(seed)

        X = self._points(X)
        y = as_column(y, dtype=self.dtype, device=self.device)
        self.X_field = X
        self.y_field = y
        self.obs_noise_var = float(obs_noise_var)
        self.projection_ridge = self.projection_ridge if projection_ridge is None else float(projection_ridge)
        self._theta_samples = None
        self._initialize_quadrature(
            X=X,
            n_quadrature=n_quadrature,
            quadrature_points=quadrature_points,
            quadrature_weights=quadrature_weights,
            seed=seed,
        )

        self.lengthscale = torch.full(
            (self.dim_x if self.config.ard else 1,),
            OKOH_FIXED_LENGTHSCALE,
            dtype=self.dtype,
            device=self.device,
        )
        self.outputscale = None
        self.integrated_log_marginal_likelihood = None
        self._fitted_kernel_blocks = self._kernel_blocks(
            lengthscale=self.lengthscale,
            projection_ridge=self.projection_ridge,
        )
        self.fit_diagnostics = {
            "n_quadrature": int(self.n_quadrature),
            "projection_ridge": float(self.projection_ridge),
            "kernel_fixed_to_rbf": 1,
            "lengthscale_fixed": 1,
            "fixed_lengthscale": float(OKOH_FIXED_LENGTHSCALE),
            "outputscale_hierarchical": 1,
        }
        self._state_cache.clear()
        self.is_fitted = True
        return self

    def fit_empirical_bayes(
        self,
        *,
        X: Tensor,
        y: Tensor,
        theta_samples: Tensor,
        obs_noise_var: float,
        n_quadrature: Optional[int] = None,
        quadrature_points: Optional[Tensor] = None,
        quadrature_weights: Optional[Tensor] = None,
        n_restarts: int = 4,
        adam_steps: int = 120,
        lbfgs_steps: int = 30,
        projection_ridge: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> "OKOHDiscrepancy":
        """通过 theta-prior-integrated orthogonal marginal likelihood 估计 OKOH 超参数。"""
        raise RuntimeError(
            "OKOH no longer supports empirical-Bayes outputscale fitting; "
            "use initialize_hierarchical() and sample log(outputscale) with OKOHCalibrator."
        )
        if seed is not None:
            torch.manual_seed(seed)
        if n_restarts <= 0:
            raise ValueError("n_restarts must be positive")

        X = self._points(X)
        y = as_column(y, dtype=self.dtype, device=self.device)
        theta_samples = torch.as_tensor(theta_samples, dtype=self.dtype, device=self.device)
        if theta_samples.ndim == 1:
            theta_samples = theta_samples.reshape(-1, self.dim_theta)
        if theta_samples.ndim != 2 or theta_samples.shape[1] != self.dim_theta:
            raise ValueError(f"theta_samples 必须为 [n_samples, {self.dim_theta}]")

        self.X_field = X
        self.y_field = y
        self.obs_noise_var = float(obs_noise_var)
        self.projection_ridge = self.projection_ridge if projection_ridge is None else float(projection_ridge)
        self._theta_samples = theta_samples
        self._initialize_quadrature(
            X=X,
            n_quadrature=n_quadrature,
            quadrature_points=quadrature_points,
            quadrature_weights=quadrature_weights,
            seed=seed,
        )

        _, init_outputscale = self._initial_hyperparameters(X, y)
        fixed_lengthscale = torch.full(
            (self.dim_x if self.config.ard else 1,),
            OKOH_FIXED_LENGTHSCALE,
            dtype=self.dtype,
            device=self.device,
        )
        best_value: Optional[float] = None
        best_state: Optional[dict[str, Tensor]] = None

        for restart in range(int(n_restarts)):
            if restart == 0:
                log_outputscale_init = torch.log(init_outputscale.unsqueeze(0))
            else:
                log_outputscale_init = torch.log(init_outputscale.unsqueeze(0)) + 0.5 * torch.randn(
                    1,
                    dtype=self.dtype,
                    device=self.device,
                )

            log_outputscale = torch.nn.Parameter(log_outputscale_init.clone())
            parameters = [log_outputscale]

            optimizer = torch.optim.Adam(parameters, lr=0.05)
            for _ in range(int(adam_steps)):
                optimizer.zero_grad()
                objective = -self._integrated_log_marginal_likelihood(
                    theta_samples=theta_samples,
                    lengthscale=fixed_lengthscale,
                    outputscale=torch.exp(log_outputscale[0]),
                    projection_ridge=self.projection_ridge,
                )
                objective.backward()
                optimizer.step()

            if lbfgs_steps > 0:
                optimizer_lbfgs = torch.optim.LBFGS(
                    parameters,
                    lr=0.5,
                    max_iter=int(lbfgs_steps),
                    line_search_fn="strong_wolfe",
                )

                def closure() -> Tensor:
                    optimizer_lbfgs.zero_grad()
                    objective_inner = -self._integrated_log_marginal_likelihood(
                        theta_samples=theta_samples,
                        lengthscale=fixed_lengthscale,
                        outputscale=torch.exp(log_outputscale[0]),
                        projection_ridge=self.projection_ridge,
                    )
                    objective_inner.backward()
                    return objective_inner

                try:
                    optimizer_lbfgs.step(closure)
                except RuntimeError:
                    pass

            current_value = self._integrated_log_marginal_likelihood(
                theta_samples=theta_samples,
                lengthscale=fixed_lengthscale,
                outputscale=torch.exp(log_outputscale.detach()[0]),
                projection_ridge=self.projection_ridge,
            ).detach()
            if best_value is None or current_value.item() > best_value:
                best_value = float(current_value.item())
                best_state = {
                    "lengthscale": fixed_lengthscale.clone(),
                    "outputscale": torch.exp(log_outputscale.detach()[0]).clone(),
                }

        if best_state is None or best_value is None:
            raise RuntimeError("failed to optimize OKOH discrepancy hyperparameters")

        self.set_hyperparameters(
            lengthscale=best_state["lengthscale"],
            outputscale=best_state["outputscale"],
        )
        self.integrated_log_marginal_likelihood = float(best_value)
        self._fitted_kernel_blocks = self._kernel_blocks(
            lengthscale=self.lengthscale,
            projection_ridge=self.projection_ridge,
        )
        self.fit_diagnostics = {
            "n_theta_samples": int(theta_samples.shape[0]),
            "n_restarts": int(n_restarts),
            "n_quadrature": int(self.n_quadrature),
            "projection_ridge": float(self.projection_ridge),
            "integrated_log_marginal_likelihood": float(best_value),
            "kernel_fixed_to_rbf": 1,
            "lengthscale_fixed": 1,
            "fixed_lengthscale": float(OKOH_FIXED_LENGTHSCALE),
        }
        self._state_cache.clear()
        self.is_fitted = True
        return self

    def build_orthogonal_state(self, theta: Tensor, outputscale: Optional[Tensor | float] = None) -> OrthogonalState:
        if not self.is_fitted:
            raise RuntimeError("OKOHDiscrepancy 尚未拟合")
        self._check_ready()
        return self._state_from_theta(
            theta,
            lengthscale=self.lengthscale,
            outputscale=self._active_outputscale(outputscale),
            projection_ridge=self.projection_ridge,
            use_cache=True,
        )

    def log_likelihood(self, theta: Tensor, outputscale: Optional[Tensor | float] = None) -> Tensor:
        """返回完整 Gaussian log likelihood，包含 theta-dependent logdet。"""
        return self.build_orthogonal_state(theta, outputscale=outputscale).log_marginal_likelihood

    def log_likelihood_batch(self, theta_batch: Tensor, outputscale: Optional[Tensor | float] = None) -> Tensor:
        """Return full theta-dependent Gaussian log likelihood for a theta batch."""
        if not self.is_fitted:
            raise RuntimeError("OKOHDiscrepancy has not been fitted")
        self._check_ready()
        if outputscale is not None:
            outputscale_tensor = torch.as_tensor(outputscale, dtype=self.dtype, device=self.device)
            if outputscale_tensor.numel() == 1:
                return self._log_likelihood_batch_from_theta(
                    theta_batch,
                    lengthscale=self.lengthscale,
                    outputscale=self._active_outputscale(outputscale_tensor.reshape(())),
                    projection_ridge=self.projection_ridge,
                )
            theta_batch = torch.as_tensor(theta_batch, dtype=self.dtype, device=self.device)
            if theta_batch.ndim == 1:
                theta_batch = theta_batch.reshape(1, -1)
            outputscale_tensor = outputscale_tensor.reshape(-1)
            if outputscale_tensor.numel() != theta_batch.shape[0]:
                raise ValueError("outputscale must be scalar or have one value per theta")
            return self._log_likelihood_batch_from_theta(
                theta_batch,
                lengthscale=self.lengthscale,
                outputscale=outputscale_tensor,
                projection_ridge=self.projection_ridge,
            )
        return self._log_likelihood_batch_from_theta(
            theta_batch,
            lengthscale=self.lengthscale,
            outputscale=self._active_outputscale(None),
            projection_ridge=self.projection_ridge,
        )

    def posterior_discrepancy(
        self,
        X_new: Tensor,
        theta: Tensor,
        outputscale: Optional[Tensor | float] = None,
    ) -> ConditionalGaussian:
        """
        计算观测点上的 OKOH discrepancy 条件后验。

        当前新框架的 FieldEmulator 只支持观测自由度上的灵敏度，因此场输出模式下
        X_new 应与观测点一致；ScalarEmulator 可用于任意 x 点。
        """
        active_outputscale = self._active_outputscale(outputscale)
        state = self.build_orthogonal_state(theta, outputscale=active_outputscale)
        X_new = self._points(X_new)
        assert self.quadrature_points is not None
        assert self.X_field is not None

        M_new = torch.as_tensor(self.sensitivity_fn(X_new, state.theta), dtype=self.dtype, device=self.device)
        if M_new.shape != (X_new.shape[0], self.dim_theta):
            raise ValueError("sensitivity_fn 在 X_new 上返回形状不正确")

        w_new = self._correlation_matrix(X_new, self.quadrature_points, lengthscale=self.lengthscale)
        r_new_field = self._correlation_matrix(X_new, self.X_field, lengthscale=self.lengthscale)
        r_new_new = self._correlation_matrix(X_new, X_new, lengthscale=self.lengthscale)
        r_new_new = symmetrize(r_new_new)

        R_cross = r_new_field - w_new @ state.basis_operator @ state.w_field.T
        R_new = r_new_new - w_new @ state.basis_operator @ w_new.T
        R_new = symmetrize(R_new)
        K_cross = active_outputscale * R_cross
        mean = K_cross @ state.alpha
        covariance = active_outputscale * R_new - K_cross @ torch.cholesky_solve(K_cross.T, state.cholesky)
        return ConditionalGaussian(mean=mean, covariance=symmetrize(covariance))

    def predict(
        self,
        X_new: Tensor,
        theta: Tensor,
        outputscale: Optional[Tensor | float] = None,
    ) -> tuple[Tensor, Tensor]:
        posterior = self.posterior_discrepancy(X_new, theta, outputscale=outputscale)
        return posterior.mean, posterior.std

    def projection_diagnostics(
        self,
        theta: Tensor,
        outputscale: Optional[Tensor | float] = 1.0,
    ) -> dict[str, Tensor | float | int | str]:
        state = self.build_orthogonal_state(theta, outputscale=outputscale)
        singular_values = state.weighted_singular_values
        if singular_values.numel() == 0 or float(singular_values.max().item()) <= 0.0:
            condition_number = float("inf")
        else:
            positive = singular_values[singular_values > 1e-12]
            condition_number = float((positive.max() / positive.min()).item()) if positive.numel() > 0 else float("inf")
        return {
            "model": "OKOH",
            "kernel": self.kernel_config.kernel,
            "n_quadrature": int(self.n_quadrature),
            "sensitivity_rank": int(state.identifiable_rank),
            "condition_number": condition_number,
            "singular_values": singular_values.detach().clone(),
            "A_theta": state.A_theta.detach().clone(),
        }

    def hyperparameters(self) -> dict[str, Tensor | float | str | int]:
        if not self.is_fitted:
            raise RuntimeError("OKOHDiscrepancy 尚未拟合")
        result: dict[str, Tensor | float | str | int] = {
            "model": "OKOH",
            "kernel": self.kernel_config.kernel,
            "lengthscale": self.lengthscale.detach().clone(),
            "outputscale": None if self.outputscale is None else self.outputscale.detach().clone(),
            "outputscale_hierarchical": int(self.outputscale is None),
            "obs_noise_var": float(self.obs_noise_var),
            "n_quadrature": int(self.n_quadrature),
            "projection_ridge": float(self.projection_ridge),
            "integrated_log_marginal_likelihood": (
                None
                if self.integrated_log_marginal_likelihood is None
                else float(self.integrated_log_marginal_likelihood)
            ),
        }
        result.update(self.fit_diagnostics)
        return result
