# -*- coding: utf-8 -*-
"""
模块化 KOH 偏差 Gaussian process.

该实现只负责普通 KOH 的 discrepancy GP:
1. 外层 Wrapper 从 theta prior 中采样，并计算 eta(X_f, theta_s)。
2. 本类最大化对 theta prior 积分后的 marginal likelihood，得到全局 psi_hat。
3. posterior inference 阶段固定该 covariance，不再引入 theta_ref 或正交投影。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional

import torch

from .gp_kernel import (
    KernelConfig,
    as_2d_points,
    as_column,
    covariance_kernel,
    log_marginal_gaussian,
    prepare_lengthscale,
    symmetrize,
)

Tensor = torch.Tensor


@dataclass
class KOHDiscrepancyConfig:
    """普通 KOH discrepancy GP 配置。"""

    kernel: Literal["rbf", "matern"] = "rbf"
    matern_nu: float = 2.5
    ard: bool = True
    mean_type: Literal["zero", "constant"] = "zero"
    noise_constraint: float = 1e-6
    dtype: torch.dtype = torch.float64
    device: Optional[torch.device | str] = None


@dataclass
class ConditionalGaussian:
    """GP 条件预测结果。"""

    mean: Tensor
    covariance: Tensor

    @property
    def std(self) -> Tensor:
        return torch.sqrt(torch.clamp(torch.diagonal(self.covariance), min=0.0)).unsqueeze(-1)


class KOHDiscrepancy:
    """
    Classical plug-in discrepancy GP for modular KOH.

    注意：这里的 EB 目标与旧版 KOH 保持一致，是
    log int p(y | theta, psi) p(theta) dtheta 的 Monte Carlo 近似。
    """

    def __init__(
        self,
        dim_x: int,
        config: Optional[KOHDiscrepancyConfig] = None,
        lengthscale: Optional[Tensor | float] = None,
        outputscale: Optional[Tensor | float] = None,
        mean_constant: float = 0.0,
    ) -> None:
        self.config = KOHDiscrepancyConfig() if config is None else config
        self.device = torch.device("cpu") if self.config.device is None else torch.device(self.config.device)
        self.dtype = self.config.dtype
        self.dim_x = int(dim_x)
        self.kernel_config = KernelConfig(
            kernel=self.config.kernel,
            matern_nu=self.config.matern_nu,
            ard=self.config.ard,
            jitter=self.config.noise_constraint,
        )

        self.lengthscale: Optional[Tensor] = None
        self.outputscale: Optional[Tensor] = None
        self.mean_constant = torch.tensor(float(mean_constant), dtype=self.dtype, device=self.device)
        self.integrated_log_marginal_likelihood: Optional[float] = None
        self.train_covariance: Optional[Tensor] = None
        self.observation_covariance_matrix: Optional[Tensor] = None
        self.observation_cholesky: Optional[Tensor] = None
        self.observation_logdet: Optional[Tensor] = None
        self.obs_noise_var: Optional[float] = None
        self.fit_diagnostics: dict[str, float | int] = {}
        self.is_fitted = False

        if lengthscale is not None and outputscale is not None:
            self.set_hyperparameters(
                lengthscale=lengthscale,
                outputscale=outputscale,
                mean_constant=mean_constant,
            )

    def _points(self, X: Tensor) -> Tensor:
        X = as_2d_points(X, dtype=self.dtype, device=self.device)
        if X.shape[1] != self.dim_x:
            raise ValueError(f"x 维度不匹配: expected {self.dim_x}, got {X.shape[1]}")
        return X

    def _eta_samples(self, eta_samples: Tensor, n_obs: int) -> Tensor:
        eta_samples = torch.as_tensor(eta_samples, dtype=self.dtype, device=self.device)
        if eta_samples.ndim == 3 and eta_samples.shape[-1] == 1:
            eta_samples = eta_samples[..., 0]
        if eta_samples.ndim == 1:
            eta_samples = eta_samples.reshape(1, -1)
        if eta_samples.ndim != 2:
            raise ValueError("eta_samples 必须为 [n_theta, n_obs] 或 [n_theta, n_obs, 1]")
        if eta_samples.shape[1] != n_obs:
            raise ValueError(f"eta_samples 的观测维度应为 {n_obs}, got {eta_samples.shape[1]}")
        return eta_samples

    def _check_fitted(self) -> None:
        if not self.is_fitted or self.lengthscale is None or self.outputscale is None:
            raise RuntimeError("KOHDiscrepancy 尚未拟合")

    @staticmethod
    def _stable_cholesky(covariance: Tensor, max_tries: int = 6) -> Tensor:
        """与旧版 KOH 一致的 Cholesky 稳定化策略。"""
        covariance = symmetrize(covariance)
        identity = torch.eye(covariance.shape[-1], dtype=covariance.dtype, device=covariance.device)

        jitter = 0.0
        last_error: Optional[RuntimeError] = None
        for _ in range(max_tries):
            try:
                return torch.linalg.cholesky(covariance + jitter * identity)
            except RuntimeError as error:
                last_error = error
                jitter = 1e-10 if jitter == 0.0 else jitter * 10.0

        raise RuntimeError("Failed to stabilize covariance matrix for Cholesky factorization") from last_error

    def set_hyperparameters(
        self,
        *,
        lengthscale: Tensor | float,
        outputscale: Tensor | float,
        mean_constant: Optional[float] = None,
    ) -> "KOHDiscrepancy":
        """显式设置 discrepancy 超参数。"""
        self.lengthscale = prepare_lengthscale(
            lengthscale,
            dim_x=self.dim_x,
            ard=self.config.ard,
            dtype=self.dtype,
            device=self.device,
        )
        self.outputscale = torch.as_tensor(outputscale, dtype=self.dtype, device=self.device).reshape(())
        if mean_constant is not None:
            self.mean_constant = torch.tensor(float(mean_constant), dtype=self.dtype, device=self.device)
        self.is_fitted = True
        return self

    def _mean_with_constant(self, X: Tensor, mean_constant: Optional[Tensor] = None) -> Tensor:
        if self.config.mean_type == "zero":
            return torch.zeros(X.shape[0], 1, dtype=self.dtype, device=self.device)
        constant = self.mean_constant if mean_constant is None else mean_constant.reshape(())
        return torch.full(
            (X.shape[0], 1),
            float(constant.detach().item()),
            dtype=self.dtype,
            device=self.device,
        )

    def mean(self, X: Tensor) -> Tensor:
        """返回 fitted discrepancy 先验均值。"""
        self._check_fitted()
        return self._mean_with_constant(self._points(X))

    def _covariance_with_params(
        self,
        X1: Tensor,
        X2: Optional[Tensor],
        *,
        lengthscale: Tensor,
        outputscale: Tensor,
    ) -> Tensor:
        K = covariance_kernel(
            self._points(X1),
            None if X2 is None else self._points(X2),
            lengthscale=lengthscale,
            outputscale=outputscale,
            config=self.kernel_config,
        )
        return symmetrize(K) if X2 is None else K

    def covariance(self, X1: Tensor, X2: Optional[Tensor] = None) -> Tensor:
        """返回 fitted discrepancy covariance。"""
        self._check_fitted()
        return self._covariance_with_params(
            X1,
            X2,
            lengthscale=self.lengthscale,
            outputscale=self.outputscale,
        )

    def observation_covariance(self, X: Tensor, noise_var: float | Tensor) -> Tensor:
        """返回 K_delta(X,X)+sigma_obs^2 I。"""
        X = self._points(X)
        covariance = self.covariance(X)
        noise_var = torch.as_tensor(noise_var, dtype=self.dtype, device=self.device).reshape(())
        identity = torch.eye(X.shape[0], dtype=self.dtype, device=self.device)
        return covariance + torch.clamp(noise_var, min=0.0) * identity

    def _initial_hyperparameters(self, X: Tensor, y: Tensor) -> tuple[Tensor, Tensor, Tensor]:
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
        init_outputscale = torch.tensor(
            max(centered_y.var().item(), 1e-3),
            dtype=self.dtype,
            device=self.device,
        )
        init_mean = torch.tensor(
            y.mean().item() if self.config.mean_type == "constant" else 0.0,
            dtype=self.dtype,
            device=self.device,
        )
        return init_lengthscale, init_outputscale, init_mean

    def _integrated_log_marginal_likelihood(
        self,
        *,
        X: Tensor,
        y: Tensor,
        eta_samples: Tensor,
        obs_noise_var: float,
        lengthscale: Tensor,
        outputscale: Tensor,
        mean_constant: Optional[Tensor],
        eta_cov_samples: Optional[Tensor] = None,
    ) -> Tensor:
        mean_field = self._mean_with_constant(X, mean_constant)[:, 0]
        K_delta = self._covariance_with_params(
            X,
            None,
            lengthscale=lengthscale,
            outputscale=outputscale,
        )
        noise_eye = float(obs_noise_var) * torch.eye(
            X.shape[0],
            dtype=self.dtype,
            device=self.device,
        )
        centered_residuals = y[:, 0].unsqueeze(0) - eta_samples - mean_field.unsqueeze(0)
        if eta_cov_samples is None:
            base_cov = K_delta + noise_eye
            chol = self._stable_cholesky(base_cov)
            whitened = torch.linalg.solve_triangular(chol, centered_residuals.transpose(0, 1), upper=False)
            quadratic = torch.sum(whitened.square(), dim=0)
            logdet = 2.0 * torch.sum(torch.log(torch.diagonal(chol)))
            log_liks = -0.5 * (X.shape[0] * math.log(2.0 * math.pi) + logdet + quadratic)
        else:
            eta_cov_samples = torch.as_tensor(eta_cov_samples, dtype=self.dtype, device=self.device)
            if eta_cov_samples.ndim != 3 or eta_cov_samples.shape != (
                eta_samples.shape[0],
                X.shape[0],
                X.shape[0],
            ):
                raise ValueError("eta_cov_samples must have shape [n_theta, n_obs, n_obs]")
            log_lik_terms = []
            for idx in range(eta_samples.shape[0]):
                base_cov = K_delta + symmetrize(eta_cov_samples[idx]) + noise_eye
                chol = self._stable_cholesky(base_cov)
                residual = centered_residuals[idx].reshape(-1, 1)
                whitened = torch.linalg.solve_triangular(chol, residual, upper=False)
                quadratic = torch.sum(whitened.square())
                logdet = 2.0 * torch.sum(torch.log(torch.diagonal(chol)))
                log_lik_terms.append(-0.5 * (X.shape[0] * math.log(2.0 * math.pi) + logdet + quadratic))
            log_liks = torch.stack(log_lik_terms)
        return torch.logsumexp(log_liks, dim=0) - math.log(eta_samples.shape[0])

    def fit_empirical_bayes(
        self,
        *,
        X: Tensor,
        y: Tensor,
        eta_samples: Tensor,
        obs_noise_var: float,
        eta_cov_samples: Optional[Tensor] = None,
        n_restarts: int = 4,
        adam_steps: int = 200,
        lbfgs_steps: int = 40,
        seed: Optional[int] = None,
    ) -> "KOHDiscrepancy":
        """
        通过 theta-prior-integrated marginal likelihood 估计全局 psi_hat。

        X: field/observation locations, [n_obs, dim_x]
        y: physical observations, [n_obs] or [n_obs, 1]
        eta_samples: emulator predictions at prior theta samples, [n_theta, n_obs]
        """
        if seed is not None:
            torch.manual_seed(seed)
        if n_restarts <= 0:
            raise ValueError("n_restarts must be positive")

        X = self._points(X)
        y = as_column(y, dtype=self.dtype, device=self.device)
        eta_samples = self._eta_samples(eta_samples, X.shape[0])
        if eta_cov_samples is not None:
            eta_cov_samples = torch.as_tensor(eta_cov_samples, dtype=self.dtype, device=self.device)
            if eta_cov_samples.ndim != 3 or eta_cov_samples.shape != (
                eta_samples.shape[0],
                X.shape[0],
                X.shape[0],
            ):
                raise ValueError("eta_cov_samples must have shape [n_theta, n_obs, n_obs]")
        self.obs_noise_var = float(obs_noise_var)

        init_lengthscale, init_outputscale, init_mean = self._initial_hyperparameters(X, y)

        best_log_marginal_likelihood: Optional[float] = None
        best_state: Optional[dict[str, Tensor]] = None

        for restart in range(int(n_restarts)):
            if restart == 0:
                log_lengthscale_init = torch.log(init_lengthscale)
                log_outputscale_init = torch.log(init_outputscale.unsqueeze(0))
                mean_init = init_mean.clone()
            else:
                log_lengthscale_init = torch.log(init_lengthscale) + 0.5 * torch.randn_like(init_lengthscale)
                log_outputscale_init = torch.log(init_outputscale.unsqueeze(0)) + 0.5 * torch.randn(
                    1,
                    dtype=self.dtype,
                    device=self.device,
                )
                mean_init = init_mean + 0.2 * torch.randn((), dtype=self.dtype, device=self.device)

            log_lengthscale = torch.nn.Parameter(log_lengthscale_init.clone())
            log_outputscale = torch.nn.Parameter(log_outputscale_init.clone())
            parameters: list[torch.nn.Parameter] = [log_lengthscale, log_outputscale]

            if self.config.mean_type == "constant":
                mean_constant = torch.nn.Parameter(mean_init.reshape(()))
                parameters.append(mean_constant)
            else:
                mean_constant = torch.tensor(0.0, dtype=self.dtype, device=self.device)

            optimizer = torch.optim.Adam(parameters, lr=0.05)
            for _ in range(int(adam_steps)):
                optimizer.zero_grad()
                objective = -self._integrated_log_marginal_likelihood(
                    X=X,
                    y=y,
                    eta_samples=eta_samples,
                    eta_cov_samples=eta_cov_samples,
                    obs_noise_var=obs_noise_var,
                    lengthscale=torch.exp(log_lengthscale),
                    outputscale=torch.exp(log_outputscale[0]),
                    mean_constant=mean_constant,
                )
                objective.backward()
                optimizer.step()

            try:
                optimizer_lbfgs = torch.optim.LBFGS(
                    parameters,
                    lr=0.5,
                    max_iter=int(lbfgs_steps),
                    line_search_fn="strong_wolfe",
                )

                def closure() -> Tensor:
                    optimizer_lbfgs.zero_grad()
                    objective_inner = -self._integrated_log_marginal_likelihood(
                        X=X,
                        y=y,
                        eta_samples=eta_samples,
                        eta_cov_samples=eta_cov_samples,
                        obs_noise_var=obs_noise_var,
                        lengthscale=torch.exp(log_lengthscale),
                        outputscale=torch.exp(log_outputscale[0]),
                        mean_constant=mean_constant,
                    )
                    objective_inner.backward()
                    return objective_inner

                optimizer_lbfgs.step(closure)
            except Exception:
                # 与旧版保持一致：LBFGS 失败时保留 Adam 结果。
                pass

            final_log_marginal_likelihood = self._integrated_log_marginal_likelihood(
                X=X,
                y=y,
                eta_samples=eta_samples,
                eta_cov_samples=eta_cov_samples,
                obs_noise_var=obs_noise_var,
                lengthscale=torch.exp(log_lengthscale.detach()),
                outputscale=torch.exp(log_outputscale.detach()[0]),
                mean_constant=mean_constant.detach() if self.config.mean_type == "constant" else mean_constant,
            )

            if (
                best_log_marginal_likelihood is None
                or final_log_marginal_likelihood.item() > best_log_marginal_likelihood
            ):
                best_log_marginal_likelihood = final_log_marginal_likelihood.item()
                best_state = {
                    "lengthscale": torch.exp(log_lengthscale.detach()).clone(),
                    "outputscale": torch.exp(log_outputscale.detach()[0]).clone(),
                    "mean_constant": (
                        mean_constant.detach().clone()
                        if self.config.mean_type == "constant"
                        else torch.tensor(0.0, dtype=self.dtype, device=self.device)
                    ),
                }

        if best_state is None or best_log_marginal_likelihood is None:
            raise RuntimeError("failed to estimate discrepancy hyperparameters")

        self.set_hyperparameters(
            lengthscale=best_state["lengthscale"],
            outputscale=best_state["outputscale"],
            mean_constant=float(best_state["mean_constant"].item()),
        )
        self.integrated_log_marginal_likelihood = float(best_log_marginal_likelihood)
        self.train_covariance = self.covariance(X)
        self.observation_covariance_matrix = self.train_covariance + self.obs_noise_var * torch.eye(
            X.shape[0],
            dtype=self.dtype,
            device=self.device,
        )
        self.observation_cholesky = self._stable_cholesky(self.observation_covariance_matrix)
        self.observation_logdet = 2.0 * torch.sum(torch.log(torch.diagonal(self.observation_cholesky)))
        self.fit_diagnostics = {
            "n_theta_samples": int(eta_samples.shape[0]),
            "n_restarts": int(n_restarts),
            "integrated_log_marginal_likelihood": float(best_log_marginal_likelihood),
        }
        self.is_fitted = True
        return self

    def log_marginal_likelihood(self, X: Tensor, residual: Tensor, noise_var: float | Tensor) -> Tensor:
        """固定 theta residual 下的普通 GP 对数边际似然。"""
        X = self._points(X)
        residual = as_column(residual, dtype=self.dtype, device=self.device) - self.mean(X)
        return log_marginal_gaussian(
            residual,
            self.observation_covariance(X, noise_var),
            jitter=self.config.noise_constraint,
        )

    def conditional_posterior(
        self,
        X_train: Tensor,
        residual_train: Tensor,
        X_new: Tensor,
        noise_var: float | Tensor,
    ) -> ConditionalGaussian:
        """给定训练残差，计算 discrepancy 条件后验。"""
        X_train = self._points(X_train)
        X_new = self._points(X_new)
        residual_train = as_column(residual_train, dtype=self.dtype, device=self.device)
        K_y = self.observation_covariance(X_train, noise_var)
        K_cross = self.covariance(X_new, X_train)
        K_new = self.covariance(X_new)
        centered_residual = residual_train - self.mean(X_train)
        chol = self._stable_cholesky(K_y)
        alpha = torch.cholesky_solve(centered_residual, chol)
        mean = self.mean(X_new) + K_cross @ alpha
        covariance = K_new - K_cross @ torch.cholesky_solve(K_cross.T, chol)
        return ConditionalGaussian(mean=mean, covariance=symmetrize(covariance))

    def predict(
        self,
        X_train: Tensor,
        residual_train: Tensor,
        X_new: Tensor,
        noise_var: float | Tensor,
    ) -> tuple[Tensor, Tensor]:
        """返回 discrepancy 条件后验均值和标准差。"""
        posterior = self.conditional_posterior(X_train, residual_train, X_new, noise_var)
        return posterior.mean, posterior.std

    def predict_batch(
        self,
        X_train: Tensor,
        residual_train_batch: Tensor,
        X_new: Tensor,
        noise_var: float | Tensor,
    ) -> tuple[Tensor, Tensor]:
        """
        Batched version of ``predict``.

        ``residual_train_batch`` has shape ``[batch, n_train]`` or
        ``[batch, n_train, 1]``. The covariance and Cholesky factor are shared
        across the batch, so this is algebraically identical to looping over
        posterior theta samples.
        """
        X_train = self._points(X_train)
        X_new = self._points(X_new)
        residuals = torch.as_tensor(residual_train_batch, dtype=self.dtype, device=self.device)
        if residuals.ndim == 3 and residuals.shape[-1] == 1:
            residuals = residuals[..., 0]
        if residuals.ndim == 1:
            residuals = residuals.reshape(1, -1)
        if residuals.ndim != 2 or residuals.shape[1] != X_train.shape[0]:
            raise ValueError("residual_train_batch must have shape [batch, n_train]")

        K_y = self.observation_covariance(X_train, noise_var)
        K_cross = self.covariance(X_new, X_train)
        K_new = self.covariance(X_new)
        mean_train = self.mean(X_train)[:, 0]
        mean_new = self.mean(X_new)[:, 0]
        centered = residuals - mean_train.reshape(1, -1)
        chol = self._stable_cholesky(K_y)
        alpha = torch.cholesky_solve(centered.T, chol)
        mean = mean_new.reshape(1, -1) + (K_cross @ alpha).T
        covariance = K_new - K_cross @ torch.cholesky_solve(K_cross.T, chol)
        variance = torch.clamp(torch.diagonal(symmetrize(covariance)), min=0.0)
        return mean, variance.reshape(1, -1).expand(residuals.shape[0], -1)

    def get_train_covariance(self) -> Tensor:
        self._check_fitted()
        if self.train_covariance is None:
            raise RuntimeError("该 covariance 只在 fit_empirical_bayes 后缓存")
        return self.train_covariance.clone()

    def get_observation_covariance(self) -> Tensor:
        self._check_fitted()
        if self.observation_covariance_matrix is None:
            raise RuntimeError("该 covariance 只在 fit_empirical_bayes 后缓存")
        return self.observation_covariance_matrix.clone()

    def hyperparameters(self) -> dict[str, Tensor | float | str | int]:
        """返回 fitted discrepancy 超参数。"""
        self._check_fitted()
        result: dict[str, Tensor | float | str | int] = {
            "model": "KOH",
            "kernel": self.config.kernel,
            "lengthscale": self.lengthscale.detach().clone(),
            "outputscale": self.outputscale.detach().clone(),
            "mean_type": self.config.mean_type,
            "mean_constant": float(self.mean_constant.item()),
            "obs_noise_var": float(self.obs_noise_var) if self.obs_noise_var is not None else float("nan"),
        }
        if self.integrated_log_marginal_likelihood is not None:
            result["integrated_log_marginal_likelihood"] = float(self.integrated_log_marginal_likelihood)
        result.update(self.fit_diagnostics)
        return result
