"""
------------------------------------------------------------------------------------------------------------------------
T-MCMC 主算法实现 (PyTorch 版本)

过渡马尔可夫链蒙特卡洛是一种序贯蒙特卡洛方法，通过引入退火参数 φ ∈ [0, 1] 来实现从先验到后验的平滑过渡：
- φ = 0: 采样自先验分布
- φ = 1: 采样自后验分布
- 0 < φ < 1: 中间过渡分布
参考文献:
'J. Ching and Y.-C. Chen. Transitional Markov Chain Monte Carlo Method for Bayesian
Model Updating, Model Class Selection, and Model Averaging. Journal of Engineering
Mechanics, 133(7):816-832, 2007'
------------------------------------------------------------------------------------------------------------------------
"""
import math

import torch
from typing import Callable, Tuple, Dict, Optional, Any, List, Literal


# ========================================================================================================
# T-MCMC 内部计算函数
# ========================================================================================================

def _calculate_plausible_weights(log_likelihood: torch.Tensor, delta: float) -> torch.Tensor:
    """
    计算可信权重

    基于似然值和退火参数增量计算粒子权重：
    w_i ∝ exp(Δφ * log L_i)

    参数:
    ----------
    log_likelihood : torch.Tensor, shape (n_samples, 1)
        当前样本的对数似然值
    delta : float
        退火参数增量 (φ_new - φ_old)

    返回:
    ----------
    weights : torch.Tensor, shape (n_samples, 1)
        归一化的权重
    """
    n_samples = log_likelihood.shape[0]

    # 数值稳定性：减去最大值
    log_weights = delta * (log_likelihood - log_likelihood.max())
    weights = torch.exp(log_weights).reshape(n_samples, 1)

    # 归一化
    weights = weights / torch.sum(weights)

    return weights


def _calculate_next_annealing_parameter(log_likelihood: torch.Tensor,
                                        current_phi: float,
                                        target_cov: float = 1.0) -> float:
    """
    使用二分法计算下一个退火参数

    通过二分法搜索使得权重的变异系数 (COV) 达到目标值的退火参数。
    变异系数定义为: COV = std(weights) / mean(weights)

    参数:
    ----------
    log_likelihood : torch.Tensor, shape (n_samples, 1)
        对数似然值
    current_phi : float
        当前退火参数
    target_cov : float, default=1.0
        目标变异系数

    返回:
    ----------
    next_phi : float
        下一个退火参数
    """
    phi_min = current_phi
    phi_max = 2.0  # 给二分法更大的搜索空间，最终会被限制在 1.0

    next_phi = current_phi

    while phi_max - phi_min > 1e-8:
        # 二分法中点
        next_phi = 0.5 * (phi_min + phi_max)
        delta = next_phi - current_phi

        # 计算权重
        weights = _calculate_plausible_weights(log_likelihood, delta)

        # 计算变异系数
        cov = torch.std(weights) / torch.mean(weights)

        # 调整搜索区间
        if cov > target_cov:
            phi_max = next_phi
        else:
            phi_min = next_phi

    # 确保不超过 1.0
    return min(next_phi, 1.0)


def _multinomial_resample_indices(weights: torch.Tensor, n_samples: int) -> torch.Tensor:
    weights_flat = weights.flatten()
    return torch.multinomial(weights_flat, n_samples, replacement=True)


def _systematic_resample_indices(weights: torch.Tensor, n_samples: int) -> torch.Tensor:
    weights_flat = weights.flatten()
    weights_flat = weights_flat / torch.clamp(torch.sum(weights_flat), min=torch.finfo(weights_flat.dtype).tiny)
    cumulative = torch.cumsum(weights_flat, dim=0)
    cumulative[-1] = 1.0
    start = torch.rand((), device=weights.device, dtype=weights.dtype) / float(n_samples)
    positions = start + torch.arange(n_samples, device=weights.device, dtype=weights.dtype) / float(n_samples)
    return torch.searchsorted(cumulative, positions, right=False)


def _stratified_resample_indices(weights: torch.Tensor, n_samples: int) -> torch.Tensor:
    weights_flat = weights.flatten()
    weights_flat = weights_flat / torch.clamp(torch.sum(weights_flat), min=torch.finfo(weights_flat.dtype).tiny)
    cumulative = torch.cumsum(weights_flat, dim=0)
    cumulative[-1] = 1.0
    positions = (
        torch.arange(n_samples, device=weights.device, dtype=weights.dtype)
        + torch.rand(n_samples, device=weights.device, dtype=weights.dtype)
    ) / float(n_samples)
    return torch.searchsorted(cumulative, positions, right=False)


def _resample_particles(samples: torch.Tensor,
                        weights: torch.Tensor,
                        n_samples: int,
                        method: Literal["systematic", "stratified", "multinomial"] = "systematic") -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    基于权重的多项式重采样

    使用多项式分布对粒子进行重采样，避免粒子退化。

    参数:
    ----------
    samples : torch.Tensor, shape (n_samples, n_dim)
        当前样本
    weights : torch.Tensor, shape (n_samples, 1)
        归一化权重
    n_samples : int
        重采样数量

    返回:
    ----------
    resampled_samples : torch.Tensor, shape (n_samples, n_dim)
        重采样后的样本
    resampled_weights : torch.Tensor, shape (n_samples, 1)
        重采样后的权重
    """
    weights_flat = weights.flatten()

    # 多项式重采样
    if method == "systematic":
        indices = _systematic_resample_indices(weights, n_samples)
    elif method == "stratified":
        indices = _stratified_resample_indices(weights, n_samples)
    elif method == "multinomial":
        indices = _multinomial_resample_indices(weights, n_samples)
    else:
        raise ValueError("resampling method must be 'systematic', 'stratified', or 'multinomial'")

    resampled_samples = samples[indices]
    resampled_weights = torch.ones(n_samples, device=weights.device,
                                   dtype=weights.dtype) / n_samples

    return resampled_samples, resampled_weights, indices


def _calculate_weighted_covariance(samples: torch.Tensor,
                                   weights: torch.Tensor,
                                   beta: float) -> torch.Tensor:
    """
    计算加权协方差矩阵

    计算样本的加权协方差矩阵，并乘以缩放因子 β²。
    用于构造 Metropolis-Hastings 算法的提议分布。

    参数:
    ----------
    samples : torch.Tensor, shape (n_samples, n_dim)
        样本
    weights : torch.Tensor, shape (n_samples, 1)
        权重
    beta : float
        提议分布缩放因子

    返回:
    ----------
    covariance : torch.Tensor, shape (n_dim, n_dim)
        加权协方差矩阵
    """
    weights_flat = weights.flatten()
    n_samples, n_dim = samples.shape

    # 计算加权均值
    weighted_mean = torch.sum(weights_flat.unsqueeze(1) * samples, dim=0)

    # 中心化样本
    centered = samples - weighted_mean

    # 计算加权协方差
    # cov = sum(w_i * (x_i - mean) * (x_i - mean)^T)
    weighted_centered = weights_flat.unsqueeze(1) * centered
    covariance = torch.mm(weighted_centered.T, centered)

    # 应用缩放因子
    covariance = (beta ** 2) * covariance

    # 确保正定性：添加小的对角项
    covariance = covariance + torch.eye(n_dim, device=samples.device, dtype=samples.dtype) * 1e-8

    return covariance


def _calculate_effective_sample_size(weights: torch.Tensor) -> float:
    """
    计算有效样本大小 (ESS)

    ESS 衡量重采样后样本的有效性：
    ESS = 1 / Σ(w_i²)

    参数:
    ----------
    weights : torch.Tensor, shape (n_samples, 1)
        归一化权重

    返回:
    ----------
    ess : float
        有效样本大小
    """
    return (1.0 / torch.sum(weights ** 2)).item()


def _normalize_weights(weights: torch.Tensor) -> torch.Tensor:
    weights_flat = weights.flatten()
    tiny = torch.finfo(weights_flat.dtype).tiny
    weights_flat = torch.where(torch.isfinite(weights_flat), weights_flat, torch.zeros_like(weights_flat))
    weights_flat = torch.clamp(weights_flat, min=0.0)
    total = torch.sum(weights_flat)
    if (not torch.isfinite(total)) or float(total.detach().cpu().item()) <= tiny:
        return torch.full_like(weights_flat, 1.0 / max(int(weights_flat.numel()), 1))
    return weights_flat / total


def _safe_cholesky(matrix: torch.Tensor, jitter: float = 1e-8, max_tries: int = 6) -> torch.Tensor:
    n_dim = matrix.shape[-1]
    eye = torch.eye(n_dim, device=matrix.device, dtype=matrix.dtype)
    sym = 0.5 * (matrix + matrix.transpose(-1, -2))
    last_error = None
    for idx in range(max_tries):
        try:
            return torch.linalg.cholesky(sym + eye * (jitter * (10.0 ** idx)))
        except RuntimeError as exc:
            last_error = exc
    floor = torch.as_tensor(jitter * (10.0 ** max_tries), dtype=matrix.dtype, device=matrix.device)
    try:
        eigvals, eigvecs = torch.linalg.eigh(sym)
    except RuntimeError:
        diag = torch.clamp(torch.diagonal(sym), min=floor)
        return torch.diag(torch.sqrt(diag + floor))
    clipped = torch.clamp(eigvals, min=floor)
    repaired = (eigvecs * clipped.unsqueeze(-2)) @ eigvecs.transpose(-1, -2)
    try:
        return torch.linalg.cholesky(repaired + eye * jitter)
    except RuntimeError:
        if last_error is not None:
            raise last_error
        raise


def _safe_batched_cholesky(matrices: torch.Tensor, jitter: float = 1e-8, max_tries: int = 6) -> torch.Tensor:
    return torch.stack([_safe_cholesky(matrix, jitter=jitter, max_tries=max_tries) for matrix in matrices], dim=0)


def _weighted_mean_cov(samples: torch.Tensor, weights: torch.Tensor, jitter: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
    weights_flat = _normalize_weights(weights)
    mean = torch.sum(weights_flat.unsqueeze(1) * samples, dim=0)
    centered = samples - mean
    cov = centered.transpose(0, 1) @ (weights_flat.unsqueeze(1) * centered)
    n_dim = samples.shape[1]
    eye = torch.eye(n_dim, device=samples.device, dtype=samples.dtype)
    cov = 0.5 * (cov + cov.T) + eye * jitter
    return mean, cov


def _weighted_standardize(
    samples: torch.Tensor,
    weights: torch.Tensor,
    jitter: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mean, cov = _weighted_mean_cov(samples, weights, jitter=jitter)
    chol = _safe_cholesky(cov, jitter=jitter)
    centered = samples - mean
    whitened = torch.linalg.solve_triangular(chol, centered.T, upper=False).T
    return whitened, mean, chol, cov


def _unwhiten(whitened: torch.Tensor, mean: torch.Tensor, chol: torch.Tensor) -> torch.Tensor:
    return whitened @ chol.T + mean


class _StudentTMixtureProposal:
    """Stage-fixed Student-t mixture proposal in whitened coordinates."""

    def __init__(
        self,
        *,
        means: torch.Tensor,
        covariances: torch.Tensor,
        weights: torch.Tensor,
        df: float,
        center: torch.Tensor,
        scale_chol: torch.Tensor,
        fallback_mean: torch.Tensor,
        fallback_cov: torch.Tensor,
        defensive_weight: float,
        local_scale: float,
        jitter: float,
    ) -> None:
        self.means = means
        self.covariances = covariances
        self.weights = weights / torch.clamp(torch.sum(weights), min=torch.finfo(weights.dtype).tiny)
        self.df = float(df)
        self.center = center
        self.scale_chol = scale_chol
        self.fallback_mean = fallback_mean
        self.fallback_cov = fallback_cov
        self.defensive_weight = float(defensive_weight)
        self.local_scale = float(local_scale)
        self.jitter = float(jitter)
        self.device = means.device
        self.dtype = means.dtype
        self.n_components = int(means.shape[0])
        self.n_dim = int(means.shape[1])

        eye = torch.eye(self.n_dim, device=self.device, dtype=self.dtype)
        covs = 0.5 * (covariances + covariances.transpose(-1, -2)) + eye.unsqueeze(0) * self.jitter
        self.chols = _safe_batched_cholesky(covs, jitter=self.jitter)
        fallback_cov = 0.5 * (fallback_cov + fallback_cov.T) + eye * self.jitter
        self.fallback_chol = _safe_cholesky(fallback_cov, jitter=self.jitter)
        self._log_weights = torch.log(torch.clamp(self.weights, min=torch.finfo(self.dtype).tiny))

    def _to_whitened(self, samples: torch.Tensor) -> torch.Tensor:
        centered = samples - self.center
        return torch.linalg.solve_triangular(self.scale_chol, centered.T, upper=False).T

    def _from_whitened(self, samples_white: torch.Tensor) -> torch.Tensor:
        return _unwhiten(samples_white, self.center, self.scale_chol)

    def _student_t_logpdf_components(
        self,
        samples_white: torch.Tensor,
        means: torch.Tensor,
        chols: torch.Tensor,
    ) -> torch.Tensor:
        diff = samples_white.unsqueeze(1) - means.unsqueeze(0)
        flat_diff = diff.reshape(-1, self.n_dim)
        repeated_chols = chols.unsqueeze(0).expand(samples_white.shape[0], -1, -1, -1).reshape(-1, self.n_dim, self.n_dim)
        solved = torch.linalg.solve_triangular(repeated_chols, flat_diff.unsqueeze(-1), upper=False).squeeze(-1)
        solved = solved.reshape(samples_white.shape[0], -1, self.n_dim)
        maha = torch.sum(solved * solved, dim=-1)
        logdet = 2.0 * torch.sum(torch.log(torch.diagonal(chols, dim1=-2, dim2=-1)), dim=-1)
        df_tensor = torch.as_tensor(self.df, dtype=self.dtype, device=self.device)
        dim_tensor = torch.as_tensor(float(self.n_dim), dtype=self.dtype, device=self.device)
        normalizer = (
            torch.lgamma(0.5 * (df_tensor + dim_tensor))
            - torch.lgamma(0.5 * df_tensor)
            - 0.5 * dim_tensor * torch.log(df_tensor * torch.as_tensor(math.pi, dtype=self.dtype, device=self.device))
        )
        return normalizer - 0.5 * logdet.unsqueeze(0) - 0.5 * (df_tensor + dim_tensor) * torch.log1p(maha / df_tensor)

    def log_prob(self, samples: torch.Tensor) -> torch.Tensor:
        samples_white = self._to_whitened(samples)
        component_log = self._student_t_logpdf_components(samples_white, self.means, self.chols) + self._log_weights.unsqueeze(0)
        main_log = torch.logsumexp(component_log, dim=1)
        if self.defensive_weight <= 0.0:
            return main_log.reshape(-1, 1)

        fallback_log = self._student_t_logpdf_components(
            samples_white,
            self.fallback_mean.reshape(1, -1),
            self.fallback_chol.reshape(1, self.n_dim, self.n_dim),
        ).reshape(-1)
        eps = torch.as_tensor(self.defensive_weight, dtype=self.dtype, device=self.device)
        mixture_log = torch.logaddexp(torch.log1p(-eps) + main_log, torch.log(eps) + fallback_log)
        return mixture_log.reshape(-1, 1)

    def sample_independent(self, n_samples: int) -> torch.Tensor:
        use_fallback = torch.rand(n_samples, device=self.device, dtype=self.dtype) < self.defensive_weight
        component_indices = torch.multinomial(self.weights, n_samples, replacement=True)
        loc = self.means.index_select(0, component_indices)
        chol = self.chols.index_select(0, component_indices)
        if torch.any(use_fallback):
            loc = loc.clone()
            chol = chol.clone()
            loc[use_fallback] = self.fallback_mean
            chol[use_fallback] = self.fallback_chol
        eps = torch.randn(n_samples, self.n_dim, device=self.device, dtype=self.dtype)
        gamma = torch.distributions.Gamma(
            torch.as_tensor(self.df / 2.0, dtype=self.dtype, device=self.device),
            torch.as_tensor(self.df / 2.0, dtype=self.dtype, device=self.device),
        ).sample((n_samples,)).to(device=self.device, dtype=self.dtype)
        draws_white = loc + torch.bmm(chol, eps.unsqueeze(-1)).squeeze(-1) / torch.sqrt(gamma).unsqueeze(1)
        return self._from_whitened(draws_white)

    def sample_random_walk(self, current_samples: torch.Tensor) -> torch.Tensor:
        n_samples = current_samples.shape[0]
        component_indices = torch.multinomial(self.weights, n_samples, replacement=True)
        chol = self.chols.index_select(0, component_indices) * self.local_scale
        eps = torch.randn(n_samples, self.n_dim, device=self.device, dtype=self.dtype)
        gamma = torch.distributions.Gamma(
            torch.as_tensor(self.df / 2.0, dtype=self.dtype, device=self.device),
            torch.as_tensor(self.df / 2.0, dtype=self.dtype, device=self.device),
        ).sample((n_samples,)).to(device=self.device, dtype=self.dtype)
        step_white = torch.bmm(chol, eps.unsqueeze(-1)).squeeze(-1) / torch.sqrt(gamma).unsqueeze(1)
        current_white = self._to_whitened(current_samples)
        return self._from_whitened(current_white + step_white)


def _fit_sparse_student_t_mixture(
    samples: torch.Tensor,
    weights: torch.Tensor,
    *,
    max_components: Optional[int],
    dirichlet_concentration: float,
    em_steps: int,
    min_component_ess: Optional[float],
    covariance_shrinkage: float,
    df: float,
    defensive_weight: float,
    local_scale: float,
    jitter: float,
) -> Tuple[_StudentTMixtureProposal, Dict[str, Any]]:
    n_samples, n_dim = samples.shape
    weights_flat = _normalize_weights(weights)
    samples_white, center, scale_chol, _ = _weighted_standardize(samples, weights_flat, jitter=jitter)
    fallback_mean = torch.zeros(n_dim, device=samples.device, dtype=samples.dtype)
    fallback_cov = torch.eye(n_dim, device=samples.device, dtype=samples.dtype)

    if max_components is None or int(max_components) <= 0:
        max_components = min(32, max(1, int(math.sqrt(max(n_samples, 1)))))
    k_max = int(max(1, min(int(max_components), n_samples)))
    if n_samples < max(2 * n_dim + 4, 16):
        k_max = 1

    if min_component_ess is None:
        min_component_ess = float(n_dim + 2)
    min_component_ess = max(float(min_component_ess), 1.0)

    try:
        init_indices = torch.multinomial(weights_flat, k_max, replacement=False)
    except RuntimeError:
        init_indices = torch.multinomial(weights_flat, k_max, replacement=True)
    means = samples_white.index_select(0, init_indices).clone()
    global_cov = torch.eye(n_dim, device=samples.device, dtype=samples.dtype)
    covariances = global_cov.unsqueeze(0).repeat(k_max, 1, 1)
    pi = torch.ones(k_max, device=samples.device, dtype=samples.dtype) / float(k_max)

    alpha = float(dirichlet_concentration) / float(k_max)
    alpha_tensor = torch.as_tensor(alpha, dtype=samples.dtype, device=samples.device)
    df_tensor = torch.as_tensor(max(float(df), 2.1), dtype=samples.dtype, device=samples.device)
    eye = torch.eye(n_dim, device=samples.device, dtype=samples.dtype)
    tiny = torch.finfo(samples.dtype).tiny
    sample_count_scale = float(1.0 / torch.sum(weights_flat * weights_flat).detach().cpu().item())

    for _ in range(max(1, int(em_steps))):
        chols = _safe_batched_cholesky(
            0.5 * (covariances + covariances.transpose(-1, -2)) + eye.unsqueeze(0) * jitter,
            jitter=jitter,
        )
        temp_proposal = _StudentTMixtureProposal(
            means=means,
            covariances=covariances,
            weights=pi,
            df=float(df_tensor.item()),
            center=center,
            scale_chol=scale_chol,
            fallback_mean=fallback_mean,
            fallback_cov=fallback_cov,
            defensive_weight=0.0,
            local_scale=local_scale,
            jitter=jitter,
        )
        log_comp = temp_proposal._student_t_logpdf_components(samples_white, means, chols)
        log_resp = log_comp + torch.log(torch.clamp(pi, min=tiny)).unsqueeze(0)
        log_resp = log_resp - torch.logsumexp(log_resp, dim=1, keepdim=True)
        resp = torch.exp(log_resp) * weights_flat.unsqueeze(1)
        n_k = torch.sum(resp, dim=0)
        n_k_count = n_k * sample_count_scale

        shrink_counts = torch.clamp(n_k_count + alpha_tensor - 1.0, min=0.0)
        if torch.sum(shrink_counts) <= tiny:
            shrink_counts = torch.clamp(n_k_count + alpha_tensor, min=tiny)
        pi = shrink_counts / torch.clamp(torch.sum(shrink_counts), min=tiny)

        active = n_k > tiny
        means_new = means.clone()
        cov_new = covariances.clone()
        for k in range(k_max):
            if bool(active[k]):
                rk = resp[:, k]
                denom = torch.clamp(n_k[k], min=tiny)
                mk = torch.sum(rk.unsqueeze(1) * samples_white, dim=0) / denom
                diff = samples_white - mk
                cov_k = diff.T @ (rk.unsqueeze(1) * diff) / denom
                cov_k = (1.0 - float(covariance_shrinkage)) * cov_k + float(covariance_shrinkage) * global_cov
                means_new[k] = mk
                cov_new[k] = 0.5 * (cov_k + cov_k.T) + eye * jitter
        means = means_new
        covariances = cov_new

    keep = pi * sample_count_scale >= min_component_ess
    if int(torch.sum(keep).item()) == 0:
        keep[torch.argmax(pi)] = True
    means = means[keep]
    covariances = covariances[keep]
    pi = pi[keep]
    pi = pi / torch.clamp(torch.sum(pi), min=tiny)

    proposal = _StudentTMixtureProposal(
        means=means,
        covariances=covariances,
        weights=pi,
        df=float(df_tensor.item()),
        center=center,
        scale_chol=scale_chol,
        fallback_mean=fallback_mean,
        fallback_cov=fallback_cov,
        defensive_weight=float(defensive_weight),
        local_scale=float(local_scale),
        jitter=float(jitter),
    )
    diagnostics = {
        "proposal_type": "hybrid_mixture",
        "mixture_components": int(means.shape[0]),
        "mixture_k_max": int(k_max),
        "mixture_min_weight": float(torch.min(pi).detach().cpu().item()),
        "mixture_max_weight": float(torch.max(pi).detach().cpu().item()),
        "mixture_entropy": float((-(pi * torch.log(torch.clamp(pi, min=tiny))).sum()).detach().cpu().item()),
        "mixture_particle_ess": float(sample_count_scale),
        "mixture_defensive_weight": float(defensive_weight),
        "mixture_local_scale": float(local_scale),
        "mixture_df": float(df_tensor.item()),
    }
    return proposal, diagnostics


def _adaptive_beta(acceptance_rate: float) -> float:
    """
    基于接受率自适应调整 beta

    根据 MH 算法的接受率动态调整提议分布的缩放因子。
    公式: β = 1/9 + (8/9) * acceptance_rate

    参数:
    ----------
    acceptance_rate : float
        Metropolis-Hastings 接受率

    返回:
    ----------
    beta : float
        新的缩放因子
    """
    return 1.0 / 9.0 + (8.0 / 9.0) * acceptance_rate


def _metropolis_hastings_step(current_samples: torch.Tensor,
                              log_likelihood_func: Callable,
                              log_prior_func: Callable,
                              phi: float,
                              covariance: torch.Tensor,
                              n_steps: int,
                              device: torch.device) -> Tuple[torch.Tensor, float, torch.Tensor]:
    """
    Metropolis-Hastings 扰动步骤

    对每个粒子执行 MH 采样以增加样本多样性。

    参数:
    ----------
    current_samples : torch.Tensor, shape (n_samples, n_dim)
        当前样本位置
    log_likelihood_func : callable
        对数似然函数
    log_prior_func : callable
        对数先验函数
    phi : float
        当前退火参数
    covariance : torch.Tensor, shape (n_dim, n_dim)
        提议分布协方差矩阵
    n_steps : int
        MH 步数
    device : torch.device
        计算设备

    返回:
    ----------
    samples : torch.Tensor, shape (n_samples, n_dim)
        扰动后的样本
    acceptance_rate : float
        接受率
    log_posterior_current : torch.Tensor
        当前对数后验值
    """
    n_samples, n_dim = current_samples.shape

    # 计算当前样本的对数后验
    log_likelihood_current = log_likelihood_func(current_samples)
    log_prior_current = log_prior_func(current_samples)
    log_posterior_current = log_prior_current + phi * log_likelihood_current

    # 创建多元正态分布用于提议
    _dtype = covariance.dtype
    try:
        proposal_dist = torch.distributions.MultivariateNormal(
            loc=torch.zeros(n_dim, device=device, dtype=_dtype),
            covariance_matrix=covariance
        )
    except RuntimeError:
        # 如果协方差矩阵不正定，添加更大的对角项
        covariance = covariance + torch.eye(n_dim, device=device, dtype=_dtype) * 1e-6
        proposal_dist = torch.distributions.MultivariateNormal(
            loc=torch.zeros(n_dim, device=device, dtype=_dtype),
            covariance_matrix=covariance
        )

    # 接受计数
    n_accepts = 0
    samples = current_samples.clone()

    for step in range(n_steps):
        # 生成提议：当前位置 + 随机扰动
        perturbations = proposal_dist.sample((n_samples,))
        proposals = samples + perturbations

        # 计算提议的对数后验
        log_likelihood_proposal = log_likelihood_func(proposals)
        log_prior_proposal = log_prior_func(proposals)
        log_posterior_proposal = log_prior_proposal + phi * log_likelihood_proposal

        # 计算接受概率（对数空间）
        log_alpha = log_posterior_proposal - log_posterior_current

        # 接受/拒绝
        log_u = torch.log(torch.rand(n_samples, 1, device=device, dtype=_dtype))
        accept_mask = (log_alpha > log_u).flatten()

        # 更新接受的样本
        samples[accept_mask] = proposals[accept_mask]
        log_posterior_current[accept_mask] = log_posterior_proposal[accept_mask]

        n_accepts += accept_mask.sum().item()

    acceptance_rate = n_accepts / (n_steps * n_samples)
    return samples, acceptance_rate, log_posterior_current


def _hybrid_mixture_metropolis_hastings_step(
    current_samples: torch.Tensor,
    log_likelihood_func: Callable,
    log_prior_func: Callable,
    phi: float,
    proposal: _StudentTMixtureProposal,
    n_steps: int,
    device: torch.device,
    independent_probability: float,
) -> Tuple[torch.Tensor, float, torch.Tensor, Dict[str, float]]:
    n_samples, _ = current_samples.shape
    _dtype = current_samples.dtype

    log_likelihood_current = log_likelihood_func(current_samples)
    log_prior_current = log_prior_func(current_samples)
    log_posterior_current = log_prior_current + phi * log_likelihood_current
    log_q_current = proposal.log_prob(current_samples)

    samples = current_samples.clone()
    n_accepts = 0
    n_independent = 0
    n_independent_accepts = 0
    n_local = 0
    n_local_accepts = 0
    p_ind = min(max(float(independent_probability), 0.0), 1.0)

    for _ in range(n_steps):
        if torch.rand((), device=device, dtype=_dtype).item() < p_ind:
            proposals = proposal.sample_independent(n_samples)
            log_likelihood_proposal = log_likelihood_func(proposals)
            log_prior_proposal = log_prior_func(proposals)
            log_posterior_proposal = log_prior_proposal + phi * log_likelihood_proposal
            log_q_proposal = proposal.log_prob(proposals)
            log_alpha = log_posterior_proposal - log_posterior_current + log_q_current - log_q_proposal
            n_independent += n_samples
            is_independent = True
        else:
            proposals = proposal.sample_random_walk(samples)
            log_likelihood_proposal = log_likelihood_func(proposals)
            log_prior_proposal = log_prior_func(proposals)
            log_posterior_proposal = log_prior_proposal + phi * log_likelihood_proposal
            log_q_proposal = proposal.log_prob(proposals)
            log_alpha = log_posterior_proposal - log_posterior_current
            n_local += n_samples
            is_independent = False

        log_u = torch.log(torch.rand(n_samples, 1, device=device, dtype=_dtype))
        accept_mask = (log_alpha > log_u).flatten()
        accepted = int(accept_mask.sum().item())
        samples[accept_mask] = proposals[accept_mask]
        log_posterior_current[accept_mask] = log_posterior_proposal[accept_mask]
        log_q_current[accept_mask] = log_q_proposal[accept_mask]

        n_accepts += accepted
        if is_independent:
            n_independent_accepts += accepted
        else:
            n_local_accepts += accepted

    total_moves = max(1, n_steps * n_samples)
    diagnostics = {
        "independent_acceptance_rate": float(n_independent_accepts / max(1, n_independent)),
        "local_acceptance_rate": float(n_local_accepts / max(1, n_local)),
        "independent_move_fraction": float(n_independent / total_moves),
    }
    acceptance_rate = n_accepts / total_moves
    return samples, acceptance_rate, log_posterior_current, diagnostics


# ========================================================================================================
# T-MCMC 主类
# ========================================================================================================

class TransitionalMCMC:
    """
    过渡马尔可夫链蒙特卡洛采样器

    实现 T-MCMC 算法进行贝叶斯推断，通过一系列中间分布从先验平滑过渡到后验。
    支持 GPU 加速。
    """

    def __init__(self,
                 initial_beta: float = 0.2,
                 target_cov: float = 1.0,
                 adapt_beta: bool = True,
                 verbose: bool = False,
                 device: torch.device = None,
                 resampling_method: Literal["systematic", "stratified", "multinomial"] = "systematic",
                 proposal_type: Literal["global_gaussian", "hybrid_mixture"] = "hybrid_mixture",
                 mixture_max_components: Optional[int] = None,
                 mixture_dirichlet_concentration: float = 1.0,
                 mixture_em_steps: int = 12,
                 mixture_min_component_ess: Optional[float] = None,
                 mixture_covariance_shrinkage: float = 0.08,
                 mixture_df: float = 7.0,
                 mixture_defensive_weight: Optional[float] = None,
                 mixture_local_scale: float = 0.35,
                 mixture_independent_probability: float = 0.5,
                 mixture_jitter: float = 1e-8):
        """
        初始化 T-MCMC 采样器

        参数:
        ----------
        initial_beta : float, default=0.2
            提议分布协方差的初始缩放因子
        target_cov : float, default=1.0
            退火参数选择的目标变异系数
        adapt_beta : bool, default=True
            是否根据接受率自适应调整 beta
        verbose : bool, default=False
            是否打印详细信息（默认只显示进度条）
        device : torch.device, optional
            计算设备 (CPU/GPU)
        """
        # 设备设置
        self.device = device if device is not None else torch.device('cpu')

        # 采样器参数
        self.initial_beta = initial_beta
        self.target_cov = target_cov
        self.adapt_beta = adapt_beta
        self.verbose = verbose
        if resampling_method not in {"systematic", "stratified", "multinomial"}:
            raise ValueError("resampling_method must be 'systematic', 'stratified', or 'multinomial'")
        self.resampling_method = resampling_method
        if proposal_type not in {"global_gaussian", "hybrid_mixture"}:
            raise ValueError("proposal_type must be 'global_gaussian' or 'hybrid_mixture'")
        self.proposal_type = proposal_type
        self.mixture_max_components = mixture_max_components
        self.mixture_dirichlet_concentration = float(mixture_dirichlet_concentration)
        self.mixture_em_steps = int(mixture_em_steps)
        self.mixture_min_component_ess = mixture_min_component_ess
        self.mixture_covariance_shrinkage = float(mixture_covariance_shrinkage)
        self.mixture_df = float(mixture_df)
        self.mixture_defensive_weight = mixture_defensive_weight
        self.mixture_local_scale = float(mixture_local_scale)
        self.mixture_independent_probability = float(mixture_independent_probability)
        self.mixture_jitter = float(mixture_jitter)

        # 内部状态
        self.phi = 0.0  # 退火参数
        self.beta = initial_beta
        self.n_samples = None
        self.n_dim = None
        self.n_stages = 0

        # 似然和先验函数
        self._log_likelihood_func = None
        self._log_prior_func = None

        # 采样历史
        self.samples_history = None
        self.map_result = None
        self.phi_history = [0.0]
        self.beta_history = [initial_beta]
        self.acceptance_rate_history = []
        self.ess_history = []
        self.resampled_unique_history = []
        self.stage_diagnostics_history = []
        self.proposal_diagnostics_history = []
        self.evidence_history = []  # 模型证据历史

    def _log_likelihood(self, theta: torch.Tensor) -> torch.Tensor:
        """内部：计算对数似然并调整形状"""
        log_lik = self._log_likelihood_func(theta)
        if log_lik.dim() == 1:
            log_lik = log_lik.reshape(-1, 1)
        return log_lik

    def _log_prior(self, theta: torch.Tensor) -> torch.Tensor:
        """内部：计算对数先验并调整形状"""
        log_prior = self._log_prior_func(theta)
        if log_prior.dim() == 1:
            log_prior = log_prior.reshape(-1, 1)
        return log_prior

    def sample(self,
               likelihood: Any,
               prior: Any,
               init_samples: torch.Tensor,
               n_mh_steps: int = 20,
               stage_callback: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None) -> torch.Tensor:
        """
        运行 T-MCMC 采样算法

        参数:
        ----------
        likelihood : LikelihoodFunction
            似然函数对象
        prior : PriorDistribution or JointPrior
            先验分布对象
        init_samples : torch.Tensor, shape (n_samples, n_dim)
            初始样本（通常从先验采样）
        n_mh_steps : int, default=20
            每个阶段的 MH 步数

        返回:
        ----------
        samples : torch.Tensor, shape (n_samples, n_dim)
            后验样本
        """
        # 确保样本在正确的设备上
        init_samples = init_samples.to(self.device)

        # 设置
        self._log_likelihood_func = likelihood.log_pdf
        self._log_prior_func = prior.log_pdf
        self.n_samples, self.n_dim = init_samples.shape

        # 初始化样本历史
        self.samples_history = [init_samples.clone()]
        current_samples = init_samples.clone()
        log_posterior = None

        # 显示初始信息（简化版）
        if not self.verbose:
            print(f"T-MCMC 采样: {self.n_samples} 条链 × {self.n_dim} 维参数 | 设备: {self.device}")
            print(f"初始 β: {self.initial_beta} | 目标 COV: {self.target_cov} | proposal: {self.proposal_type}")

        # T-MCMC 主循环
        while self.phi < 1.0 - 1e-6:
            self.n_stages += 1

            # 1. 计算对数似然
            log_likelihood = self._log_likelihood(current_samples)

            # 2. 计算下一个退火参数
            next_phi = _calculate_next_annealing_parameter(
                log_likelihood=log_likelihood,
                current_phi=self.phi,
                target_cov=self.target_cov
            )

            delta_phi = next_phi - self.phi
            self.phi = next_phi

            # 3. 计算权重
            weights = _calculate_plausible_weights(
                log_likelihood=log_likelihood,
                delta=delta_phi
            )

            # 4. 计算有效样本大小
            ess = _calculate_effective_sample_size(weights)
            self.ess_history.append(ess)

            # 4.1 计算模型证据增量
            log_weights_unnorm = delta_phi * log_likelihood
            log_evidence_increment = torch.log(torch.mean(torch.exp(log_weights_unnorm - log_weights_unnorm.max()))) + log_weights_unnorm.max()
            self.evidence_history.append(log_evidence_increment.item())

            proposal = None
            proposal_diagnostics: Dict[str, Any] = {"proposal_type": self.proposal_type}
            if self.proposal_type == "hybrid_mixture":
                defensive_weight = self.mixture_defensive_weight
                if defensive_weight is None:
                    defensive_weight = min(0.10, max(0.02, 1.0 / math.sqrt(float(self.n_samples))))
                proposal, proposal_diagnostics = _fit_sparse_student_t_mixture(
                    current_samples,
                    weights,
                    max_components=self.mixture_max_components,
                    dirichlet_concentration=self.mixture_dirichlet_concentration,
                    em_steps=self.mixture_em_steps,
                    min_component_ess=self.mixture_min_component_ess,
                    covariance_shrinkage=self.mixture_covariance_shrinkage,
                    df=self.mixture_df,
                    defensive_weight=float(defensive_weight),
                    local_scale=self.mixture_local_scale,
                    jitter=self.mixture_jitter,
                )

            # 5. 重采样
            current_samples, weights, resampled_indices = _resample_particles(
                samples=current_samples,
                weights=weights,
                n_samples=self.n_samples,
                method=self.resampling_method,
            )
            self.resampled_unique_history.append(int(torch.unique(resampled_indices).numel()))

            # 6. 计算提议分布协方差
            if self.proposal_type == "hybrid_mixture" and proposal is not None:
                current_samples, acceptance_rate, log_posterior, move_diagnostics = _hybrid_mixture_metropolis_hastings_step(
                    current_samples=current_samples,
                    log_likelihood_func=self._log_likelihood,
                    log_prior_func=self._log_prior,
                    phi=self.phi,
                    proposal=proposal,
                    n_steps=n_mh_steps,
                    device=self.device,
                    independent_probability=self.mixture_independent_probability,
                )
            else:
                move_diagnostics = {}
                covariance = _calculate_weighted_covariance(
                    samples=current_samples,
                    weights=weights,
                    beta=self.beta
                )

            # 7. Metropolis-Hastings 扰动
                current_samples, acceptance_rate, log_posterior = _metropolis_hastings_step(
                    current_samples=current_samples,
                    log_likelihood_func=self._log_likelihood,
                    log_prior_func=self._log_prior,
                    phi=self.phi,
                    covariance=covariance,
                    n_steps=n_mh_steps,
                    device=self.device
                )
            proposal_diagnostics.update(move_diagnostics)
            self.proposal_diagnostics_history.append(dict(proposal_diagnostics))
            if stage_callback is not None:
                callback_result = stage_callback(
                    {
                        "stage": self.n_stages,
                        "phi": float(self.phi),
                        "delta_phi": float(delta_phi),
                        "ess": float(ess),
                        "acceptance_rate": float(acceptance_rate),
                        "beta": float(self.beta),
                        "resampling_method": self.resampling_method,
                        "resampled_unique": int(self.resampled_unique_history[-1]),
                        "proposal_diagnostics": dict(proposal_diagnostics),
                        "samples": current_samples,
                        "weights": weights,
                    }
                )
                self.stage_diagnostics_history.append({} if callback_result is None else dict(callback_result))
            else:
                self.stage_diagnostics_history.append({})

            self.acceptance_rate_history.append(acceptance_rate)

            # 8. 自适应调整 beta
            if self.adapt_beta and self.proposal_type == "global_gaussian" and self.phi < 1.0 - 1e-6:
                self.beta = _adaptive_beta(acceptance_rate)

            # 9. 保存历史
            self.phi_history.append(self.phi)
            self.beta_history.append(self.beta)
            self.samples_history.append(current_samples.clone())

            # 10. 显示进度（简洁版）
            if not self.verbose:
                progress_bar_length = 50
                progress = int(self.phi * progress_bar_length)
                bar = '#' * progress + '-' * (progress_bar_length - progress)
                prop_text = ""
                if self.proposal_type == "hybrid_mixture":
                    prop_text = f" | K: {proposal_diagnostics.get('mixture_components', 0):2d}"
                print(f"\r阶段 {self.n_stages:3d} | φ: [{bar}] {self.phi * 100:5.1f}% | "
                      f"ESS: {ess:4.0f} | 接受率: {acceptance_rate:5.1%}{prop_text}",
                      end='', flush=True)
            else:
                # 详细模式
                print(f"\n阶段 {self.n_stages}")
                print(f"  φ = {self.phi:.6f} (Δφ = {delta_phi:.6f})")
                print(f"  ESS = {ess:.1f} / {self.n_samples} ({ess / self.n_samples * 100:.1f}%)")
                print(f"  接受率 = {acceptance_rate:.2%}")
                print(f"  β = {self.beta:.4f}")
                if self.proposal_type == "hybrid_mixture":
                    print(f"  mixture K = {proposal_diagnostics.get('mixture_components', 0)}")
                    print(
                        "  independent/local acc = "
                        f"{proposal_diagnostics.get('independent_acceptance_rate', 0.0):.2%}/"
                        f"{proposal_diagnostics.get('local_acceptance_rate', 0.0):.2%}"
                    )

        # 采样完成
        if not self.verbose:
            print()  # 换行
            avg_acceptance = sum(self.acceptance_rate_history) / len(self.acceptance_rate_history)
            print(f"[Done] 总阶段数: {self.n_stages} | 平均接受率: {avg_acceptance:.1%}")
        else:
            print(f"\nT-MCMC 采样完成")
            print(f"总阶段数: {self.n_stages}")
            avg_acceptance = sum(self.acceptance_rate_history) / len(self.acceptance_rate_history)
            print(f"平均接受率: {avg_acceptance:.2%}")
            avg_ess = sum(self.ess_history) / len(self.ess_history)
            print(f"平均 ESS: {avg_ess:.1f}")

        log_posterior_flat = log_posterior.flatten()
        best_idx = torch.argmax(log_posterior_flat).item()
        self.map_result = current_samples[best_idx]

        return self.get_posterior_samples()

    def get_posterior_samples(self) -> torch.Tensor:
        """
        获取后验样本（最后阶段的样本）

        返回:
        ----------
        samples : torch.Tensor, shape (n_samples, n_dim)
            后验样本
        """
        if self.samples_history is None:
            raise ValueError("尚未进行采样，请先调用 sample() 方法")
        return self.samples_history[-1]

    def get_maximum_posterior_sample(self) -> torch.Tensor:
        """
        获取最大后验概率的样本

        返回:
        ----------
        sample : torch.Tensor, shape (1, n_dim)
            最大后验概率的样本
        """
        if self.samples_history is None:
            raise ValueError("尚未进行采样，请先调用 sample() 方法")
        return self.map_result.unsqueeze(0)

    def get_all_samples(self) -> torch.Tensor:
        """
        获取所有阶段的样本

        返回:
        ----------
        samples : torch.Tensor, shape (n_stages+1, n_samples, n_dim)
            所有阶段的样本
        """
        if self.samples_history is None:
            raise ValueError("尚未进行采样，请先调用 sample() 方法")
        return torch.stack(self.samples_history, dim=0)

    def get_history(self) -> Dict:
        """
        获取采样历史

        返回:
        ----------
        history : dict
            包含退火参数、接受率、beta 值和 ESS 的历史记录
        """
        return {
            'phi': torch.tensor(self.phi_history),
            'gamma_history': torch.tensor(self.phi_history),
            'beta': torch.tensor(self.beta_history),
            'acceptance_rate': torch.tensor(self.acceptance_rate_history),
            'ess': torch.tensor(self.ess_history),
            'log_evidence_increment': torch.tensor(self.evidence_history),
            'resampling_method': self.resampling_method,
            'resampled_unique': torch.tensor(self.resampled_unique_history),
            'proposal_type': self.proposal_type,
            'proposal_diagnostics': self.proposal_diagnostics_history,
            'stage_diagnostics': self.stage_diagnostics_history,
            'n_stages': self.n_stages
        }

    def get_log_evidence(self) -> float:
        """
        获取模型证据的对数值

        返回:
        ----------
        log_evidence : float
            对数模型证据 log p(D|M)
        """
        if len(self.evidence_history) == 0:
            raise ValueError("尚未进行采样，请先调用 sample() 方法")
        return sum(self.evidence_history)

    def to(self, device: torch.device) -> 'TransitionalMCMC':
        """
        将采样器移动到指定设备

        参数:
        ----------
        device : torch.device
            目标设备

        返回:
        ----------
        self : TransitionalMCMC
            返回自身以支持链式调用
        """
        self.device = device
        if self.samples_history is not None:
            self.samples_history = [s.to(device) for s in self.samples_history]
        if self.map_result is not None:
            self.map_result = self.map_result.to(device)
        return self

    def __repr__(self):
        """返回采样器的字符串表示"""
        if self.n_stages == 0:
            return f"TransitionalMCMC(尚未采样, device={self.device})"
        else:
            return (f"TransitionalMCMC(阶段数={self.n_stages}, "
                    f"样本数={self.n_samples}, "
                    f"维度={self.n_dim}, "
                    f"device={self.device})")
