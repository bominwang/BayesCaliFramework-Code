# -*- coding: utf-8 -*-
"""
场输出降维工具。

该文件只负责把高维模拟输出场压缩成低维系数，并支持从低维系数重建输出场。
这里的 ``n_components`` 是代理模型的输出压缩维数，不是差异 GP 的谱截断阶数。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import torch

Tensor = torch.Tensor


def _as_2d_tensor(value: Tensor, *, dtype: torch.dtype, device: torch.device) -> Tensor:
    """将输入转换成二维张量，便于统一处理批量场数据。"""
    value = torch.as_tensor(value, dtype=dtype, device=device)
    if value.ndim == 1:
        value = value.unsqueeze(0)
    if value.ndim != 2:
        raise ValueError("输入必须是一维或二维张量")
    return value


@dataclass
class ReductionInfo:
    """记录降维后的基本信息，便于训练日志和论文表格统计。"""

    method: str
    original_dim: int
    n_components: int
    retained_energy: float


class BaseFieldReducer:
    """场输出降维器的统一接口。"""

    method_name: str = "base"

    def __init__(
        self,
        n_components: Optional[int] = None,
        energy_threshold: float = 0.999,
        standardize: bool = True,
        dtype: torch.dtype = torch.float64,
        device: Optional[torch.device | str] = None,
    ) -> None:
        self.n_components_target = n_components
        self.energy_threshold = float(energy_threshold)
        self.standardize = bool(standardize)
        self.dtype = dtype
        self.device = torch.device("cpu") if device is None else torch.device(device)
        self.original_dim = 0
        self.n_components = 0
        self.retained_energy = 0.0
        self.is_fitted = False

    def fit(self, field_train: Tensor) -> "BaseFieldReducer":
        raise NotImplementedError

    def transform(self, field: Tensor) -> Tensor:
        raise NotImplementedError

    def inverse_transform(self, coefficients: Tensor) -> Tensor:
        raise NotImplementedError

    def decoder_matrix(self) -> Tensor:
        """返回线性解码矩阵 A，使得 field = coeff @ A + offset。"""
        raise NotImplementedError

    def decoder_offset(self) -> Tensor:
        """返回线性重建中的常数偏置项。"""
        raise NotImplementedError

    def coefficient_jacobian_to_field(self, coeff_jacobian: Tensor) -> Tensor:
        """把系数关于参数的雅可比转换成场输出关于参数的雅可比。"""
        if not self.is_fitted:
            raise RuntimeError("降维器尚未训练")
        coeff_jacobian = coeff_jacobian.to(device=self.device, dtype=self.dtype)
        decoder = self.decoder_matrix()
        return torch.einsum("bcp,cd->bdp", coeff_jacobian, decoder)

    def coefficient_variance_to_field(self, coeff_variance: Tensor) -> Tensor:
        """把独立系数方差近似传播到每个场自由度。"""
        if not self.is_fitted:
            raise RuntimeError("降维器尚未训练")
        coeff_variance = coeff_variance.to(device=self.device, dtype=self.dtype)
        decoder = self.decoder_matrix()
        return coeff_variance @ decoder.square()

    def info(self) -> ReductionInfo:
        if not self.is_fitted:
            raise RuntimeError("降维器尚未训练")
        return ReductionInfo(
            method=self.method_name,
            original_dim=self.original_dim,
            n_components=self.n_components,
            retained_energy=self.retained_energy,
        )


class IdentityReducer(BaseFieldReducer):
    """不进行降维，直接把每个输出自由度作为一个 GP 输出。"""

    method_name = "none"

    def fit(self, field_train: Tensor) -> "IdentityReducer":
        field_train = _as_2d_tensor(field_train, dtype=self.dtype, device=self.device)
        self.original_dim = int(field_train.shape[1])
        self.n_components = self.original_dim
        self.retained_energy = 1.0
        self._decoder = torch.eye(self.original_dim, dtype=self.dtype, device=self.device)
        self._offset = torch.zeros(self.original_dim, dtype=self.dtype, device=self.device)
        self.is_fitted = True
        return self

    def transform(self, field: Tensor) -> Tensor:
        if not self.is_fitted:
            raise RuntimeError("降维器尚未训练")
        return _as_2d_tensor(field, dtype=self.dtype, device=self.device)

    def inverse_transform(self, coefficients: Tensor) -> Tensor:
        if not self.is_fitted:
            raise RuntimeError("降维器尚未训练")
        return _as_2d_tensor(coefficients, dtype=self.dtype, device=self.device)

    def decoder_matrix(self) -> Tensor:
        if not self.is_fitted:
            raise RuntimeError("降维器尚未训练")
        return self._decoder

    def decoder_offset(self) -> Tensor:
        if not self.is_fitted:
            raise RuntimeError("降维器尚未训练")
        return self._offset


class PCAReducer(BaseFieldReducer):
    """PCA/POD 场压缩，适合高维 PDE 场输出代理建模。"""

    method_name = "pca"

    def fit(self, field_train: Tensor) -> "PCAReducer":
        field_train = _as_2d_tensor(field_train, dtype=self.dtype, device=self.device)
        num_samples, output_dim = field_train.shape
        if num_samples < 2:
            raise ValueError("PCA 至少需要两个训练样本")

        self.original_dim = int(output_dim)
        self.mean = field_train.mean(dim=0)
        centered = field_train - self.mean

        if self.standardize:
            self.scale = centered.std(dim=0, unbiased=False)
            self.scale = torch.where(self.scale > 1e-12, self.scale, torch.ones_like(self.scale))
            work = centered / self.scale
        else:
            self.scale = torch.ones(output_dim, dtype=self.dtype, device=self.device)
            work = centered

        _, singular_values, vh = torch.linalg.svd(work, full_matrices=False)
        eigenvalues = singular_values.square() / max(num_samples - 1, 1)
        total_energy = torch.clamp(eigenvalues.sum(), min=1e-30)
        energy_ratio = eigenvalues / total_energy
        cumulative_energy = torch.cumsum(energy_ratio, dim=0)

        if self.n_components_target is None:
            selected = int(torch.searchsorted(cumulative_energy, self.energy_threshold).item() + 1)
        else:
            selected = int(self.n_components_target)
        selected = max(1, min(selected, int(vh.shape[0])))

        self.n_components = selected
        self.components = vh[:selected, :].contiguous()
        self.explained_variance = eigenvalues[:selected].contiguous()
        self.explained_variance_ratio = energy_ratio[:selected].contiguous()
        self.retained_energy = float(self.explained_variance_ratio.sum().item())
        self.is_fitted = True
        return self

    def transform(self, field: Tensor) -> Tensor:
        if not self.is_fitted:
            raise RuntimeError("PCA 尚未训练")
        field = _as_2d_tensor(field, dtype=self.dtype, device=self.device)
        work = (field - self.mean) / self.scale
        return work @ self.components.T

    def inverse_transform(self, coefficients: Tensor) -> Tensor:
        if not self.is_fitted:
            raise RuntimeError("PCA 尚未训练")
        coefficients = _as_2d_tensor(coefficients, dtype=self.dtype, device=self.device)
        return coefficients @ self.components * self.scale + self.mean

    def decoder_matrix(self) -> Tensor:
        if not self.is_fitted:
            raise RuntimeError("PCA 尚未训练")
        return self.components * self.scale.unsqueeze(0)

    def decoder_offset(self) -> Tensor:
        if not self.is_fitted:
            raise RuntimeError("PCA 尚未训练")
        return self.mean


class KernelPCAReducer(BaseFieldReducer):
    """
    RBF-KPCA 场压缩。

    KPCA 的反变换没有解析唯一解，这里采用线性 ridge pre-image 近似：
    先把训练场映射到 KPCA 系数，再学习从系数到标准化场的线性重建映射。
    因此 KPCA 适合作为可选实验模块，默认建议仍使用 PCA/POD。
    """

    method_name = "kpca"

    def __init__(
        self,
        n_components: Optional[int] = None,
        energy_threshold: float = 0.999,
        standardize: bool = True,
        kernel_lengthscale: Optional[float] = None,
        ridge: float = 1e-6,
        dtype: torch.dtype = torch.float64,
        device: Optional[torch.device | str] = None,
    ) -> None:
        super().__init__(
            n_components=n_components,
            energy_threshold=energy_threshold,
            standardize=standardize,
            dtype=dtype,
            device=device,
        )
        self.kernel_lengthscale = kernel_lengthscale
        self.ridge = float(ridge)

    def _rbf_kernel(self, left: Tensor, right: Tensor) -> Tensor:
        dist2 = torch.cdist(left, right).square()
        return torch.exp(-0.5 * dist2 / (self.lengthscale**2))

    @staticmethod
    def _center_train_kernel(kernel_matrix: Tensor) -> Tensor:
        return (
            kernel_matrix
            - kernel_matrix.mean(dim=1, keepdim=True)
            - kernel_matrix.mean(dim=0, keepdim=True)
            + kernel_matrix.mean()
        )

    def _center_cross_kernel(self, kernel_cross: Tensor) -> Tensor:
        return (
            kernel_cross
            - kernel_cross.mean(dim=1, keepdim=True)
            - self.train_kernel_col_mean
            + self.train_kernel_global_mean
        )

    def fit(self, field_train: Tensor) -> "KernelPCAReducer":
        field_train = _as_2d_tensor(field_train, dtype=self.dtype, device=self.device)
        num_samples, output_dim = field_train.shape
        if num_samples < 2:
            raise ValueError("KPCA 至少需要两个训练样本")

        self.original_dim = int(output_dim)
        self.mean = field_train.mean(dim=0)
        centered = field_train - self.mean
        if self.standardize:
            self.scale = centered.std(dim=0, unbiased=False)
            self.scale = torch.where(self.scale > 1e-12, self.scale, torch.ones_like(self.scale))
            self.train_scaled = centered / self.scale
        else:
            self.scale = torch.ones(output_dim, dtype=self.dtype, device=self.device)
            self.train_scaled = centered

        if self.kernel_lengthscale is None:
            pairwise = torch.pdist(self.train_scaled)
            positive = pairwise[pairwise > 1e-12]
            if positive.numel() == 0:
                self.lengthscale = torch.tensor(1.0, dtype=self.dtype, device=self.device)
            else:
                self.lengthscale = torch.clamp(torch.median(positive), min=1e-6)
        else:
            self.lengthscale = torch.tensor(float(self.kernel_lengthscale), dtype=self.dtype, device=self.device)

        kernel_matrix = self._rbf_kernel(self.train_scaled, self.train_scaled)
        self.train_kernel_col_mean = kernel_matrix.mean(dim=0, keepdim=True)
        self.train_kernel_global_mean = kernel_matrix.mean()
        kernel_centered = self._center_train_kernel(kernel_matrix)
        kernel_centered = 0.5 * (kernel_centered + kernel_centered.T)

        eigenvalues, eigenvectors = torch.linalg.eigh(kernel_centered)
        order = torch.argsort(eigenvalues, descending=True)
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]
        positive = eigenvalues > 1e-12
        eigenvalues = eigenvalues[positive]
        eigenvectors = eigenvectors[:, positive]
        if eigenvalues.numel() == 0:
            raise RuntimeError("KPCA 核矩阵没有可用的正特征值")

        energy_ratio = eigenvalues / torch.clamp(eigenvalues.sum(), min=1e-30)
        cumulative_energy = torch.cumsum(energy_ratio, dim=0)
        if self.n_components_target is None:
            selected = int(torch.searchsorted(cumulative_energy, self.energy_threshold).item() + 1)
        else:
            selected = int(self.n_components_target)
        selected = max(1, min(selected, int(eigenvalues.numel())))

        self.n_components = selected
        self.eigenvalues = eigenvalues[:selected].contiguous()
        self.eigenvectors = eigenvectors[:, :selected].contiguous()
        self.alphas = self.eigenvectors / torch.sqrt(self.eigenvalues).unsqueeze(0)
        self.train_scores = kernel_centered @ self.alphas
        self.retained_energy = float(energy_ratio[:selected].sum().item())

        eye = torch.eye(selected, dtype=self.dtype, device=self.device)
        gram = self.train_scores.T @ self.train_scores + self.ridge * eye
        self.inverse_weights = torch.linalg.solve(gram, self.train_scores.T @ self.train_scaled)
        self.is_fitted = True
        return self

    def transform(self, field: Tensor) -> Tensor:
        if not self.is_fitted:
            raise RuntimeError("KPCA 尚未训练")
        field = _as_2d_tensor(field, dtype=self.dtype, device=self.device)
        field_scaled = (field - self.mean) / self.scale
        kernel_cross = self._rbf_kernel(field_scaled, self.train_scaled)
        return self._center_cross_kernel(kernel_cross) @ self.alphas

    def inverse_transform(self, coefficients: Tensor) -> Tensor:
        if not self.is_fitted:
            raise RuntimeError("KPCA 尚未训练")
        coefficients = _as_2d_tensor(coefficients, dtype=self.dtype, device=self.device)
        return coefficients @ self.inverse_weights * self.scale + self.mean

    def decoder_matrix(self) -> Tensor:
        if not self.is_fitted:
            raise RuntimeError("KPCA 尚未训练")
        return self.inverse_weights * self.scale.unsqueeze(0)

    def decoder_offset(self) -> Tensor:
        if not self.is_fitted:
            raise RuntimeError("KPCA 尚未训练")
        return self.mean


def build_reducer(
    method: Literal["pca", "kpca", "none"] = "pca",
    *,
    n_components: Optional[int] = None,
    energy_threshold: float = 0.999,
    standardize: bool = True,
    kpca_lengthscale: Optional[float] = None,
    kpca_ridge: float = 1e-6,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device | str] = None,
) -> BaseFieldReducer:
    """根据配置构建场输出降维器。"""
    method = method.lower()
    if method == "pca":
        return PCAReducer(
            n_components=n_components,
            energy_threshold=energy_threshold,
            standardize=standardize,
            dtype=dtype,
            device=device,
        )
    if method == "kpca":
        return KernelPCAReducer(
            n_components=n_components,
            energy_threshold=energy_threshold,
            standardize=standardize,
            kernel_lengthscale=kpca_lengthscale,
            ridge=kpca_ridge,
            dtype=dtype,
            device=device,
        )
    if method == "none":
        return IdentityReducer(
            n_components=n_components,
            energy_threshold=energy_threshold,
            standardize=standardize,
            dtype=dtype,
            device=device,
        )
    raise ValueError(f"未知降维方法: {method}")
