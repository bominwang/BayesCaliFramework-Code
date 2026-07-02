# -*- coding: utf-8 -*-
"""Likelihood adapters for finite-mixture RTKOH."""
from __future__ import annotations

import torch

from BayesCaliFramework.Discrepancy.rtkoh_discrepancy import RTKOHDiscrepancy

Tensor = torch.Tensor


class RTKOHCalibrationLikelihood:
    """Deterministic finite-mixture/quadrature likelihood adapter."""

    def __init__(self, model: RTKOHDiscrepancy) -> None:
        self.model = model

    def log_pdf(self, z: Tensor) -> Tensor:
        return self.model.log_target_factor(z)


class RTKOHPseudoMarginalCalibrationLikelihood:
    """Correlated pseudo-marginal likelihood adapter for finite-mixture RTKOH."""

    def __init__(self, model: RTKOHDiscrepancy, *, n_likelihood_samples: int = 16) -> None:
        self.model = model
        self.n_likelihood_samples = int(n_likelihood_samples)
        if self.n_likelihood_samples <= 0:
            raise ValueError("n_likelihood_samples must be positive")

    def sample_auxiliary(self, n_particles: int) -> dict[str, Tensor]:
        return self.model.sample_pseudo_marginal_auxiliary(
            n_particles,
            n_likelihood_samples=self.n_likelihood_samples,
        )

    def propose_auxiliary(self, auxiliary: dict[str, Tensor], *, correlation: float = 0.99) -> dict[str, Tensor]:
        return self.model.propose_pseudo_marginal_auxiliary(
            auxiliary,
            correlation=correlation,
        )

    def log_pdf(self, z: Tensor, auxiliary: dict[str, Tensor]) -> Tensor:
        return self.model.pseudo_marginal_log_target_factor(z, auxiliary)
