# -*- coding: utf-8 -*-
"""Hierarchical OKOH calibration likelihood."""
from __future__ import annotations

import torch

from BayesCaliFramework.Discrepancy import OKOHDiscrepancy

from .prior import OKOHParameterPrior

Tensor = torch.Tensor


class OKOHCalibrationLikelihood:
    """Plumlee-style OGP likelihood for state ``[theta, log(sigma_delta^2)]``."""

    def __init__(self, *, discrepancy: OKOHDiscrepancy, parameter_prior: OKOHParameterPrior) -> None:
        if not discrepancy.is_fitted:
            raise ValueError("discrepancy must be initialized before constructing OKOH likelihood")
        self.discrepancy = discrepancy
        self.parameter_prior = parameter_prior
        self.device = discrepancy.device
        self.dtype = discrepancy.dtype
        self.n_obs = int(discrepancy.y_field.shape[0])
        self.dim_theta = int(parameter_prior.dim_theta)
        if self.dim_theta != int(discrepancy.dim_theta):
            raise ValueError("parameter prior theta dimension does not match OKOH discrepancy")

    def log_likelihood_batch(self, state_batch: Tensor) -> Tensor:
        state_batch = torch.as_tensor(state_batch, dtype=self.dtype, device=self.device)
        if state_batch.ndim == 1:
            state_batch = state_batch.reshape(1, -1)
        theta_batch, outputscale_batch = self.parameter_prior.unpack_batch(state_batch)
        return self.discrepancy.log_likelihood_batch(
            theta_batch,
            outputscale=outputscale_batch,
        ).reshape(-1, 1)

    def log_likelihood(self, state: Tensor) -> float:
        return float(self.log_likelihood_batch(state).reshape(-1)[0].item())

    def residual_at_state(self, state: Tensor) -> Tensor:
        unpacked = self.parameter_prior.unpack(state)
        ogp_state = self.discrepancy.build_orthogonal_state(
            unpacked.theta,
            outputscale=unpacked.outputscale,
        )
        return ogp_state.residual.clone()

    def residual_at_theta(self, theta: Tensor, outputscale: Tensor | float) -> Tensor:
        ogp_state = self.discrepancy.build_orthogonal_state(theta, outputscale=outputscale)
        return ogp_state.residual.clone()
