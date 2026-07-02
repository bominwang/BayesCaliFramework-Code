# -*- coding: utf-8 -*-
"""Slow-simulator S-GaSP likelihood with emulator predictive uncertainty."""
from __future__ import annotations

import math

import torch

from BayesCaliFramework.Discrepancy import SKOHDiscrepancy
from BayesCaliFramework.Discrepancy.gp_kernel import as_column, stable_cholesky, symmetrize

from ..koh import SimulatorObservationAdapter
from .prior import SGASPParameterPrior

Tensor = torch.Tensor


class SGASPCalibrationLikelihood:
    """
    Eq. (27) likelihood for discretized S-GaSP in slow-simulator mode.

    The simulator emulator value covariance is always marginalized into the
    likelihood covariance.  The observation nugget is parameterized as
    ``sigma_0^2 = eta * sigma_delta^2`` following Gu and Wang.
    """

    def __init__(
        self,
        *,
        observation_adapter: SimulatorObservationAdapter,
        y_field: Tensor,
        discrepancy_kernel: SKOHDiscrepancy,
        parameter_prior: SGASPParameterPrior,
    ) -> None:
        self.adapter = observation_adapter
        self.device = observation_adapter.device
        self.dtype = observation_adapter.dtype
        self.y_field = as_column(y_field, dtype=self.dtype, device=self.device)
        self.n_obs = int(self.y_field.shape[0])
        if self.n_obs != self.adapter.n_obs:
            raise ValueError("y_field length does not match simulator observation length")
        self.discrepancy_kernel = discrepancy_kernel
        self.parameter_prior = parameter_prior
        self.identity = torch.eye(self.n_obs, dtype=self.dtype, device=self.device)
        if self.adapter.X_obs is None:
            raise ValueError("S-GaSP discrepancy requires X_obs")
        self.X_obs = self.adapter.X_obs

    def _log_likelihood_one(self, state: Tensor) -> Tensor:
        unpacked = self.parameter_prior.unpack(state)
        eta_mean, eta_cov = self.adapter.value_posterior(
            unpacked.theta,
            include_value_noise=False,
        )
        eta_mean = eta_mean.reshape(self.n_obs)
        eta_cov = symmetrize(eta_cov[: self.n_obs, : self.n_obs])
        delta_cov = self.discrepancy_kernel._covariance_with_params(
            self.X_obs,
            None,
            lengthscale=unpacked.lengthscale,
            outputscale=unpacked.sigma2_delta,
        )
        covariance = eta_cov + delta_cov + unpacked.nugget_variance * self.identity
        chol = stable_cholesky(covariance)
        residual = self.y_field[:, 0] - eta_mean
        whitened = torch.linalg.solve_triangular(chol, residual.reshape(-1, 1), upper=False)
        quadratic = torch.sum(whitened.square())
        logdet = 2.0 * torch.sum(torch.log(torch.diagonal(chol)))
        return -0.5 * (self.n_obs * math.log(2.0 * math.pi) + logdet + quadratic)

    def log_likelihood_batch(self, state_batch: Tensor) -> Tensor:
        state_batch = torch.as_tensor(state_batch, dtype=self.dtype, device=self.device)
        if state_batch.ndim == 1:
            state_batch = state_batch.reshape(1, -1)
        values = [self._log_likelihood_one(state_batch[idx]) for idx in range(state_batch.shape[0])]
        return torch.stack(values).reshape(-1, 1)

    def log_pdf(self, state_batch: Tensor) -> Tensor:
        return self.log_likelihood_batch(state_batch)
