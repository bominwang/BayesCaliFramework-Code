# -*- coding: utf-8 -*-
"""Hierarchical POGC-RTKOH likelihood."""
from __future__ import annotations

import torch

from BayesCaliFramework.Discrepancy import RTKOHGaussianClosureDiscrepancy

from .prior import RTKOHPOGCParameterPrior

Tensor = torch.Tensor


class RTKOHPOGCLikelihood:
    """POGC likelihood for state ``[theta, log(sigma_delta^2)]``."""

    def __init__(
        self,
        *,
        discrepancy: RTKOHGaussianClosureDiscrepancy,
        parameter_prior: RTKOHPOGCParameterPrior,
        batch_chunk_size: int = 32,
    ) -> None:
        if not discrepancy.is_fitted:
            raise ValueError("discrepancy must be initialized before constructing the POGC likelihood")
        self.discrepancy = discrepancy
        self.parameter_prior = parameter_prior
        self.device = discrepancy.device
        self.dtype = discrepancy.dtype
        self.dim_theta = int(parameter_prior.dim_theta)
        self.batch_chunk_size = max(1, int(batch_chunk_size))
        if self.dim_theta != int(discrepancy.dim_theta):
            raise ValueError("parameter prior theta dimension does not match POGC discrepancy")

    def log_likelihood_batch(self, state_batch: Tensor) -> Tensor:
        state_batch = torch.as_tensor(state_batch, dtype=self.dtype, device=self.device)
        if state_batch.ndim == 1:
            state_batch = state_batch.reshape(1, -1)
        if state_batch.shape[0] > 1:
            unique_states, inverse = torch.unique(state_batch, dim=0, return_inverse=True)
        else:
            unique_states = state_batch
            inverse = None
        theta_batch, sigma_delta2_batch = self.parameter_prior.unpack_batch(unique_states)
        if hasattr(self.discrepancy, "observation_log_likelihood_given_sigma2_batch"):
            unique_values = self.discrepancy.observation_log_likelihood_given_sigma2_batch(
                theta_batch,
                sigma_delta2_batch,
                chunk_size=self.batch_chunk_size,
            ).reshape(-1, 1)
        else:
            values = [
                self.discrepancy.observation_log_likelihood_given_sigma2(
                    theta_batch[index],
                    sigma_delta2_batch[index],
                )
                for index in range(theta_batch.shape[0])
            ]
            unique_values = torch.stack(values).reshape(-1, 1)
        if inverse is not None:
            return unique_values.index_select(0, inverse).reshape(-1, 1)
        return unique_values

    def log_likelihood(self, state: Tensor) -> float:
        return float(self.log_likelihood_batch(state).reshape(-1)[0].item())
