# -*- coding: utf-8 -*-
"""TMCMC calibrator for hierarchical OKOH."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch

from ..tmcmc import TransitionalMCMC
from .likelihood import OKOHCalibrationLikelihood
from .prior import OKOHParameterPrior

Tensor = torch.Tensor


class _OKOHLikelihoodAdapter:
    def __init__(self, likelihood: OKOHCalibrationLikelihood) -> None:
        self.likelihood = likelihood

    def log_pdf(self, state: Tensor) -> Tensor:
        output = self.likelihood.log_likelihood_batch(
            state.to(dtype=torch.float64, device=self.likelihood.device),
        )
        return output.to(dtype=state.dtype, device=state.device)


class _OKOHPriorAdapter:
    def __init__(self, prior: OKOHParameterPrior) -> None:
        self.prior = prior

    def log_pdf(self, state: Tensor) -> Tensor:
        return self.prior.log_prob_torch(state).reshape(-1, 1)


@dataclass
class OKOHCalibrationResult:
    samples: Tensor
    log_evidence: Optional[float]
    sampler: TransitionalMCMC


class OKOHCalibrator:
    """TMCMC sampler over ``[theta, log(sigma_delta^2)]``."""

    def __init__(
        self,
        *,
        likelihood: OKOHCalibrationLikelihood,
        parameter_prior: OKOHParameterPrior,
    ) -> None:
        self.likelihood = likelihood
        self.parameter_prior = parameter_prior
        self.samples: Optional[Tensor] = None
        self.log_evidence: Optional[float] = None
        self.sampler: Optional[TransitionalMCMC] = None
        self.result: Optional[OKOHCalibrationResult] = None
        self.is_fitted = False

    def run(
        self,
        *,
        n_particles: int = 500,
        n_mh_steps: int = 20,
        initial_beta: float = 0.2,
        target_cov: float = 1.0,
        adapt_beta: bool = True,
        verbose: bool = False,
        seed: Optional[int] = None,
        proposal_type: str = "hybrid_mixture",
    ) -> Tensor:
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        init_samples = self.parameter_prior.sample_torch(
            int(n_particles),
            dtype=torch.float64,
            device=self.likelihood.device,
        )
        self.sampler = TransitionalMCMC(
            initial_beta=initial_beta,
            target_cov=target_cov,
            adapt_beta=adapt_beta,
            verbose=verbose,
            device=self.likelihood.device,
            proposal_type=proposal_type,  # type: ignore[arg-type]
        )
        self.samples = self.sampler.sample(
            likelihood=_OKOHLikelihoodAdapter(self.likelihood),
            prior=_OKOHPriorAdapter(self.parameter_prior),
            init_samples=init_samples,
            n_mh_steps=n_mh_steps,
        )
        self.log_evidence = self.sampler.get_log_evidence()
        self.result = OKOHCalibrationResult(
            samples=self.samples,
            log_evidence=self.log_evidence,
            sampler=self.sampler,
        )
        self.is_fitted = True
        return self.samples

    def get_samples(self) -> Tensor:
        if not self.is_fitted or self.samples is None:
            raise RuntimeError("Please run run() before requesting posterior samples")
        return self.samples.clone()

    def get_theta_samples(self) -> Tensor:
        return self.get_samples()[:, : self.parameter_prior.dim_theta]

    def get_theta_samples_numpy(self) -> np.ndarray:
        return self.get_theta_samples().detach().cpu().numpy()

    def get_outputscale_samples(self) -> Tensor:
        _, outputscale = self.parameter_prior.unpack_batch(self.get_samples())
        return outputscale.reshape(-1)

    def get_outputscale_samples_numpy(self) -> np.ndarray:
        return self.get_outputscale_samples().detach().cpu().numpy()

    def outputscale_median(self) -> Tensor:
        return torch.median(self.get_outputscale_samples()).to(dtype=self.likelihood.dtype, device=self.likelihood.device)

    def summary_dict(self) -> dict[str, Any]:
        if not self.is_fitted or self.samples is None or self.sampler is None:
            raise RuntimeError("Please run run() before requesting a posterior summary")
        theta = self.get_theta_samples().detach().cpu().numpy()
        outputscale = self.get_outputscale_samples().detach().cpu().numpy()
        map_state_tensor = self.sampler.get_maximum_posterior_sample().to(
            dtype=self.likelihood.dtype,
            device=self.likelihood.device,
        )
        map_state = map_state_tensor.detach().cpu().numpy().reshape(-1)
        map_outputscale = self.parameter_prior.unpack(map_state_tensor).outputscale
        return {
            "mean": np.mean(theta, axis=0),
            "std": np.std(theta, axis=0),
            "median": np.median(theta, axis=0),
            "ci_lower": np.percentile(theta, 2.5, axis=0),
            "ci_upper": np.percentile(theta, 97.5, axis=0),
            "map": map_state[: self.parameter_prior.dim_theta],
            "log_evidence": self.log_evidence,
            "outputscale_mean": float(np.mean(outputscale)),
            "outputscale_std": float(np.std(outputscale)),
            "outputscale_median": float(np.median(outputscale)),
            "outputscale_ci_lower": float(np.percentile(outputscale, 2.5)),
            "outputscale_ci_upper": float(np.percentile(outputscale, 97.5)),
            "outputscale_map": float(map_outputscale.detach().cpu().item()),
        }
