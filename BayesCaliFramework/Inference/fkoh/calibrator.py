# -*- coding: utf-8 -*-
"""TMCMC calibrator for full Bayesian KOH joint states."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch

from ..tmcmc import TransitionalMCMC
from .likelihood import FullKOHLikelihood
from .prior import FullKOHParameterPrior

Tensor = torch.Tensor


class _FullKOHLikelihoodAdapter:
    def __init__(self, likelihood: FullKOHLikelihood) -> None:
        self.likelihood = likelihood

    def log_pdf(self, state: Tensor) -> Tensor:
        output = self.likelihood.log_likelihood_batch(
            state.to(dtype=torch.float64, device=self.likelihood.device),
        )
        return output.to(dtype=state.dtype, device=state.device)


class _FullKOHPriorAdapter:
    def __init__(self, prior: FullKOHParameterPrior) -> None:
        self.prior = prior

    def log_pdf(self, state: Tensor) -> Tensor:
        return self.prior.log_prob_torch(state).reshape(-1, 1)


@dataclass
class FullKOHCalibrationResult:
    samples: Tensor
    log_evidence: Optional[float]
    sampler: TransitionalMCMC


class FullKOHCalibrator:
    """TMCMC over the full KOH joint state."""

    def __init__(
        self,
        *,
        likelihood: FullKOHLikelihood,
        parameter_prior: FullKOHParameterPrior,
    ) -> None:
        self.likelihood = likelihood
        self.parameter_prior = parameter_prior
        self.samples: Optional[Tensor] = None
        self.log_evidence: Optional[float] = None
        self.sampler: Optional[TransitionalMCMC] = None
        self.result: Optional[FullKOHCalibrationResult] = None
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
            likelihood=_FullKOHLikelihoodAdapter(self.likelihood),
            prior=_FullKOHPriorAdapter(self.parameter_prior),
            init_samples=init_samples,
            n_mh_steps=n_mh_steps,
        )
        self.log_evidence = self.sampler.get_log_evidence()
        self.result = FullKOHCalibrationResult(
            samples=self.samples,
            log_evidence=self.log_evidence,
            sampler=self.sampler,
        )
        self.is_fitted = True
        return self.samples

    def get_samples(self) -> Tensor:
        if not self.is_fitted or self.samples is None:
            raise RuntimeError("run() must be called before requesting samples")
        return self.samples.clone()

    def get_theta_samples(self, *, n_samples: Optional[int] = None) -> Tensor:
        samples = self.get_samples()
        theta = samples[:, : self.parameter_prior.spec.dim_theta]
        if n_samples is not None and int(n_samples) < theta.shape[0]:
            indices = torch.randperm(theta.shape[0], device=theta.device)[: int(n_samples)]
            return theta.index_select(0, indices)
        return theta

    def get_samples_numpy(self) -> np.ndarray:
        return self.get_samples().detach().cpu().numpy()

    def summary_dict(self) -> dict[str, Any]:
        samples = self.get_samples()
        samples_np = samples.detach().cpu().numpy()
        theta_np = samples[:, : self.parameter_prior.spec.dim_theta].detach().cpu().numpy()
        if self.sampler is not None:
            map_state = self.sampler.get_maximum_posterior_sample().detach().cpu().numpy().reshape(-1)
        else:
            map_state = samples_np[0]
        return {
            "mean": np.mean(theta_np, axis=0),
            "std": np.std(theta_np, axis=0),
            "median": np.median(theta_np, axis=0),
            "ci_lower": np.percentile(theta_np, 2.5, axis=0),
            "ci_upper": np.percentile(theta_np, 97.5, axis=0),
            "map": map_state[: self.parameter_prior.spec.dim_theta],
            "state_mean": np.mean(samples_np, axis=0),
            "state_std": np.std(samples_np, axis=0),
            "state_map": map_state,
            "log_evidence": self.log_evidence,
        }
