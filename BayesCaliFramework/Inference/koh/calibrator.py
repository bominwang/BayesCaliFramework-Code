# -*- coding: utf-8 -*-
"""TMCMC calibrator for modular KOH theta posterior."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch

from ..prior import PriorConfig, ThetaPrior
from ..tmcmc import TransitionalMCMC
from .likelihood import KOHCalibrationLikelihood

Tensor = torch.Tensor


class _KOHLikelihoodAdapter:
    def __init__(self, likelihood: KOHCalibrationLikelihood) -> None:
        self.likelihood = likelihood

    def log_pdf(self, theta: Tensor) -> Tensor:
        output = self.likelihood.log_likelihood_batch(
            theta.to(dtype=torch.float64, device=self.likelihood.device),
        )
        return output.to(dtype=theta.dtype, device=theta.device)


class _ThetaPriorAdapter:
    def __init__(self, prior: ThetaPrior) -> None:
        self.prior = prior

    def log_pdf(self, theta: Tensor) -> Tensor:
        return self.prior.log_prob_torch(theta).reshape(-1, 1)


@dataclass
class KOHPosteriorSummary:
    mean: np.ndarray
    std: np.ndarray
    median: np.ndarray
    ci_lower: np.ndarray
    ci_upper: np.ndarray
    map: np.ndarray
    log_evidence: Optional[float]


class KOHCalibrator:
    """TMCMC sampler for the modular KOH calibration parameter posterior."""

    def __init__(
        self,
        *,
        likelihood: KOHCalibrationLikelihood,
        theta_prior: ThetaPrior | list[PriorConfig],
    ) -> None:
        self.likelihood = likelihood
        self.theta_prior = theta_prior if isinstance(theta_prior, ThetaPrior) else ThetaPrior(theta_prior)
        self.samples: Optional[Tensor] = None
        self.log_evidence: Optional[float] = None
        self.sampler: Optional[TransitionalMCMC] = None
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

        init_samples = self.theta_prior.sample_torch(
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
            likelihood=_KOHLikelihoodAdapter(self.likelihood),
            prior=_ThetaPriorAdapter(self.theta_prior),
            init_samples=init_samples,
            n_mh_steps=n_mh_steps,
        )
        self.log_evidence = self.sampler.get_log_evidence()
        self.is_fitted = True
        return self.samples

    def get_samples(self) -> Tensor:
        if not self.is_fitted or self.samples is None:
            raise RuntimeError("Please run run() before requesting posterior samples")
        return self.samples.clone()

    def get_samples_numpy(self) -> np.ndarray:
        return self.get_samples().detach().cpu().numpy()

    def summary(self) -> KOHPosteriorSummary:
        if not self.is_fitted or self.samples is None or self.sampler is None:
            raise RuntimeError("Please run run() before requesting a posterior summary")
        samples = self.samples.detach().cpu().numpy()
        map_sample = self.sampler.get_maximum_posterior_sample().detach().cpu().numpy().reshape(-1)
        return KOHPosteriorSummary(
            mean=np.mean(samples, axis=0),
            std=np.std(samples, axis=0),
            median=np.median(samples, axis=0),
            ci_lower=np.percentile(samples, 2.5, axis=0),
            ci_upper=np.percentile(samples, 97.5, axis=0),
            map=map_sample,
            log_evidence=self.log_evidence,
        )

    def summary_dict(self) -> dict[str, Any]:
        summary = self.summary()
        return {
            "mean": summary.mean,
            "std": summary.std,
            "median": summary.median,
            "ci_lower": summary.ci_lower,
            "ci_upper": summary.ci_upper,
            "map": summary.map,
            "log_evidence": summary.log_evidence,
        }
