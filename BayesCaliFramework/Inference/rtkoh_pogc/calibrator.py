# -*- coding: utf-8 -*-
"""TMCMC calibrator for hierarchical POGC-RTKOH."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch

from ..tmcmc import TransitionalMCMC
from .likelihood import RTKOHPOGCLikelihood
from .prior import RTKOHPOGCParameterPrior

Tensor = torch.Tensor


class _RTKOHPOGCLikelihoodAdapter:
    def __init__(self, likelihood: RTKOHPOGCLikelihood) -> None:
        self.likelihood = likelihood

    def log_pdf(self, state: Tensor) -> Tensor:
        output = self.likelihood.log_likelihood_batch(
            state.to(dtype=torch.float64, device=self.likelihood.device),
        )
        return output.to(dtype=state.dtype, device=state.device)


class _RTKOHPOGCPriorAdapter:
    def __init__(self, prior: RTKOHPOGCParameterPrior) -> None:
        self.prior = prior

    def log_pdf(self, state: Tensor) -> Tensor:
        return self.prior.log_prob_torch(state).reshape(-1, 1)


@dataclass
class RTKOHPOGCCalibrationResult:
    samples: Tensor
    log_evidence: Optional[float]
    geometry_update: dict[str, Any]
    sampler: TransitionalMCMC


class RTKOHPOGCCalibrator:
    """TMCMC sampler over ``[theta, log(sigma_delta^2)]``."""

    def __init__(
        self,
        *,
        likelihood: RTKOHPOGCLikelihood,
        parameter_prior: RTKOHPOGCParameterPrior,
    ) -> None:
        self.likelihood = likelihood
        self.parameter_prior = parameter_prior
        self.samples: Optional[Tensor] = None
        self.log_evidence: Optional[float] = None
        self.geometry_history: list[dict[str, Any]] = []
        self.sampler: Optional[TransitionalMCMC] = None
        self.result: Optional[RTKOHPOGCCalibrationResult] = None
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
        resampling_method: str = "systematic",
        mixture_max_components: Optional[int] = None,
        mixture_dirichlet_concentration: float = 1.0,
        mixture_em_steps: int = 12,
        mixture_min_component_ess: Optional[float] = None,
        mixture_covariance_shrinkage: float = 0.08,
        mixture_df: float = 7.0,
        mixture_defensive_weight: Optional[float] = None,
        mixture_local_scale: float = 0.35,
        mixture_independent_probability: float = 0.5,
        geometry_update_samples: Optional[int] = None,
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
            resampling_method=resampling_method,
            proposal_type=proposal_type,  # type: ignore[arg-type]
            mixture_max_components=mixture_max_components,
            mixture_dirichlet_concentration=mixture_dirichlet_concentration,
            mixture_em_steps=mixture_em_steps,
            mixture_min_component_ess=mixture_min_component_ess,
            mixture_covariance_shrinkage=mixture_covariance_shrinkage,
            mixture_df=mixture_df,
            mixture_defensive_weight=mixture_defensive_weight,
            mixture_local_scale=mixture_local_scale,
            mixture_independent_probability=mixture_independent_probability,
        )
        self.samples = self.sampler.sample(
            likelihood=_RTKOHPOGCLikelihoodAdapter(self.likelihood),
            prior=_RTKOHPOGCPriorAdapter(self.parameter_prior),
            init_samples=init_samples,
            n_mh_steps=n_mh_steps,
        )
        self.log_evidence = float(self.sampler.get_log_evidence())
        theta_samples = self.samples[:, : self.parameter_prior.dim_theta]
        geometry_update = self.likelihood.discrepancy.update_geometry_from_posterior(
            theta_samples,
            max_samples=geometry_update_samples,
            seed=seed,
        )
        sigma_prior_name = self.parameter_prior.sigma_delta2_prior.metadata().prior
        geometry_update["outer_state"] = "[theta, log_sigma_delta2]"
        geometry_update["amplitude_treatment"] = f"hierarchical_{sigma_prior_name}_sigma_delta2"
        self.geometry_history = [geometry_update]
        self.result = RTKOHPOGCCalibrationResult(
            samples=self.samples,
            log_evidence=self.log_evidence,
            geometry_update=geometry_update,
            sampler=self.sampler,
        )
        self.is_fitted = True
        return self.get_samples()

    def _require_fit(self) -> None:
        if not self.is_fitted or self.samples is None:
            raise RuntimeError("run() must be called before requesting posterior samples")

    def get_samples(self) -> Tensor:
        self._require_fit()
        assert self.samples is not None
        return self.samples.clone()

    def get_theta_samples(self, *, n_samples: Optional[int] = None) -> Tensor:
        samples = self.get_samples()
        theta = samples[:, : self.parameter_prior.dim_theta]
        if n_samples is not None and int(n_samples) < theta.shape[0]:
            indices = torch.randperm(theta.shape[0], device=theta.device)[: int(n_samples)]
            theta = theta.index_select(0, indices)
        return theta

    def get_theta_samples_numpy(self) -> np.ndarray:
        return self.get_theta_samples().detach().cpu().numpy()

    def get_sigma_delta2_samples(self) -> Tensor:
        samples = self.get_samples()
        return torch.exp(samples[:, self.parameter_prior.dim_theta])

    def get_sigma_delta2_samples_numpy(self) -> np.ndarray:
        return self.get_sigma_delta2_samples().detach().cpu().numpy()

    def sigma_delta2_median(self) -> Tensor:
        return torch.median(self.get_sigma_delta2_samples()).to(
            dtype=self.likelihood.dtype,
            device=self.likelihood.device,
        )

    def get_geometry_history(self) -> list[dict[str, Any]]:
        return list(self.geometry_history)

    def summary_dict(self) -> dict[str, Any]:
        self._require_fit()
        if self.sampler is None:
            raise RuntimeError("run() must be called before requesting a posterior summary")
        theta = self.get_theta_samples().detach().cpu().numpy()
        sigma_delta2 = self.get_sigma_delta2_samples().detach().cpu().numpy()
        map_state = self.sampler.get_maximum_posterior_sample().detach().cpu().numpy().reshape(-1)
        return {
            "theta_mean": np.mean(theta, axis=0),
            "theta_std": np.std(theta, axis=0),
            "theta_median": np.median(theta, axis=0),
            "theta_ci_lower": np.percentile(theta, 2.5, axis=0),
            "theta_ci_upper": np.percentile(theta, 97.5, axis=0),
            "theta_map": map_state[: self.parameter_prior.dim_theta],
            "sigma_delta2_mean": float(np.mean(sigma_delta2)),
            "sigma_delta2_std": float(np.std(sigma_delta2)),
            "sigma_delta2_median": float(np.median(sigma_delta2)),
            "sigma_delta2_ci_lower": float(np.percentile(sigma_delta2, 2.5)),
            "sigma_delta2_ci_upper": float(np.percentile(sigma_delta2, 97.5)),
            "sigma_delta2_map": float(np.exp(map_state[self.parameter_prior.dim_theta])),
            "log_evidence": self.log_evidence,
        }
