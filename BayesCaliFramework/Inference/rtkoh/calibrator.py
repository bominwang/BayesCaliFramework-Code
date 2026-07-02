# -*- coding: utf-8 -*-
"""TMCMC inference for RTKOH."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch

from BayesCaliFramework.Discrepancy.rtkoh_discrepancy import RTKOHDiscrepancy

from ..tmcmc import TransitionalMCMC
from ..tmcmc_pseudo_marginal import CorrelatedPseudoMarginalTMCMC
from .likelihood import RTKOHCalibrationLikelihood, RTKOHPseudoMarginalCalibrationLikelihood
from .prior import RTKOHBasePrior

Tensor = torch.Tensor


@dataclass
class RTKOHResult:
    samples: Tensor
    log_evidence: float
    geometry_update: dict[str, Any]
    sampler: Any


class RTKOHCalibrator:
    """TMCMC sampler for theta-only stochastic-identifiability RTKOH."""

    def __init__(self, *, model: RTKOHDiscrepancy) -> None:
        if not model.is_fitted:
            raise ValueError("RTKOHDiscrepancy must be fitted before inference")
        self.model = model
        self.device = model.device
        self.samples: Optional[Tensor] = None
        self.log_evidence: Optional[float] = None
        self.geometry_history: list[dict[str, Any]] = []
        self.result: Optional[RTKOHResult] = None
        self._posterior_stats_cache: Optional[dict[str, Any]] = None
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
        geometry_update_samples: Optional[int] = None,
        resampling_method: str = "systematic",
        proposal_type: str = "hybrid_mixture",
        mixture_max_components: Optional[int] = None,
        mixture_dirichlet_concentration: float = 1.0,
        mixture_em_steps: int = 12,
        mixture_min_component_ess: Optional[float] = None,
        mixture_covariance_shrinkage: float = 0.08,
        mixture_df: float = 7.0,
        mixture_defensive_weight: Optional[float] = None,
        mixture_local_scale: float = 0.35,
        mixture_independent_probability: float = 0.5,
        likelihood_mode: str = "deterministic",
        pseudo_marginal_samples: int = 16,
        pseudo_marginal_auxiliary_correlation: float = 0.99,
        stage_callback: Optional[Any] = None,
    ) -> Tensor:
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)

        init_samples = self.model.sample_base_prior(n_particles, seed=seed)
        mode = str(likelihood_mode).strip().lower()
        if mode in {"deterministic", "quadrature", "finite_mixture", "finite-mixture"}:
            sampler = TransitionalMCMC(
                initial_beta=initial_beta,
                target_cov=target_cov,
                adapt_beta=adapt_beta,
                verbose=verbose,
                device=self.device,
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
            likelihood_adapter: Any = RTKOHCalibrationLikelihood(self.model)
        elif mode in {"pseudo_marginal", "pseudo-marginal", "correlated_pseudo_marginal", "correlated-pseudo-marginal", "marginal"}:
            sampler = CorrelatedPseudoMarginalTMCMC(
                initial_beta=initial_beta,
                target_cov=target_cov,
                adapt_beta=adapt_beta,
                verbose=verbose,
                device=self.device,
                resampling_method=resampling_method,  # type: ignore[arg-type]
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
                auxiliary_correlation=pseudo_marginal_auxiliary_correlation,
            )
            likelihood_adapter = RTKOHPseudoMarginalCalibrationLikelihood(
                self.model,
                n_likelihood_samples=pseudo_marginal_samples,
            )
        else:
            raise ValueError(
                "likelihood_mode must be 'deterministic' or 'pseudo_marginal' "
                f"(got {likelihood_mode!r})"
            )
        samples = sampler.sample(
            likelihood=likelihood_adapter,
            prior=RTKOHBasePrior(self.model),
            init_samples=init_samples,
            n_mh_steps=n_mh_steps,
            stage_callback=stage_callback,
        )
        log_evidence = float(sampler.get_log_evidence())
        geometry_update = self.model.update_geometry_from_posterior(
            samples,
            max_samples=geometry_update_samples,
            seed=seed,
        )
        geometry_update["inference_likelihood_mode"] = mode
        if mode not in {"deterministic", "quadrature", "finite_mixture", "finite-mixture"}:
            geometry_update["pseudo_marginal_samples"] = int(pseudo_marginal_samples)
            geometry_update["pseudo_marginal_auxiliary_correlation"] = float(pseudo_marginal_auxiliary_correlation)
        self.samples = samples
        self.log_evidence = log_evidence
        self.geometry_history = [geometry_update]
        self._posterior_stats_cache = None
        self.result = RTKOHResult(
            samples=samples,
            log_evidence=log_evidence,
            geometry_update=geometry_update,
            sampler=sampler,
        )
        self.is_fitted = True
        return self.get_samples()

    def _require_fit(self) -> None:
        if not self.is_fitted or self.samples is None:
            raise RuntimeError("run() must be called before requesting samples")

    def get_samples(self) -> Tensor:
        self._require_fit()
        assert self.samples is not None
        return self.samples

    def get_theta_samples(self, *, n_samples: Optional[int] = None) -> Tensor:
        self._require_fit()
        assert self.samples is not None
        theta = self.samples[:, : self.model.dim_theta]
        if n_samples is not None and n_samples < theta.shape[0]:
            indices = torch.randperm(theta.shape[0], device=theta.device)[: int(n_samples)]
            theta = theta.index_select(0, indices)
        return theta

    def get_weight_samples(self) -> Tensor:
        self._require_fit()
        assert self.samples is not None
        return self.model.physical_weights_from_state(self.samples)

    def get_geometry_history(self) -> list[dict[str, Any]]:
        return list(self.geometry_history)

    def get_posterior_stats(self) -> dict[str, Any]:
        self._require_fit()
        if self._posterior_stats_cache is not None:
            return self._posterior_stats_cache
        assert self.samples is not None
        comps = self.model.components(self.samples, include_delta=False)
        theta_np = comps["theta"].detach().cpu().numpy()
        log_like_np = comps["observation_log_likelihood"].detach().cpu().numpy().reshape(-1)
        rank_np = comps["tangent_rank"].detach().cpu().numpy().reshape(-1)
        rank_min_np = comps["tangent_rank_min"].detach().cpu().numpy().reshape(-1)
        cond_np = comps["geometry_condition_number"].detach().cpu().numpy().reshape(-1)
        deficient_np = comps["rank_deficient_fraction"].detach().cpu().numpy().reshape(-1)
        mc_error_np = comps["tangent_projection_mc_error"].detach().cpu().numpy().reshape(-1)
        qmc_rank_np = comps["tangent_qmc_rank"].detach().cpu().numpy().reshape(-1)
        qmc_tail_np = comps["tangent_qmc_tail_fraction"].detach().cpu().numpy().reshape(-1)
        s_prefix_np = comps["log_likelihood_s_prefix_delta"].detach().cpu().numpy().reshape(-1)
        adaptive_delta_np = comps["adaptive_loglik_delta"].detach().cpu().numpy().reshape(-1)
        adaptive_s_np = comps["adaptive_tangent_samples"].detach().cpu().numpy().reshape(-1)
        adaptive_t_np = comps["adaptive_sigma2_points"].detach().cpu().numpy().reshape(-1)
        sigma2_mean_np = comps["sigma2_posterior_mean"].detach().cpu().numpy().reshape(-1)
        sigma2_std_np = comps["sigma2_posterior_std"].detach().cpu().numpy().reshape(-1)
        result = {
            "theta_mean": np.mean(theta_np, axis=0),
            "theta_std": np.std(theta_np, axis=0),
            "theta_median": np.median(theta_np, axis=0),
            "theta_ci_lower": np.percentile(theta_np, 2.5, axis=0),
            "theta_ci_upper": np.percentile(theta_np, 97.5, axis=0),
            "lengthscale": self.model.lengthscale.detach().cpu().numpy() if self.model.lengthscale is not None else None,
            "lengthscale_coordinate_system": "unit_box" if self.model.standardize_discrepancy_inputs else "physical",
            "input_standardization": {
                "enabled": bool(self.model.standardize_discrepancy_inputs),
                "offset": self.model.input_offset.detach().cpu().numpy() if self.model.input_offset is not None else None,
                "scale": self.model.input_scale.detach().cpu().numpy() if self.model.input_scale is not None else None,
            },
            "outputscale": float(self.model.outputscale.detach().cpu().item()) if self.model.outputscale is not None else None,
            "outputscale_semantics": "inverse-gamma prior mean for sigma_delta2",
            "sigma2_prior_alpha": float(self.model.sigma2_prior_alpha),
            "sigma2_prior_beta": float(self.model.sigma2_prior_beta.detach().cpu().item()) if self.model.sigma2_prior_beta is not None else None,
            "sigma2_quadrature_points": int(self.model.sigma2_quadrature_points),
            "adaptive_mixture": bool(self.model.adaptive_mixture),
            "adaptive_loglik_tol": float(self.model.adaptive_loglik_tol),
            "sigma2_posterior_mean_mean": float(np.mean(sigma2_mean_np)),
            "sigma2_posterior_mean_std": float(np.std(sigma2_mean_np)),
            "sigma2_posterior_std_mean": float(np.mean(sigma2_std_np)),
            "projection_points": int(self.model.weight_dim),
            "geometry_component_count_mean": float(np.mean(adaptive_s_np)),
            "observation_log_likelihood_mean": float(np.mean(log_like_np)),
            "observation_log_likelihood_std": float(np.std(log_like_np)),
            "tangent_rank_mean": float(np.mean(rank_np)),
            "tangent_rank_min_mean": float(np.mean(rank_min_np)),
            "rank_deficient_fraction_mean": float(np.mean(deficient_np)),
            "geometry_condition_number_mean": float(np.mean(cond_np)),
            "tangent_projection_mc_error_mean": float(np.mean(mc_error_np)),
            "tangent_projection_mc_error_std": float(np.std(mc_error_np)),
            "tangent_qmc_rank_mean": float(np.mean(qmc_rank_np)),
            "tangent_qmc_tail_fraction_mean": float(np.mean(qmc_tail_np)),
            "log_likelihood_s_prefix_delta_mean": float(np.nanmean(s_prefix_np)),
            "log_likelihood_s_prefix_delta_max": float(np.nanmax(s_prefix_np)),
            "adaptive_loglik_delta_mean": float(np.nanmean(adaptive_delta_np)),
            "adaptive_loglik_delta_max": float(np.nanmax(adaptive_delta_np)),
            "adaptive_tangent_samples_mean": float(np.mean(adaptive_s_np)),
            "adaptive_sigma2_points_mean": float(np.mean(adaptive_t_np)),
            "log_evidence": self.log_evidence,
            "geometry_history": self.geometry_history,
            "inference_likelihood_mode": (
                self.geometry_history[-1].get("inference_likelihood_mode", "deterministic")
                if self.geometry_history
                else "deterministic"
            ),
            "pseudo_marginal_samples": (
                self.geometry_history[-1].get("pseudo_marginal_samples")
                if self.geometry_history
                else None
            ),
            "pseudo_marginal_auxiliary_correlation": (
                self.geometry_history[-1].get("pseudo_marginal_auxiliary_correlation")
                if self.geometry_history
                else None
            ),
        }
        self._posterior_stats_cache = result
        return result

    def get_history(self) -> dict[str, Any]:
        self._require_fit()
        assert self.result is not None
        return {
            "geometry_history": self.geometry_history,
            "log_evidence": self.log_evidence,
            "sample_history": self.result.sampler.get_history(),
        }
