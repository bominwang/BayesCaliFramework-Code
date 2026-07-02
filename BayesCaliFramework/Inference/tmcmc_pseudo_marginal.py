# -*- coding: utf-8 -*-
"""Correlated pseudo-marginal TMCMC.

This sampler keeps the original theta-only TMCMC implementation untouched.
It runs TMCMC on the extended state ``(theta, U)``, where ``U`` denotes the
random numbers used by a positive unbiased likelihood estimator.  The
auxiliary proposal is delegated to the likelihood object and is assumed to be
reversible with respect to its base law, so the MH ratio only needs the
estimated likelihood ratio and the theta proposal correction.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, Literal, Optional, Tuple

import torch

from .tmcmc import (
    _adaptive_beta,
    _calculate_effective_sample_size,
    _calculate_next_annealing_parameter,
    _calculate_plausible_weights,
    _calculate_weighted_covariance,
    _fit_sparse_student_t_mixture,
    _resample_particles,
)


def _clone_auxiliary(auxiliary: Any) -> Any:
    if torch.is_tensor(auxiliary):
        return auxiliary.clone()
    if isinstance(auxiliary, dict):
        return {key: _clone_auxiliary(value) for key, value in auxiliary.items()}
    if isinstance(auxiliary, tuple):
        return tuple(_clone_auxiliary(value) for value in auxiliary)
    if isinstance(auxiliary, list):
        return [_clone_auxiliary(value) for value in auxiliary]
    return auxiliary


def _index_auxiliary(auxiliary: Any, indices: torch.Tensor) -> Any:
    if torch.is_tensor(auxiliary):
        return auxiliary.index_select(0, indices)
    if isinstance(auxiliary, dict):
        return {key: _index_auxiliary(value, indices) for key, value in auxiliary.items()}
    if isinstance(auxiliary, tuple):
        return tuple(_index_auxiliary(value, indices) for value in auxiliary)
    if isinstance(auxiliary, list):
        return [_index_auxiliary(value, indices) for value in auxiliary]
    raise TypeError("auxiliary state must be a tensor, dict, tuple, or list of tensors")


def _update_auxiliary(current: Any, proposal: Any, accept_mask: torch.Tensor) -> Any:
    if torch.is_tensor(current):
        updated = current.clone()
        updated[accept_mask] = proposal[accept_mask]
        return updated
    if isinstance(current, dict):
        return {
            key: _update_auxiliary(current[key], proposal[key], accept_mask)
            for key in current.keys()
        }
    if isinstance(current, tuple):
        return tuple(
            _update_auxiliary(current_item, proposal_item, accept_mask)
            for current_item, proposal_item in zip(current, proposal)
        )
    if isinstance(current, list):
        return [
            _update_auxiliary(current_item, proposal_item, accept_mask)
            for current_item, proposal_item in zip(current, proposal)
        ]
    raise TypeError("auxiliary state must be a tensor, dict, tuple, or list of tensors")


def _metropolis_hastings_step_pseudo_marginal(
    current_samples: torch.Tensor,
    current_auxiliary: Any,
    current_log_likelihood: torch.Tensor,
    *,
    likelihood: Any,
    log_prior_func: Callable[[torch.Tensor], torch.Tensor],
    phi: float,
    covariance: torch.Tensor,
    n_steps: int,
    device: torch.device,
    auxiliary_correlation: float,
) -> Tuple[torch.Tensor, Any, torch.Tensor, float, torch.Tensor]:
    n_samples, n_dim = current_samples.shape
    dtype = current_samples.dtype

    log_prior_current = log_prior_func(current_samples)
    log_posterior_current = log_prior_current + phi * current_log_likelihood

    try:
        proposal_dist = torch.distributions.MultivariateNormal(
            loc=torch.zeros(n_dim, device=device, dtype=dtype),
            covariance_matrix=covariance,
        )
    except RuntimeError:
        covariance = covariance + torch.eye(n_dim, device=device, dtype=dtype) * 1e-6
        proposal_dist = torch.distributions.MultivariateNormal(
            loc=torch.zeros(n_dim, device=device, dtype=dtype),
            covariance_matrix=covariance,
        )

    samples = current_samples.clone()
    auxiliary = _clone_auxiliary(current_auxiliary)
    log_likelihood_current = current_log_likelihood.clone()
    n_accepts = 0

    for _ in range(max(0, int(n_steps))):
        proposals = samples + proposal_dist.sample((n_samples,))
        auxiliary_proposal = likelihood.propose_auxiliary(
            auxiliary,
            correlation=auxiliary_correlation,
        )
        log_likelihood_proposal = likelihood.log_pdf(proposals, auxiliary_proposal)
        if log_likelihood_proposal.dim() == 1:
            log_likelihood_proposal = log_likelihood_proposal.reshape(-1, 1)
        log_prior_proposal = log_prior_func(proposals)
        log_posterior_proposal = log_prior_proposal + phi * log_likelihood_proposal

        log_alpha = log_posterior_proposal - log_posterior_current
        log_u = torch.log(torch.rand(n_samples, 1, device=device, dtype=dtype))
        accept_mask = (log_alpha > log_u).flatten()

        samples[accept_mask] = proposals[accept_mask]
        auxiliary = _update_auxiliary(auxiliary, auxiliary_proposal, accept_mask)
        log_likelihood_current[accept_mask] = log_likelihood_proposal[accept_mask]
        log_posterior_current[accept_mask] = log_posterior_proposal[accept_mask]
        n_accepts += int(accept_mask.sum().item())

    total = max(1, int(n_steps) * n_samples)
    return samples, auxiliary, log_likelihood_current, n_accepts / total, log_posterior_current


def _hybrid_mixture_metropolis_hastings_step_pseudo_marginal(
    current_samples: torch.Tensor,
    current_auxiliary: Any,
    current_log_likelihood: torch.Tensor,
    *,
    likelihood: Any,
    log_prior_func: Callable[[torch.Tensor], torch.Tensor],
    phi: float,
    proposal: Any,
    n_steps: int,
    device: torch.device,
    independent_probability: float,
    auxiliary_correlation: float,
) -> Tuple[torch.Tensor, Any, torch.Tensor, float, torch.Tensor, Dict[str, float]]:
    n_samples, _ = current_samples.shape
    dtype = current_samples.dtype

    log_prior_current = log_prior_func(current_samples)
    log_posterior_current = log_prior_current + phi * current_log_likelihood
    log_q_current = proposal.log_prob(current_samples)

    samples = current_samples.clone()
    auxiliary = _clone_auxiliary(current_auxiliary)
    log_likelihood_current = current_log_likelihood.clone()
    n_accepts = 0
    n_independent = 0
    n_independent_accepts = 0
    n_local = 0
    n_local_accepts = 0
    p_ind = min(max(float(independent_probability), 0.0), 1.0)

    for _ in range(max(0, int(n_steps))):
        is_independent = torch.rand((), device=device, dtype=dtype).item() < p_ind
        if is_independent:
            proposals = proposal.sample_independent(n_samples)
            log_q_proposal = proposal.log_prob(proposals)
            n_independent += n_samples
        else:
            proposals = proposal.sample_random_walk(samples)
            log_q_proposal = proposal.log_prob(proposals)
            n_local += n_samples

        auxiliary_proposal = likelihood.propose_auxiliary(
            auxiliary,
            correlation=auxiliary_correlation,
        )
        log_likelihood_proposal = likelihood.log_pdf(proposals, auxiliary_proposal)
        if log_likelihood_proposal.dim() == 1:
            log_likelihood_proposal = log_likelihood_proposal.reshape(-1, 1)
        log_prior_proposal = log_prior_func(proposals)
        log_posterior_proposal = log_prior_proposal + phi * log_likelihood_proposal

        if is_independent:
            log_alpha = log_posterior_proposal - log_posterior_current + log_q_current - log_q_proposal
        else:
            log_alpha = log_posterior_proposal - log_posterior_current

        log_u = torch.log(torch.rand(n_samples, 1, device=device, dtype=dtype))
        accept_mask = (log_alpha > log_u).flatten()
        accepted = int(accept_mask.sum().item())

        samples[accept_mask] = proposals[accept_mask]
        auxiliary = _update_auxiliary(auxiliary, auxiliary_proposal, accept_mask)
        log_likelihood_current[accept_mask] = log_likelihood_proposal[accept_mask]
        log_posterior_current[accept_mask] = log_posterior_proposal[accept_mask]
        log_q_current[accept_mask] = log_q_proposal[accept_mask]

        n_accepts += accepted
        if is_independent:
            n_independent_accepts += accepted
        else:
            n_local_accepts += accepted

    total_moves = max(1, int(n_steps) * n_samples)
    diagnostics = {
        "independent_acceptance_rate": float(n_independent_accepts / max(1, n_independent)),
        "local_acceptance_rate": float(n_local_accepts / max(1, n_local)),
        "independent_move_fraction": float(n_independent / total_moves),
    }
    return (
        samples,
        auxiliary,
        log_likelihood_current,
        n_accepts / total_moves,
        log_posterior_current,
        diagnostics,
    )


class CorrelatedPseudoMarginalTMCMC:
    """TMCMC on an extended pseudo-marginal state ``(theta, U)``."""

    def __init__(
        self,
        initial_beta: float = 0.2,
        target_cov: float = 1.0,
        adapt_beta: bool = True,
        verbose: bool = False,
        device: Optional[torch.device] = None,
        resampling_method: Literal["systematic", "stratified", "multinomial"] = "systematic",
        proposal_type: Literal["global_gaussian", "hybrid_mixture"] = "hybrid_mixture",
        mixture_max_components: Optional[int] = None,
        mixture_dirichlet_concentration: float = 1.0,
        mixture_em_steps: int = 12,
        mixture_min_component_ess: Optional[float] = None,
        mixture_covariance_shrinkage: float = 0.08,
        mixture_df: float = 7.0,
        mixture_defensive_weight: Optional[float] = None,
        mixture_local_scale: float = 0.35,
        mixture_independent_probability: float = 0.5,
        mixture_jitter: float = 1e-8,
        auxiliary_correlation: float = 0.99,
    ) -> None:
        self.device = device if device is not None else torch.device("cpu")
        self.initial_beta = float(initial_beta)
        self.target_cov = float(target_cov)
        self.adapt_beta = bool(adapt_beta)
        self.verbose = bool(verbose)
        if resampling_method not in {"systematic", "stratified", "multinomial"}:
            raise ValueError("resampling_method must be 'systematic', 'stratified', or 'multinomial'")
        self.resampling_method = resampling_method
        if proposal_type not in {"global_gaussian", "hybrid_mixture"}:
            raise ValueError("proposal_type must be 'global_gaussian' or 'hybrid_mixture'")
        self.proposal_type = proposal_type
        self.mixture_max_components = mixture_max_components
        self.mixture_dirichlet_concentration = float(mixture_dirichlet_concentration)
        self.mixture_em_steps = int(mixture_em_steps)
        self.mixture_min_component_ess = mixture_min_component_ess
        self.mixture_covariance_shrinkage = float(mixture_covariance_shrinkage)
        self.mixture_df = float(mixture_df)
        self.mixture_defensive_weight = mixture_defensive_weight
        self.mixture_local_scale = float(mixture_local_scale)
        self.mixture_independent_probability = float(mixture_independent_probability)
        self.mixture_jitter = float(mixture_jitter)
        self.auxiliary_correlation = min(max(float(auxiliary_correlation), 0.0), 0.999999)

        self.phi = 0.0
        self.beta = self.initial_beta
        self.n_samples: Optional[int] = None
        self.n_dim: Optional[int] = None
        self.n_stages = 0

        self._likelihood = None
        self._log_prior_func = None

        self.samples_history = None
        self.map_result = None
        self.phi_history = [0.0]
        self.beta_history = [self.initial_beta]
        self.acceptance_rate_history = []
        self.ess_history = []
        self.resampled_unique_history = []
        self.stage_diagnostics_history = []
        self.proposal_diagnostics_history = []
        self.evidence_history = []

    def _log_likelihood(self, theta: torch.Tensor, auxiliary: Any) -> torch.Tensor:
        log_lik = self._likelihood.log_pdf(theta, auxiliary)
        if log_lik.dim() == 1:
            log_lik = log_lik.reshape(-1, 1)
        return log_lik

    def _log_prior(self, theta: torch.Tensor) -> torch.Tensor:
        log_prior = self._log_prior_func(theta)
        if log_prior.dim() == 1:
            log_prior = log_prior.reshape(-1, 1)
        return log_prior

    def sample(
        self,
        likelihood: Any,
        prior: Any,
        init_samples: torch.Tensor,
        n_mh_steps: int = 20,
        stage_callback: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> torch.Tensor:
        if not hasattr(likelihood, "sample_auxiliary"):
            raise TypeError("pseudo-marginal likelihood must implement sample_auxiliary(n_particles)")
        if not hasattr(likelihood, "propose_auxiliary"):
            raise TypeError("pseudo-marginal likelihood must implement propose_auxiliary(auxiliary, correlation=...)")

        init_samples = init_samples.to(self.device)
        self._likelihood = likelihood
        self._log_prior_func = prior.log_pdf
        self.n_samples, self.n_dim = init_samples.shape

        self.samples_history = [init_samples.clone()]
        current_samples = init_samples.clone()
        current_auxiliary = likelihood.sample_auxiliary(self.n_samples)
        current_log_likelihood = self._log_likelihood(current_samples, current_auxiliary)
        log_posterior = self._log_prior(current_samples) + self.phi * current_log_likelihood

        if not self.verbose:
            print(
                f"PM-TMCMC: {self.n_samples} chains x {self.n_dim} theta dims | "
                f"device: {self.device} | rho_U={self.auxiliary_correlation:.4f}"
            )

        while self.phi < 1.0 - 1e-6:
            self.n_stages += 1
            log_likelihood = current_log_likelihood

            next_phi = _calculate_next_annealing_parameter(
                log_likelihood=log_likelihood,
                current_phi=self.phi,
                target_cov=self.target_cov,
            )
            delta_phi = next_phi - self.phi
            self.phi = next_phi

            weights = _calculate_plausible_weights(log_likelihood=log_likelihood, delta=delta_phi)
            ess = _calculate_effective_sample_size(weights)
            self.ess_history.append(ess)

            log_weights_unnorm = delta_phi * log_likelihood
            log_evidence_increment = (
                torch.log(torch.mean(torch.exp(log_weights_unnorm - log_weights_unnorm.max())))
                + log_weights_unnorm.max()
            )
            self.evidence_history.append(float(log_evidence_increment.item()))

            proposal = None
            proposal_diagnostics: Dict[str, Any] = {"proposal_type": self.proposal_type}
            if self.proposal_type == "hybrid_mixture":
                defensive_weight = self.mixture_defensive_weight
                if defensive_weight is None:
                    defensive_weight = min(0.10, max(0.02, 1.0 / math.sqrt(float(self.n_samples))))
                proposal, proposal_diagnostics = _fit_sparse_student_t_mixture(
                    current_samples,
                    weights,
                    max_components=self.mixture_max_components,
                    dirichlet_concentration=self.mixture_dirichlet_concentration,
                    em_steps=self.mixture_em_steps,
                    min_component_ess=self.mixture_min_component_ess,
                    covariance_shrinkage=self.mixture_covariance_shrinkage,
                    df=self.mixture_df,
                    defensive_weight=float(defensive_weight),
                    local_scale=self.mixture_local_scale,
                    jitter=self.mixture_jitter,
                )

            current_samples, weights, resampled_indices = _resample_particles(
                samples=current_samples,
                weights=weights,
                n_samples=self.n_samples,
                method=self.resampling_method,
            )
            current_auxiliary = _index_auxiliary(current_auxiliary, resampled_indices)
            current_log_likelihood = current_log_likelihood.index_select(0, resampled_indices)
            self.resampled_unique_history.append(int(torch.unique(resampled_indices).numel()))

            if self.proposal_type == "hybrid_mixture" and proposal is not None:
                (
                    current_samples,
                    current_auxiliary,
                    current_log_likelihood,
                    acceptance_rate,
                    log_posterior,
                    move_diagnostics,
                ) = _hybrid_mixture_metropolis_hastings_step_pseudo_marginal(
                    current_samples=current_samples,
                    current_auxiliary=current_auxiliary,
                    current_log_likelihood=current_log_likelihood,
                    likelihood=likelihood,
                    log_prior_func=self._log_prior,
                    phi=self.phi,
                    proposal=proposal,
                    n_steps=n_mh_steps,
                    device=self.device,
                    independent_probability=self.mixture_independent_probability,
                    auxiliary_correlation=self.auxiliary_correlation,
                )
            else:
                covariance = _calculate_weighted_covariance(
                    samples=current_samples,
                    weights=weights,
                    beta=self.beta,
                )
                (
                    current_samples,
                    current_auxiliary,
                    current_log_likelihood,
                    acceptance_rate,
                    log_posterior,
                ) = _metropolis_hastings_step_pseudo_marginal(
                    current_samples=current_samples,
                    current_auxiliary=current_auxiliary,
                    current_log_likelihood=current_log_likelihood,
                    likelihood=likelihood,
                    log_prior_func=self._log_prior,
                    phi=self.phi,
                    covariance=covariance,
                    n_steps=n_mh_steps,
                    device=self.device,
                    auxiliary_correlation=self.auxiliary_correlation,
                )
                move_diagnostics = {}

            proposal_diagnostics.update(move_diagnostics)
            proposal_diagnostics["auxiliary_correlation"] = float(self.auxiliary_correlation)
            self.proposal_diagnostics_history.append(dict(proposal_diagnostics))

            if stage_callback is not None:
                callback_result = stage_callback(
                    {
                        "stage": self.n_stages,
                        "phi": float(self.phi),
                        "delta_phi": float(delta_phi),
                        "ess": float(ess),
                        "acceptance_rate": float(acceptance_rate),
                        "beta": float(self.beta),
                        "resampling_method": self.resampling_method,
                        "resampled_unique": int(self.resampled_unique_history[-1]),
                        "proposal_diagnostics": dict(proposal_diagnostics),
                        "samples": current_samples,
                        "weights": weights,
                        "pseudo_marginal": True,
                    }
                )
                self.stage_diagnostics_history.append({} if callback_result is None else dict(callback_result))
            else:
                self.stage_diagnostics_history.append({})

            self.acceptance_rate_history.append(float(acceptance_rate))
            if self.adapt_beta and self.proposal_type == "global_gaussian" and self.phi < 1.0 - 1e-6:
                self.beta = _adaptive_beta(float(acceptance_rate))

            self.phi_history.append(self.phi)
            self.beta_history.append(self.beta)
            self.samples_history.append(current_samples.clone())

            if not self.verbose:
                progress_bar_length = 50
                progress = int(self.phi * progress_bar_length)
                bar = "#" * progress + "-" * (progress_bar_length - progress)
                prop_text = ""
                if self.proposal_type == "hybrid_mixture":
                    prop_text = f" | K: {proposal_diagnostics.get('mixture_components', 0):2d}"
                print(
                    f"\rPM stage {self.n_stages:3d} | phi: [{bar}] {self.phi * 100:5.1f}% | "
                    f"ESS: {ess:4.0f} | acc: {acceptance_rate:5.1%}{prop_text}",
                    end="",
                    flush=True,
                )
            else:
                print(f"\nPM stage {self.n_stages}")
                print(f"  phi = {self.phi:.6f} (delta = {delta_phi:.6f})")
                print(f"  ESS = {ess:.1f} / {self.n_samples} ({ess / self.n_samples * 100:.1f}%)")
                print(f"  acceptance = {acceptance_rate:.2%}")
                print(f"  auxiliary rho = {self.auxiliary_correlation:.4f}")

        if not self.verbose:
            print()
            avg_acceptance = sum(self.acceptance_rate_history) / max(1, len(self.acceptance_rate_history))
            print(f"[Done] PM stages: {self.n_stages} | avg acceptance: {avg_acceptance:.1%}")

        if log_posterior is None:
            log_posterior = self._log_prior(current_samples) + self.phi * current_log_likelihood
        best_idx = torch.argmax(log_posterior.flatten()).item()
        self.map_result = current_samples[best_idx]
        return self.get_posterior_samples()

    def get_posterior_samples(self) -> torch.Tensor:
        if self.samples_history is None:
            raise ValueError("sample() must be called before requesting posterior samples")
        return self.samples_history[-1]

    def get_maximum_posterior_sample(self) -> torch.Tensor:
        if self.samples_history is None or self.map_result is None:
            raise ValueError("sample() must be called before requesting posterior samples")
        return self.map_result.unsqueeze(0)

    def get_all_samples(self) -> torch.Tensor:
        if self.samples_history is None:
            raise ValueError("sample() must be called before requesting all samples")
        return torch.stack(self.samples_history, dim=0)

    def get_history(self) -> Dict[str, Any]:
        return {
            "phi": torch.tensor(self.phi_history),
            "gamma_history": torch.tensor(self.phi_history),
            "beta": torch.tensor(self.beta_history),
            "acceptance_rate": torch.tensor(self.acceptance_rate_history),
            "ess": torch.tensor(self.ess_history),
            "log_evidence_increment": torch.tensor(self.evidence_history),
            "resampling_method": self.resampling_method,
            "resampled_unique": torch.tensor(self.resampled_unique_history),
            "proposal_type": self.proposal_type,
            "proposal_diagnostics": self.proposal_diagnostics_history,
            "stage_diagnostics": self.stage_diagnostics_history,
            "n_stages": self.n_stages,
            "pseudo_marginal": True,
            "auxiliary_correlation": float(self.auxiliary_correlation),
        }

    def get_log_evidence(self) -> float:
        if len(self.evidence_history) == 0:
            raise ValueError("sample() must be called before requesting log evidence")
        return float(sum(self.evidence_history))

    def to(self, device: torch.device) -> "CorrelatedPseudoMarginalTMCMC":
        self.device = device
        if self.samples_history is not None:
            self.samples_history = [sample.to(device) for sample in self.samples_history]
        if self.map_result is not None:
            self.map_result = self.map_result.to(device)
        return self

