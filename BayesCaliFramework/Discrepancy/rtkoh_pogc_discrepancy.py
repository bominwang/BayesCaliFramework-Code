# -*- coding: utf-8 -*-
"""Probabilistic orthogonal Gaussian closure for RTKOH.

This module implements the Gaussian second-moment closure of the RTKOH
random tangent-space mixture.  The original RTKOH discrepancy is a finite
mixture over conditionally hard-orthogonal GP components.  The closure first
averages the Grassmann-invariant projection correction

    Q_J = h_J H_J^+ h_J^T

under the tangent-space law and then uses the single covariance

    K_PO(theta) = R - E[Q_J].

The resulting likelihood is a Gaussian closure of the random-geometry mixture,
evaluated at a fixed discrepancy variance multiplier.  In the full POGC
wrapper, that multiplier is sampled in the outer TMCMC state as
``log(sigma_delta^2)``; the inherited inverse-gamma quadrature path is not used
for POGC inference.
For high numerical-rank Jacobian covariances, ``geometry_closure='auto'`` keeps
the leading active directions in paired cubature and closes the remaining tail
directions by their second moments inside the projection correction.
"""
from __future__ import annotations

import math
from typing import Any, Optional

import torch

from .gp_kernel import as_2d_points, as_column, symmetrize
from .koh_discrepancy import ConditionalGaussian
from .rtkoh_discrepancy import RTKOHDiscrepancy, _ThetaEval

Tensor = torch.Tensor


class RTKOHGaussianClosureDiscrepancy(RTKOHDiscrepancy):
    """Second-order Gaussian closure of RTKOH's random tangent-space mixture.

    Note: POGC chooses theta-local paired cubature nodes from the numerical
    rank of the Jacobian covariance.  ``tangent_projection_samples`` is not
    used to cap the Gaussian-closure cubature budget.
    """

    GEOMETRY_MODE = "stochastic_identifiability_probabilistic_orthogonal_gaussian_closure"

    def __init__(
        self,
        *,
        geometry_closure: str = "auto",
        geometry_active_rank: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.geometry_closure = str(geometry_closure).strip().lower().replace("-", "_")
        if self.geometry_closure not in {"auto", "full", "active_tail", "active_tail_hybrid"}:
            raise ValueError("geometry_closure must be 'auto', 'full', or 'active_tail'")
        self.geometry_active_rank = None if geometry_active_rank is None else max(1, int(geometry_active_rank))

    @property
    def geometry_theory_label(self) -> str:
        return "second_order_gaussian_closure_of_random_tangent_space_hard_ogp_mixture"

    def _active_rank_limit(self) -> Optional[int]:
        return None if self.geometry_active_rank is None else int(self.geometry_active_rank)

    def _pogc_cubature_draws_for_rank(self, rank: int) -> Tensor:
        """Return the theta-local 2r paired spherical-radial nodes."""
        rank = int(rank)
        if rank < 0:
            raise ValueError("rank must be non-negative")
        if rank == 0:
            return torch.empty((1, 0), dtype=self.dtype, device=self.device)
        if self.tangent_integration_rule != "paired_cubature":
            n_draws = max(2 * rank, int(self.tangent_projection_samples))
            return self._tangent_draws_for_rank(rank, n_draws)
        eye = torch.eye(rank, dtype=self.dtype, device=self.device)
        radius = math.sqrt(float(rank))
        return torch.cat([radius * eye, -radius * eye], dim=0)

    def _jacobian_active_tail_nodes(
        self,
        jac_mean: Tensor,
        jac_cov: Tensor,
    ) -> tuple[Tensor, Optional[Tensor], Tensor, Tensor, Tensor, str]:
        """Return active cubature Jacobians and an optional closed tail covariance."""
        assert self.projection_points is not None
        n_proj = int(self.projection_points.shape[0])
        if not self.include_emulator_gradient_uncertainty:
            samples = jac_mean.reshape(1, n_proj, self.dim_theta)
            zero = torch.zeros((), dtype=self.dtype, device=self.device)
            return samples, None, zero, zero, zero, "deterministic_mean"

        matrix = symmetrize(jac_cov)
        eigvals, eigvecs = torch.linalg.eigh(matrix)
        eigvals = torch.clamp(eigvals, min=0.0)
        order = torch.argsort(eigvals, descending=True)
        eigvals = eigvals.index_select(0, order)
        eigvecs = eigvecs.index_select(1, order)
        max_val = torch.max(eigvals).clamp_min(torch.finfo(self.dtype).eps)
        tol = torch.clamp(max_val, min=1.0) * self.rank_relative_tol
        positive = eigvals > tol
        positive_vals = eigvals[positive]
        positive_vecs = eigvecs[:, positive]
        numerical_rank_int = int(positive_vals.numel())
        numerical_rank = torch.as_tensor(float(numerical_rank_int), dtype=self.dtype, device=self.device)
        if numerical_rank_int == 0:
            samples = jac_mean.reshape(1, n_proj, self.dim_theta)
            zero = torch.zeros((), dtype=self.dtype, device=self.device)
            return samples, None, numerical_rank, zero, zero, "deterministic_mean"

        closure = self.geometry_closure
        active_limit = self._active_rank_limit()
        if closure in {"full", "auto"} or active_limit is None:
            active_rank_int = numerical_rank_int
            closure_used = "full"
        else:
            active_rank_int = min(numerical_rank_int, active_limit)
            closure_used = "active_tail_hybrid" if active_rank_int < numerical_rank_int else "full"

        active_vals = positive_vals[:active_rank_int]
        active_vecs = positive_vecs[:, :active_rank_int]
        if active_rank_int > 0:
            active_factor = active_vecs * torch.sqrt(active_vals).reshape(1, -1)
            draws = self._pogc_cubature_draws_for_rank(active_rank_int)
            samples_flat = jac_mean.reshape(1, -1) + draws @ active_factor.T
        else:
            samples_flat = jac_mean.reshape(1, -1)

        total_energy = torch.sum(positive_vals).clamp_min(torch.finfo(self.dtype).eps)
        if active_rank_int < numerical_rank_int:
            tail_vals = positive_vals[active_rank_int:]
            tail_vecs = positive_vecs[:, active_rank_int:]
            tail_cov = symmetrize((tail_vecs * tail_vals.reshape(1, -1)) @ tail_vecs.T)
            tail_fraction = torch.sum(tail_vals) / total_energy
        else:
            tail_cov = None
            tail_fraction = torch.zeros((), dtype=self.dtype, device=self.device)

        active_rank = torch.as_tensor(float(active_rank_int), dtype=self.dtype, device=self.device)
        return (
            samples_flat.reshape(samples_flat.shape[0], n_proj, self.dim_theta),
            tail_cov,
            numerical_rank,
            active_rank,
            tail_fraction.reshape(()),
            closure_used,
        )

    def _tail_closed_projection_correction_batch(
        self,
        *,
        r_ez: Tensor,
        r_zz: Tensor,
        jacobian_samples: Tensor,
        tail_covariance: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Moment-close inactive Jacobian directions inside Q_J."""
        assert self.projection_weights is not None
        n_proj = int(jacobian_samples.shape[1])
        dim_theta = int(jacobian_samples.shape[2])
        weights_vec = self.projection_weights.reshape(-1)
        weights = weights_vec.reshape(1, -1, 1)
        weighted_j = weights * jacobian_samples
        h = torch.matmul(r_ez.reshape(1, r_ez.shape[0], r_ez.shape[1]), weighted_j)
        c_matrix = symmetrize(weights_vec.reshape(-1, 1) * r_zz * weights_vec.reshape(1, -1))
        r_weighted_j = torch.matmul(r_zz.reshape(1, r_zz.shape[0], r_zz.shape[1]), weighted_j)
        hessian_mean = symmetrize(torch.bmm(weighted_j.transpose(1, 2), r_weighted_j))

        cov4 = symmetrize(tail_covariance).reshape(n_proj, dim_theta, n_proj, dim_theta)
        tail_hessian = torch.einsum("ij,iajb->ab", c_matrix, cov4)
        hessian_bar = symmetrize(hessian_mean + tail_hessian.reshape(1, dim_theta, dim_theta))
        hessian_pinv, ranks, condition, deficient = self._psd_pinv_rank_batch(hessian_bar)
        mean_correction = symmetrize(torch.bmm(torch.bmm(h, hessian_pinv), h.transpose(1, 2)))

        a_matrix = r_ez * weights_vec.reshape(1, -1)
        tail_middle = torch.einsum("sab,iajb->sij", hessian_pinv, cov4)
        tail_correction = torch.matmul(
            torch.matmul(a_matrix.reshape(1, a_matrix.shape[0], a_matrix.shape[1]), tail_middle),
            a_matrix.T.reshape(1, a_matrix.shape[1], a_matrix.shape[0]),
        )
        correction = symmetrize(mean_correction + tail_correction)
        return correction, ranks, condition, deficient

    def _pilot_tangent_projection_samples(self, *, seed: Optional[int]) -> None:
        del seed
        if not self.include_emulator_gradient_uncertainty:
            self.tangent_projection_samples = 1
            self.tangent_projection_pilot = {
                "enabled": False,
                "reason": "emulator_gradient_uncertainty_disabled",
                "selected_samples": 1,
                "max_rank": 0,
                "closure": self.geometry_closure,
            }
            return
        active_limit = self._active_rank_limit()
        self.tangent_projection_pilot = {
            "enabled": False,
            "reason": "theta_local_2r_cubature_rule",
            "pilot_samples": 0,
            "rank_values": [],
            "max_rank": None,
            "active_rank_limit": active_limit,
            "selected_active_rank": "rank_num(Sigma_M(theta))",
            "baseline_samples": "2 * rank_num(Sigma_M(theta))",
            "selected_samples": "theta_local",
            "selected_delta": math.nan,
            "converged": True,
            "closure": self.geometry_closure,
            "tail_closed": bool(active_limit is not None),
        }

    def _clip_projection_correction_to_base(self, base_kernel: Tensor, correction: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Clip average projection strength so 0 <= Qbar <= R numerically."""
        base = symmetrize(base_kernel)
        qbar = symmetrize(correction)
        eigvals, eigvecs = torch.linalg.eigh(base)
        eigvals = torch.clamp(eigvals, min=0.0)
        max_val = torch.max(eigvals).clamp_min(torch.finfo(self.dtype).eps)
        tol = torch.clamp(max_val, min=1.0) * self.rank_relative_tol
        keep = eigvals > tol
        if not bool(torch.any(keep).detach().cpu().item()):
            empty = torch.empty((0,), dtype=self.dtype, device=self.device)
            return self._clip_psd_batch(base.reshape(1, base.shape[0], base.shape[1]))[0], torch.zeros_like(base), empty

        eigvecs_keep = eigvecs[:, keep]
        vals_keep = eigvals[keep]
        r_sqrt = (eigvecs_keep * torch.sqrt(vals_keep).reshape(1, -1)) @ eigvecs_keep.T
        r_inv_sqrt = (eigvecs_keep * torch.rsqrt(vals_keep).reshape(1, -1)) @ eigvecs_keep.T

        strength = symmetrize(r_inv_sqrt @ qbar @ r_inv_sqrt)
        strength_vals, strength_vecs = torch.linalg.eigh(strength)
        strength_vals_clipped = torch.clamp(strength_vals, min=0.0, max=1.0)
        strength_clipped = symmetrize(
            (strength_vecs * strength_vals_clipped.reshape(1, -1)) @ strength_vecs.T
        )
        qbar_clipped = symmetrize(r_sqrt @ strength_clipped @ r_sqrt)
        kbar = symmetrize(base - qbar_clipped)
        kbar = self._clip_psd_batch(kbar.reshape(1, kbar.shape[0], kbar.shape[1]))[0]
        return kbar, qbar_clipped, strength_vals_clipped

    def _clip_projection_correction_to_base_batch(
        self,
        base_kernel: Tensor,
        correction: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Batched version of ``_clip_projection_correction_to_base`` for fixed base kernel."""
        base = symmetrize(base_kernel)
        qbar = symmetrize(correction)
        eigvals, eigvecs = torch.linalg.eigh(base)
        eigvals = torch.clamp(eigvals, min=0.0)
        max_val = torch.max(eigvals).clamp_min(torch.finfo(self.dtype).eps)
        tol = torch.clamp(max_val, min=1.0) * self.rank_relative_tol
        keep = eigvals > tol
        if not bool(torch.any(keep).detach().cpu().item()):
            kbar = self._clip_psd_batch(base.reshape(1, base.shape[0], base.shape[1]).expand(qbar.shape[0], -1, -1))
            empty = torch.empty((qbar.shape[0], 0), dtype=self.dtype, device=self.device)
            return kbar, torch.zeros_like(qbar), empty

        eigvecs_keep = eigvecs[:, keep]
        vals_keep = eigvals[keep]
        r_sqrt = (eigvecs_keep * torch.sqrt(vals_keep).reshape(1, -1)) @ eigvecs_keep.T
        r_inv_sqrt = (eigvecs_keep * torch.rsqrt(vals_keep).reshape(1, -1)) @ eigvecs_keep.T

        strength = symmetrize(
            torch.matmul(
                torch.matmul(r_inv_sqrt.reshape(1, r_inv_sqrt.shape[0], r_inv_sqrt.shape[1]), qbar),
                r_inv_sqrt.T.reshape(1, r_inv_sqrt.shape[1], r_inv_sqrt.shape[0]),
            )
        )
        strength_vals, strength_vecs = torch.linalg.eigh(strength)
        strength_vals_clipped = torch.clamp(strength_vals, min=0.0, max=1.0)
        strength_clipped = symmetrize(
            torch.matmul(
                strength_vecs * strength_vals_clipped.unsqueeze(-2),
                strength_vecs.transpose(-1, -2),
            )
        )
        qbar_clipped = symmetrize(
            torch.matmul(
                torch.matmul(r_sqrt.reshape(1, r_sqrt.shape[0], r_sqrt.shape[1]), strength_clipped),
                r_sqrt.T.reshape(1, r_sqrt.shape[1], r_sqrt.shape[0]),
            )
        )
        kbar = symmetrize(base.reshape(1, base.shape[0], base.shape[1]) - qbar_clipped)
        kbar = self._clip_psd_batch(kbar)
        return kbar, qbar_clipped, strength_vals_clipped

    def _tail_closed_projection_correction_theta_batch(
        self,
        *,
        r_ez: Tensor,
        r_zz: Tensor,
        jacobian_samples: Tensor,
        tail_covariance: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Batched active-tail correction for samples shaped [B, S, Z, p]."""
        assert self.projection_weights is not None
        n_proj = int(jacobian_samples.shape[2])
        dim_theta = int(jacobian_samples.shape[3])
        weights_vec = self.projection_weights.reshape(-1)
        weights = weights_vec.reshape(1, 1, -1, 1)
        weighted_j = weights * jacobian_samples
        h = torch.einsum("ez,bszp->bsep", r_ez, weighted_j)
        r_weighted_j = torch.einsum("zu,bsup->bszp", r_zz, weighted_j)
        hessian_mean = symmetrize(torch.einsum("bszi,bszj->bsij", weighted_j, r_weighted_j))

        c_matrix = symmetrize(weights_vec.reshape(-1, 1) * r_zz * weights_vec.reshape(1, -1))
        cov4 = symmetrize(tail_covariance).reshape(-1, n_proj, dim_theta, n_proj, dim_theta)
        tail_hessian = torch.einsum("zu,bziuj->bij", c_matrix, cov4)
        hessian_bar = symmetrize(hessian_mean + tail_hessian.reshape(-1, 1, dim_theta, dim_theta))

        n_batch, n_nodes = int(jacobian_samples.shape[0]), int(jacobian_samples.shape[1])
        hessian_pinv, ranks, condition, deficient = self._psd_pinv_rank_batch(
            hessian_bar.reshape(n_batch * n_nodes, dim_theta, dim_theta)
        )
        hessian_pinv = hessian_pinv.reshape(n_batch, n_nodes, dim_theta, dim_theta)
        ranks = ranks.reshape(n_batch, n_nodes)
        condition = condition.reshape(n_batch, n_nodes)
        deficient = deficient.reshape(n_batch, n_nodes)
        mean_correction = symmetrize(torch.einsum("bsei,bsij,bsfj->bsef", h, hessian_pinv, h))

        a_matrix = r_ez * weights_vec.reshape(1, -1)
        tail_middle = torch.einsum("bsij,bziuj->bszu", hessian_pinv, cov4)
        tail_correction = torch.einsum("ez,bszu,fu->bsef", a_matrix, tail_middle, a_matrix)
        correction = symmetrize(mean_correction + tail_correction)
        return correction, ranks, condition, deficient

    def _probabilistic_projected_covariance_from_kernel_blocks_theta_batch(
        self,
        *,
        r_ee: Tensor,
        r_ez: Tensor,
        r_zz: Tensor,
        jacobian_samples: Tensor,
        tail_covariance: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Batched POGC projection for Jacobian samples shaped [B, S, Z, p]."""
        assert self.projection_weights is not None
        if jacobian_samples.ndim != 4:
            raise ValueError("jacobian_samples must have shape [B, S, n_projection, dim_theta]")
        weights = self.projection_weights.reshape(1, 1, -1, 1)
        weighted_j = weights * jacobian_samples
        h = torch.einsum("ez,bszp->bsep", r_ez, weighted_j)
        r_weighted_j = torch.einsum("zu,bsup->bszp", r_zz, weighted_j)
        hessian = symmetrize(torch.einsum("bszi,bszj->bsij", weighted_j, r_weighted_j))
        n_batch, n_nodes = int(jacobian_samples.shape[0]), int(jacobian_samples.shape[1])
        n_eval, dim_theta = int(r_ee.shape[0]), int(jacobian_samples.shape[3])
        if tail_covariance is None:
            correction, ranks, condition, deficient, _ = self._schur_correction_batch(
                h.reshape(n_batch * n_nodes, n_eval, dim_theta),
                hessian.reshape(n_batch * n_nodes, dim_theta, dim_theta),
            )
            correction = correction.reshape(n_batch, n_nodes, n_eval, n_eval)
            ranks = ranks.reshape(n_batch, n_nodes)
            condition = condition.reshape(n_batch, n_nodes)
            deficient = deficient.reshape(n_batch, n_nodes)
        else:
            correction, ranks, condition, deficient = self._tail_closed_projection_correction_theta_batch(
                r_ez=r_ez,
                r_zz=r_zz,
                jacobian_samples=jacobian_samples,
                tail_covariance=tail_covariance,
            )
        qbar = symmetrize(torch.mean(correction, dim=1))
        kbar, qbar_clipped, strength_values = self._clip_projection_correction_to_base_batch(r_ee, qbar)
        del qbar_clipped
        return kbar, ranks, condition, deficient, strength_values

    def _probabilistic_projected_covariance_from_kernel_blocks(
        self,
        *,
        r_ee: Tensor,
        r_ez: Tensor,
        r_zz: Tensor,
        jacobian_samples: Tensor,
        tail_covariance: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        assert self.projection_weights is not None
        weights = self.projection_weights.reshape(1, -1, 1)
        weighted_j = weights * jacobian_samples
        h = torch.matmul(r_ez.reshape(1, r_ez.shape[0], r_ez.shape[1]), weighted_j)
        r_weighted_j = torch.matmul(r_zz.reshape(1, r_zz.shape[0], r_zz.shape[1]), weighted_j)
        hessian = symmetrize(torch.bmm(weighted_j.transpose(1, 2), r_weighted_j))
        if tail_covariance is None:
            correction, ranks, condition, deficient, _ = self._schur_correction_batch(h, hessian)
        else:
            correction, ranks, condition, deficient = self._tail_closed_projection_correction_batch(
                r_ez=r_ez,
                r_zz=r_zz,
                jacobian_samples=jacobian_samples,
                tail_covariance=tail_covariance,
            )
        # POGC uses these nodes only to approximate E[Q_J]; they are not
        # mixture components and never enter a logsumexp over geometry.
        qbar = symmetrize(torch.mean(correction, dim=0))
        kbar, qbar_clipped, strength_values = self._clip_projection_correction_to_base(r_ee, qbar)
        del qbar_clipped
        return kbar.reshape(1, r_ee.shape[0], r_ee.shape[1]), ranks, condition, deficient, strength_values

    def _probabilistic_projected_covariance_batch(
        self,
        eval_points: Tensor,
        jacobian_samples: Tensor,
        tail_covariance: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        self._require_fit()
        assert self.projection_points is not None
        assert self.lengthscale is not None
        eval_points = as_2d_points(eval_points, dtype=self.dtype, device=self.device)
        eval_kernel_points = self._kernel_points(eval_points)
        projection_kernel_points = self._kernel_points(self.projection_points)
        r_ee = self._conditioned_correlation_matrix(eval_kernel_points, eval_kernel_points)
        r_ez = self._conditioned_correlation_matrix(eval_kernel_points, projection_kernel_points)
        _, _, r_zz = self._kernel_matrices()
        return self._probabilistic_projected_covariance_from_kernel_blocks(
            r_ee=symmetrize(r_ee),
            r_ez=r_ez,
            r_zz=r_zz,
            jacobian_samples=jacobian_samples,
            tail_covariance=tail_covariance,
        )

    def _probabilistic_projected_observation_covariance(
        self,
        jacobian_samples: Tensor,
        tail_covariance: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        r_xx, r_xz, r_zz = self._kernel_matrices()
        return self._probabilistic_projected_covariance_from_kernel_blocks(
            r_ee=r_xx,
            r_ez=r_xz,
            r_zz=r_zz,
            jacobian_samples=jacobian_samples,
            tail_covariance=tail_covariance,
        )

    def _gaussian_closure_log_terms(
        self,
        *,
        residual: Tensor,
        base_covariance: Tensor,
        kbar_unit: Tensor,
        sigma2_nodes: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        n_sigma = int(sigma2_nodes.numel())
        covs = symmetrize(
            base_covariance.reshape(1, self.n_field, self.n_field)
            + sigma2_nodes.reshape(n_sigma, 1, 1) * kbar_unit.reshape(1, self.n_field, self.n_field)
        )
        residuals = residual.reshape(1, self.n_field).expand(n_sigma, -1)
        log_likes, chols, alphas, _ = self._component_gaussian_terms(residuals, covs)
        return log_likes, chols, alphas

    def initialize_hierarchical(
        self,
        *,
        obs_noise_var: float = 0.01,
        n_projection_points: Optional[int] = None,
        projection_points: Optional[Tensor] = None,
        projection_weights: Optional[Tensor] = None,
        n_quadrature: Optional[int] = None,
        quadrature_points: Optional[Tensor] = None,
        quadrature_weights: Optional[Tensor] = None,
        discrepancy_lengthscale: Optional[Tensor | float] = None,
        include_emulator_value_uncertainty: bool = True,
        include_emulator_gradient_uncertainty: bool = True,
        adaptive_mixture: Optional[bool] = None,
        adaptive_loglik_tol: Optional[float] = None,
        jitter: float = 1e-8,
        seed: Optional[int] = None,
        verbose: bool = True,
    ) -> "RTKOHGaussianClosureDiscrepancy":
        """Initialize POGC geometry without empirical-Bayes amplitude fitting.

        The amplitude ``sigma_delta^2`` is sampled by the outer POGC calibrator,
        so the inherited inverse-gamma quadrature is initialized only as a
        harmless placeholder for diagnostics paths that expect fitted storage.
        """
        super().fit(
            obs_noise_var=obs_noise_var,
            n_projection_points=n_projection_points,
            projection_points=projection_points,
            projection_weights=projection_weights,
            n_quadrature=n_quadrature,
            quadrature_points=quadrature_points,
            quadrature_weights=quadrature_weights,
            discrepancy_lengthscale=discrepancy_lengthscale,
            discrepancy_outputscale=torch.tensor(1.0, dtype=self.dtype, device=self.device),
            sigma2_prior_alpha=2.0,
            sigma2_prior_beta=torch.tensor(1.0, dtype=self.dtype, device=self.device),
            sigma2_quadrature_points=1,
            include_emulator_value_uncertainty=include_emulator_value_uncertainty,
            include_emulator_gradient_uncertainty=include_emulator_gradient_uncertainty,
            adaptive_mixture=adaptive_mixture,
            adaptive_loglik_tol=adaptive_loglik_tol,
            jitter=jitter,
            seed=seed,
            verbose=verbose,
        )
        self.outputscale_estimated = False
        return self

    def fit_outputscale_empirical_bayes(self, *args: Any, **kwargs: Any) -> "RTKOHGaussianClosureDiscrepancy":
        raise RuntimeError(
            "Empirical-Bayes outputscale fitting is not part of POGC. "
            "POGC samples sigma_delta2 in the outer TMCMC state."
        )

    def observation_log_likelihood(self, theta: Tensor) -> Tensor:
        raise RuntimeError(
            "POGC likelihood requires an explicit sigma_delta2. "
            "Use observation_log_likelihood_given_sigma2() or RTKOHPOGCLikelihood."
        )

    def log_target_factor(self, z: Tensor) -> Tensor:
        return self.observation_log_likelihood(z)

    def observation_log_likelihood_given_sigma2(self, theta: Tensor, sigma_delta2: Tensor | float) -> Tensor:
        """Return the POGC Gaussian likelihood at fixed ``sigma_delta^2``."""
        self._require_fit()
        theta = self._as_theta_batch(theta)[0]
        sigma2 = torch.as_tensor(sigma_delta2, dtype=self.dtype, device=self.device).reshape(()).clamp_min(1e-30)
        eta_mean, eta_cov, jac_mean, jac_cov, _ = self._geometry_posterior(theta)
        jac_samples, tail_cov, _, _, _, _ = self._jacobian_active_tail_nodes(jac_mean, jac_cov)
        kbar_unit, _, _, _, _ = self._probabilistic_projected_observation_covariance(
            jac_samples,
            tail_covariance=tail_cov,
        )
        residual = self.y_field.reshape(self.n_field) - eta_mean.reshape(self.n_field)
        base_cov = symmetrize(self._observation_noise_matrix() + eta_cov[: self.n_field, : self.n_field])
        covariance = symmetrize(base_cov + sigma2 * kbar_unit[0])
        log_likes, _, _, _ = self._component_gaussian_terms(
            residual.reshape(1, self.n_field),
            covariance.reshape(1, self.n_field, self.n_field),
        )
        return log_likes[0].reshape(())

    def _geometry_posterior_batch(self, theta_batch: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        self._require_fit()
        assert self.projection_points is not None
        if not hasattr(self.adapter, "geometry_posterior_batch"):
            raise NotImplementedError("observation adapter does not expose batched geometry posterior")
        theta_batch = self._as_theta_batch(theta_batch)
        posterior = self.adapter.geometry_posterior_batch(
            theta_batch,
            jacobian_points=self.projection_points,
            include_value_noise=False,
        )
        eta_mean = torch.as_tensor(posterior.value_mean, dtype=self.dtype, device=self.device)
        eta_cov = symmetrize(posterior.value_covariance.to(dtype=self.dtype, device=self.device))
        value_jac_cov = posterior.value_jacobian_covariance.to(dtype=self.dtype, device=self.device)
        jac_mean = posterior.jacobian_mean.to(dtype=self.dtype, device=self.device)
        jac_cov = symmetrize(posterior.jacobian_covariance.to(dtype=self.dtype, device=self.device))

        n_batch = int(theta_batch.shape[0])
        n_proj = int(self.projection_points.shape[0])
        if eta_mean.shape != (n_batch, self.n_field):
            raise RuntimeError(
                "batched value mean shape mismatch: "
                f"expected {(n_batch, self.n_field)}, got {tuple(eta_mean.shape)}"
            )
        if eta_cov.shape != (n_batch, self.n_field, self.n_field):
            raise RuntimeError(
                "batched value covariance shape mismatch: "
                f"expected {(n_batch, self.n_field, self.n_field)}, got {tuple(eta_cov.shape)}"
            )
        if jac_mean.shape != (n_batch, n_proj, self.dim_theta):
            raise RuntimeError(
                "batched Jacobian mean shape mismatch: "
                f"expected {(n_batch, n_proj, self.dim_theta)}, got {tuple(jac_mean.shape)}"
            )
        expected_cov_shape = (n_batch, n_proj * self.dim_theta, n_proj * self.dim_theta)
        if jac_cov.shape != expected_cov_shape:
            raise RuntimeError(
                "batched Jacobian covariance shape mismatch: "
                f"expected {expected_cov_shape}, got {tuple(jac_cov.shape)}"
            )
        if value_jac_cov.shape != (n_batch, self.n_field, n_proj * self.dim_theta):
            raise RuntimeError(
                "batched value-Jacobian covariance shape mismatch: "
                f"expected {(n_batch, self.n_field, n_proj * self.dim_theta)}, got {tuple(value_jac_cov.shape)}"
            )

        if self.standardize_theta_geometry:
            scale = self.theta_scale.reshape(1, 1, -1)
            jac_mean = jac_mean * scale
            scale_vec = self.theta_scale.reshape(1, -1).repeat(n_proj, 1).reshape(-1)
            jac_cov = jac_cov * scale_vec.reshape(1, -1, 1) * scale_vec.reshape(1, 1, -1)
            value_jac_cov = value_jac_cov * scale_vec.reshape(1, 1, -1)
        if not self.include_emulator_value_uncertainty:
            eta_cov = torch.zeros_like(eta_cov)
            value_jac_cov = torch.zeros_like(value_jac_cov)
        if not self.include_emulator_gradient_uncertainty:
            jac_cov = torch.zeros_like(jac_cov)
            value_jac_cov = torch.zeros_like(value_jac_cov)
        return eta_mean, eta_cov, jac_mean, jac_cov, value_jac_cov

    def _jacobian_active_tail_node_groups(
        self,
        jac_mean: Tensor,
        jac_cov: Tensor,
    ) -> list[tuple[Tensor, Tensor, Optional[Tensor]]]:
        """Group theta-local cubature Jacobians by active rank for batched projection."""
        assert self.projection_points is not None
        n_batch = int(jac_mean.shape[0])
        n_proj = int(self.projection_points.shape[0])
        flat_dim = n_proj * self.dim_theta
        if not self.include_emulator_gradient_uncertainty:
            indices = torch.arange(n_batch, dtype=torch.long, device=self.device)
            samples = jac_mean.reshape(n_batch, 1, n_proj, self.dim_theta)
            return [(indices, samples, None)]

        matrix = symmetrize(jac_cov)
        eigvals, eigvecs = torch.linalg.eigh(matrix)
        eigvals = torch.clamp(eigvals, min=0.0)
        order = torch.argsort(eigvals, dim=1, descending=True)
        eigvals = torch.gather(eigvals, 1, order)
        eigvecs = torch.gather(
            eigvecs,
            2,
            order.reshape(n_batch, 1, flat_dim).expand(-1, flat_dim, -1),
        )
        max_vals = torch.max(eigvals, dim=1).values.clamp_min(torch.finfo(self.dtype).eps)
        tol = torch.clamp(max_vals, min=1.0) * self.rank_relative_tol
        positive = eigvals > tol.reshape(-1, 1)
        numerical_ranks = torch.sum(positive, dim=1).to(dtype=torch.long)

        closure = self.geometry_closure
        active_limit = self._active_rank_limit()
        if closure in {"full", "auto"} or active_limit is None:
            active_ranks = numerical_ranks
        else:
            limit = torch.full_like(numerical_ranks, int(active_limit))
            active_ranks = torch.minimum(numerical_ranks, limit)

        groups: list[tuple[Tensor, Tensor, Optional[Tensor]]] = []
        for rank_value in torch.unique(active_ranks).detach().cpu().tolist():
            rank_int = int(rank_value)
            indices = torch.nonzero(active_ranks == rank_int, as_tuple=False).reshape(-1)
            jac_mean_g = jac_mean.index_select(0, indices)
            eigvals_g = eigvals.index_select(0, indices)
            eigvecs_g = eigvecs.index_select(0, indices)
            positive_g = positive.index_select(0, indices)
            n_group = int(indices.numel())
            if rank_int > 0:
                active_vals = eigvals_g[:, :rank_int]
                active_vecs = eigvecs_g[:, :, :rank_int]
                active_factor = active_vecs * torch.sqrt(active_vals).reshape(n_group, 1, rank_int)
                draws = self._pogc_cubature_draws_for_rank(rank_int)
                samples_flat = jac_mean_g.reshape(n_group, 1, flat_dim) + torch.einsum(
                    "sr,bdr->bsd",
                    draws,
                    active_factor,
                )
            else:
                samples_flat = jac_mean_g.reshape(n_group, 1, flat_dim)

            tail_vals = torch.where(positive_g, eigvals_g, torch.zeros_like(eigvals_g))
            if rank_int > 0:
                tail_vals = tail_vals.clone()
                tail_vals[:, :rank_int] = 0.0
            if bool(torch.any(tail_vals > 0.0).detach().cpu().item()):
                tail_cov = symmetrize(
                    torch.matmul(
                        eigvecs_g * tail_vals.reshape(n_group, 1, flat_dim),
                        eigvecs_g.transpose(-1, -2),
                    )
                )
            else:
                tail_cov = None
            groups.append((indices, samples_flat.reshape(n_group, -1, n_proj, self.dim_theta), tail_cov))
        return groups

    def _observation_log_likelihood_given_sigma2_batch_no_chunk(
        self,
        theta_batch: Tensor,
        sigma_delta2_batch: Tensor,
    ) -> Tensor:
        try:
            eta_mean, eta_cov, jac_mean, jac_cov, _ = self._geometry_posterior_batch(theta_batch)
        except NotImplementedError:
            values = [
                self.observation_log_likelihood_given_sigma2(theta_batch[index], sigma_delta2_batch[index])
                for index in range(theta_batch.shape[0])
            ]
            return torch.stack(values).reshape(-1)

        obs_noise = self._observation_noise_matrix()
        r_xx, r_xz, r_zz = self._kernel_matrices()
        n_batch = int(theta_batch.shape[0])
        kbar_units = torch.empty(
            n_batch,
            self.n_field,
            self.n_field,
            dtype=self.dtype,
            device=self.device,
        )
        for indices, jac_samples, tail_cov in self._jacobian_active_tail_node_groups(jac_mean, jac_cov):
            kbar_group, _, _, _, _ = self._probabilistic_projected_covariance_from_kernel_blocks_theta_batch(
                r_ee=r_xx,
                r_ez=r_xz,
                r_zz=r_zz,
                jacobian_samples=jac_samples,
                tail_covariance=tail_cov,
            )
            kbar_units[indices] = kbar_group

        residuals = self.y_field.reshape(1, self.n_field) - eta_mean.reshape(n_batch, self.n_field)
        base_covs = symmetrize(obs_noise.reshape(1, self.n_field, self.n_field) + eta_cov[:, : self.n_field, : self.n_field])
        sigma2 = torch.clamp(sigma_delta2_batch.reshape(n_batch, 1, 1), min=1e-30)
        covariances = symmetrize(base_covs + sigma2 * kbar_units)
        log_likes, _, _, _ = self._component_gaussian_terms(residuals, covariances)
        return log_likes.reshape(-1)

    def observation_log_likelihood_given_sigma2_batch(
        self,
        theta_batch: Tensor,
        sigma_delta2_batch: Tensor,
        *,
        chunk_size: int = 32,
    ) -> Tensor:
        """Return fixed-amplitude POGC log likelihoods for a batch of states."""
        self._require_fit()
        theta_batch = self._as_theta_batch(theta_batch)
        sigma_delta2_batch = torch.as_tensor(
            sigma_delta2_batch,
            dtype=self.dtype,
            device=self.device,
        ).reshape(-1)
        if sigma_delta2_batch.numel() != theta_batch.shape[0]:
            raise ValueError("sigma_delta2_batch length must match theta_batch")
        chunk_size = max(1, int(chunk_size))
        if theta_batch.shape[0] <= chunk_size:
            return self._observation_log_likelihood_given_sigma2_batch_no_chunk(
                theta_batch,
                sigma_delta2_batch,
            )
        values = []
        for start in range(0, theta_batch.shape[0], chunk_size):
            stop = min(start + chunk_size, theta_batch.shape[0])
            values.append(
                self._observation_log_likelihood_given_sigma2_batch_no_chunk(
                    theta_batch[start:stop],
                    sigma_delta2_batch[start:stop],
                )
            )
        return torch.cat(values, dim=0)

    def _evaluate_theta(self, theta: Tensor, *, include_posterior_moments: bool = True) -> _ThetaEval:
        self._require_fit()
        assert self._sigma2_nodes is not None
        assert self._sigma2_log_weights is not None
        theta = self._as_theta_batch(theta)[0]
        eta_mean, eta_cov, jac_mean, jac_cov, _ = self._geometry_posterior(theta)
        jac_samples, tail_cov, jac_rank, qmc_rank, qmc_tail_fraction, _ = self._jacobian_active_tail_nodes(
            jac_mean,
            jac_cov,
        )

        kbar_unit, ranks, condition, deficient, _ = self._probabilistic_projected_observation_covariance(
            jac_samples,
            tail_covariance=tail_cov,
        )
        kbar_unit_oo = kbar_unit[0]
        residual = self.y_field.reshape(self.n_field) - eta_mean.reshape(self.n_field)
        base_cov = symmetrize(self._observation_noise_matrix() + eta_cov[: self.n_field, : self.n_field])
        component_log_likes, chols, alphas = self._gaussian_closure_log_terms(
            residual=residual,
            base_covariance=base_cov,
            kbar_unit=kbar_unit_oo,
            sigma2_nodes=self._sigma2_nodes,
        )
        log_terms = component_log_likes + self._sigma2_log_weights
        log_like = torch.logsumexp(log_terms, dim=0)
        component_weights = torch.exp(log_terms - log_like)
        component_sigma2 = self._sigma2_nodes.reshape(-1)

        # The 2r paired cubature rule is a fixed theta-local rule, not a nested
        # sample prefix.  A half-prefix would break the sign pairing and is not
        # a meaningful convergence diagnostic.
        log_like_s_prefix_delta = torch.full((), torch.nan, dtype=self.dtype, device=self.device)

        if include_posterior_moments:
            k_delta = component_sigma2.reshape(-1, 1, 1) * kbar_unit_oo.reshape(1, self.n_field, self.n_field)
            delta_means = torch.bmm(k_delta, alphas).squeeze(-1)
            delta_mean = torch.sum(component_weights.reshape(-1, 1) * delta_means, dim=0).reshape(-1, 1)
            solved_k = torch.cholesky_solve(k_delta.transpose(1, 2), chols)
            delta_covs = symmetrize(k_delta - torch.bmm(k_delta, solved_k))
            second = torch.sum(
                component_weights.reshape(-1, 1, 1)
                * (delta_covs + delta_means.unsqueeze(-1) * delta_means.unsqueeze(-2)),
                dim=0,
            )
            delta_cov_moment = symmetrize(second - delta_mean @ delta_mean.T)
        else:
            delta_mean = torch.empty((self.n_field, 1), dtype=self.dtype, device=self.device)
            delta_cov_moment = torch.empty((self.n_field, self.n_field), dtype=self.dtype, device=self.device)

        sigma2_mean = torch.sum(component_weights * component_sigma2)
        sigma2_second = torch.sum(component_weights * component_sigma2.square())
        sigma2_std = torch.sqrt(torch.clamp(sigma2_second - sigma2_mean.square(), min=0.0))
        if jac_samples.shape[0] > 1:
            centered = jac_samples.reshape(jac_samples.shape[0], -1) - jac_samples.reshape(jac_samples.shape[0], -1).mean(dim=0)
            tangent_mc_error = torch.sqrt(torch.mean(centered.square()) / float(jac_samples.shape[0]))
        else:
            tangent_mc_error = torch.zeros((), dtype=self.dtype, device=self.device)
        pilot_delta = self.tangent_projection_pilot.get("selected_delta", math.nan)

        return _ThetaEval(
            theta=theta,
            eta_mean=eta_mean,
            eta_covariance=eta_cov,
            residual=residual.reshape(1, self.n_field, 1),
            jacobian_samples=jac_samples,
            k_perps=kbar_unit,
            cholesky=chols,
            component_log_likelihoods=component_log_likes,
            component_weights=component_weights,
            component_sigma2=component_sigma2,
            log_likelihood=log_like.reshape(()),
            tangent_ranks=ranks,
            condition_numbers=condition,
            rank_deficient=deficient,
            delta_mean=delta_mean,
            delta_covariance_moment=delta_cov_moment,
            sigma2_posterior_mean=sigma2_mean.reshape(()),
            sigma2_posterior_std=sigma2_std.reshape(()),
            tangent_projection_mc_error=tangent_mc_error.reshape(()),
            tangent_qmc_rank=qmc_rank.reshape(()),
            tangent_qmc_tail_fraction=qmc_tail_fraction.reshape(()),
            log_likelihood_s_prefix_delta=log_like_s_prefix_delta.reshape(()),
            adaptive_loglik_delta=torch.as_tensor(float(pilot_delta), dtype=self.dtype, device=self.device).reshape(()),
            adaptive_tangent_samples=torch.as_tensor(float(jac_samples.shape[0]), dtype=self.dtype, device=self.device),
            adaptive_sigma2_points=torch.as_tensor(float(self._sigma2_nodes.numel()), dtype=self.dtype, device=self.device),
            downdate_used=torch.as_tensor(False, dtype=self.dtype, device=self.device).reshape(()),
        )

    def predict_total_state_terms(
        self,
        X_target: Tensor,
        z: Tensor,
        *,
        prediction_indices: Optional[Any] = None,
        prediction_matrix: Optional[Tensor] = None,
        target_use_full_field: bool = False,
        interpolation_method: str = "linear",
        allow_extrapolation: bool = False,
    ) -> tuple[Tensor, Tensor]:
        self._require_fit()
        assert self._sigma2_nodes is not None
        assert self._sigma2_log_weights is not None
        theta = self._as_theta_batch(z)[0]
        X_target = as_2d_points(X_target, dtype=self.dtype, device=self.device)
        posterior, n_target = self._joint_geometry_posterior(
            theta,
            X_target,
            prediction_indices=prediction_indices,
            prediction_matrix=prediction_matrix,
            target_use_full_field=target_use_full_field,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        n_total = self.n_field + int(n_target)
        value_mean = as_column(posterior.value_mean, dtype=self.dtype, device=self.device)
        value_cov = symmetrize(posterior.value_covariance.to(dtype=self.dtype, device=self.device))
        jac_mean = posterior.jacobian_mean.to(dtype=self.dtype, device=self.device)
        jac_cov = symmetrize(posterior.jacobian_covariance.to(dtype=self.dtype, device=self.device))

        assert self.projection_points is not None
        n_proj = int(self.projection_points.shape[0])
        if self.standardize_theta_geometry:
            scale = self.theta_scale.reshape(1, -1)
            jac_mean = jac_mean * scale
            scale_vec = scale.repeat(n_proj, 1).reshape(-1)
            jac_cov = jac_cov * torch.outer(scale_vec, scale_vec)
        if not self.include_emulator_value_uncertainty:
            value_cov = torch.zeros_like(value_cov)
        if not self.include_emulator_gradient_uncertainty:
            jac_cov = torch.zeros_like(jac_cov)

        jac_samples, tail_cov, _, _, _, _ = self._jacobian_active_tail_nodes(jac_mean, jac_cov)
        all_points = torch.cat([self.X_field, X_target], dim=0)
        k_all_unit, _, _, _, _ = self._probabilistic_projected_covariance_batch(
            all_points,
            jac_samples,
            tail_covariance=tail_cov,
        )
        k_all_unit = k_all_unit[0]
        k_oo_unit = k_all_unit[: self.n_field, : self.n_field]
        k_to_unit = k_all_unit[self.n_field : self.n_field + n_target, : self.n_field]
        k_tt_unit = k_all_unit[self.n_field : self.n_field + n_target, self.n_field : self.n_field + n_target]

        eta_mean_obs = value_mean[: self.n_field]
        eta_mean_target = value_mean[self.n_field : self.n_field + n_target]
        eta_cov_oo = value_cov[: self.n_field, : self.n_field]
        eta_cov_to = value_cov[self.n_field : self.n_field + n_target, : self.n_field]
        eta_cov_tt = value_cov[self.n_field : self.n_field + n_target, self.n_field : self.n_field + n_target]

        n_sigma = int(self._sigma2_nodes.numel())
        obs_base = symmetrize(self._observation_noise_matrix() + eta_cov_oo)
        obs_covs = symmetrize(
            obs_base.reshape(1, self.n_field, self.n_field)
            + self._sigma2_nodes.reshape(n_sigma, 1, 1) * k_oo_unit.reshape(1, self.n_field, self.n_field)
        )
        residual = self.y_field.reshape(1, self.n_field) - eta_mean_obs.reshape(1, self.n_field)
        residuals = residual.expand(n_sigma, -1)
        log_likes, chols, alphas, _ = self._component_gaussian_terms(residuals, obs_covs)
        log_terms = log_likes + self._sigma2_log_weights.reshape(-1)
        weights = torch.exp(log_terms - torch.logsumexp(log_terms, dim=0))

        sigma2 = self._sigma2_nodes.reshape(n_sigma, 1, 1)
        cross = eta_cov_to.reshape(1, n_target, self.n_field) + sigma2 * k_to_unit.reshape(1, n_target, self.n_field)
        target_prior = symmetrize(
            eta_cov_tt.reshape(1, n_target, n_target) + sigma2 * k_tt_unit.reshape(1, n_target, n_target)
        )
        eta_target = eta_mean_target.reshape(1, n_target, 1).expand(n_sigma, -1, -1)
        means = eta_target + torch.bmm(cross, alphas)
        solved = torch.cholesky_solve(cross.transpose(1, 2), chols)
        covs = symmetrize(target_prior - torch.bmm(cross, solved))
        variances = torch.diagonal(covs, dim1=-2, dim2=-1).clamp_min(0.0).reshape(n_sigma, n_target, 1)
        total_mean = torch.sum(weights.reshape(-1, 1, 1) * means, dim=0)
        second = torch.sum(weights.reshape(-1, 1, 1) * (variances + means.square()), dim=0)
        total_var = torch.clamp(second - total_mean.square(), min=0.0)
        return total_mean, total_var

    def predict_total_state_terms_given_sigma2(
        self,
        X_target: Tensor,
        theta: Tensor,
        sigma_delta2: Tensor | float,
        *,
        prediction_indices: Optional[Any] = None,
        prediction_matrix: Optional[Tensor] = None,
        target_use_full_field: bool = False,
        interpolation_method: str = "linear",
        allow_extrapolation: bool = False,
        return_variance_decomposition: bool = False,
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, dict[str, Tensor]]:
        """Return ``eta + delta`` prediction at fixed POGC amplitude.

        When ``return_variance_decomposition`` is true, the second return value
        is a dictionary with the fully propagated conditional variance and its
        two state-conditional components.  The discrepancy component uses the
        same POGC kernel with emulator value covariance set to zero; the
        emulator component is the residual contribution of the full joint
        conditioning formula.
        """
        self._require_fit()
        sigma2 = torch.as_tensor(sigma_delta2, dtype=self.dtype, device=self.device).reshape(()).clamp_min(1e-30)
        theta = self._as_theta_batch(theta)[0]
        X_target = as_2d_points(X_target, dtype=self.dtype, device=self.device)
        posterior, n_target = self._joint_geometry_posterior(
            theta,
            X_target,
            prediction_indices=prediction_indices,
            prediction_matrix=prediction_matrix,
            target_use_full_field=target_use_full_field,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        value_mean = as_column(posterior.value_mean, dtype=self.dtype, device=self.device)
        value_cov = symmetrize(posterior.value_covariance.to(dtype=self.dtype, device=self.device))
        jac_mean = posterior.jacobian_mean.to(dtype=self.dtype, device=self.device)
        jac_cov = symmetrize(posterior.jacobian_covariance.to(dtype=self.dtype, device=self.device))

        assert self.projection_points is not None
        n_proj = int(self.projection_points.shape[0])
        if self.standardize_theta_geometry:
            scale = self.theta_scale.reshape(1, -1)
            jac_mean = jac_mean * scale
            scale_vec = scale.repeat(n_proj, 1).reshape(-1)
            jac_cov = jac_cov * torch.outer(scale_vec, scale_vec)
        if not self.include_emulator_value_uncertainty:
            value_cov = torch.zeros_like(value_cov)
        if not self.include_emulator_gradient_uncertainty:
            jac_cov = torch.zeros_like(jac_cov)

        jac_samples, tail_cov, _, _, _, _ = self._jacobian_active_tail_nodes(jac_mean, jac_cov)
        all_points = torch.cat([self.X_field, X_target], dim=0)
        k_all_unit, _, _, _, _ = self._probabilistic_projected_covariance_batch(
            all_points,
            jac_samples,
            tail_covariance=tail_cov,
        )
        k_all_unit = k_all_unit[0]
        k_oo_unit = k_all_unit[: self.n_field, : self.n_field]
        k_to_unit = k_all_unit[self.n_field : self.n_field + n_target, : self.n_field]
        k_tt_unit = k_all_unit[self.n_field : self.n_field + n_target, self.n_field : self.n_field + n_target]

        eta_mean_obs = value_mean[: self.n_field]
        eta_mean_target = value_mean[self.n_field : self.n_field + n_target]
        eta_cov_oo = value_cov[: self.n_field, : self.n_field]
        eta_cov_to = value_cov[self.n_field : self.n_field + n_target, : self.n_field]
        eta_cov_tt = value_cov[self.n_field : self.n_field + n_target, self.n_field : self.n_field + n_target]

        obs_cov = symmetrize(self._observation_noise_matrix() + eta_cov_oo + sigma2 * k_oo_unit)
        residual = self.y_field.reshape(self.n_field) - eta_mean_obs.reshape(self.n_field)
        _, chols, alphas, _ = self._component_gaussian_terms(
            residual.reshape(1, self.n_field),
            obs_cov.reshape(1, self.n_field, self.n_field),
        )
        cross = eta_cov_to + sigma2 * k_to_unit
        target_prior = symmetrize(eta_cov_tt + sigma2 * k_tt_unit)
        total_mean = eta_mean_target + (cross @ alphas[0]).reshape(-1, 1)
        solved = torch.cholesky_solve(cross.T, chols[0])
        covariance = symmetrize(target_prior - cross @ solved)
        total_var = torch.clamp(torch.diagonal(covariance), min=0.0).reshape(-1, 1)
        if not return_variance_decomposition:
            return total_mean, total_var

        obs_cov_discrepancy = symmetrize(self._observation_noise_matrix() + sigma2 * k_oo_unit)
        _, chols_discrepancy, _, _ = self._component_gaussian_terms(
            residual.reshape(1, self.n_field),
            obs_cov_discrepancy.reshape(1, self.n_field, self.n_field),
        )
        cross_discrepancy = sigma2 * k_to_unit
        target_prior_discrepancy = symmetrize(sigma2 * k_tt_unit)
        solved_discrepancy = torch.cholesky_solve(cross_discrepancy.T, chols_discrepancy[0])
        covariance_discrepancy = symmetrize(
            target_prior_discrepancy - cross_discrepancy @ solved_discrepancy
        )
        discrepancy_var = torch.clamp(torch.diagonal(covariance_discrepancy), min=0.0).reshape(-1, 1)
        emulator_var_signed = total_var - discrepancy_var
        emulator_var = torch.clamp(emulator_var_signed, min=0.0)
        return total_mean, {
            "total": total_var,
            "discrepancy": discrepancy_var,
            "emulator": emulator_var,
            "emulator_signed": emulator_var_signed,
        }

    def geometry_correction_diag_given_sigma2(
        self,
        X_target: Tensor,
        theta: Tensor,
        sigma_delta2: Tensor | float,
        *,
        prediction_indices: Optional[Any] = None,
        prediction_matrix: Optional[Tensor] = None,
        target_use_full_field: bool = False,
        interpolation_method: str = "linear",
        allow_extrapolation: bool = False,
    ) -> dict[str, Tensor]:
        """Return signed POGC-vs-mean-OGP prior geometry correction diagnostics.

        The signed correction is

            sigma_delta2 * diag(Kbar_perp - Kperp_mu)

        and is not guaranteed to be nonnegative.  It is therefore a geometry
        diagnostic, not a variance component for posterior uncertainty bands.
        """
        self._require_fit()
        sigma2 = torch.as_tensor(sigma_delta2, dtype=self.dtype, device=self.device).reshape(()).clamp_min(1e-30)
        theta = self._as_theta_batch(theta)[0]
        X_target = as_2d_points(X_target, dtype=self.dtype, device=self.device)
        posterior, n_target = self._joint_geometry_posterior(
            theta,
            X_target,
            prediction_indices=prediction_indices,
            prediction_matrix=prediction_matrix,
            target_use_full_field=target_use_full_field,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        jac_mean = posterior.jacobian_mean.to(dtype=self.dtype, device=self.device)
        jac_cov = symmetrize(posterior.jacobian_covariance.to(dtype=self.dtype, device=self.device))

        assert self.projection_points is not None
        n_proj = int(self.projection_points.shape[0])
        if self.standardize_theta_geometry:
            scale = self.theta_scale.reshape(1, -1)
            jac_mean = jac_mean * scale
            scale_vec = scale.repeat(n_proj, 1).reshape(-1)
            jac_cov = jac_cov * torch.outer(scale_vec, scale_vec)
        if not self.include_emulator_gradient_uncertainty:
            jac_cov = torch.zeros_like(jac_cov)

        jac_samples, tail_cov, _, _, _, _ = self._jacobian_active_tail_nodes(jac_mean, jac_cov)
        kbar_unit, _, _, _, _ = self._probabilistic_projected_covariance_batch(
            X_target,
            jac_samples,
            tail_covariance=tail_cov,
        )
        kmu_unit, _, _, _ = self._projected_covariance_batch(
            X_target,
            jac_mean.reshape(1, n_proj, self.dim_theta),
        )
        signed = sigma2 * torch.diagonal(kbar_unit[0] - kmu_unit[0], dim1=-2, dim2=-1).reshape(n_target)
        return {
            "geometry_correction_signed": signed,
            "geometry_correction_abs": torch.abs(signed),
            "geometry_correction_positive": torch.clamp(signed, min=0.0),
            "geometry_correction_negative": torch.clamp(-signed, min=0.0),
            "geometry_cubature_nodes": torch.as_tensor(float(jac_samples.shape[0]), dtype=self.dtype, device=self.device),
        }

    def posterior_discrepancy_given_sigma2(
        self,
        X_new: Tensor,
        theta: Tensor,
        sigma_delta2: Tensor | float,
    ) -> ConditionalGaussian:
        """Return ``p(delta(X_new) | y, theta, sigma_delta^2)`` under POGC."""
        self._require_fit()
        sigma2 = torch.as_tensor(sigma_delta2, dtype=self.dtype, device=self.device).reshape(()).clamp_min(1e-30)
        theta = self._as_theta_batch(theta)[0]
        X_new = as_2d_points(X_new, dtype=self.dtype, device=self.device)

        eta_mean, eta_cov, jac_mean, jac_cov, _ = self._geometry_posterior(theta)
        jac_samples, tail_cov, _, _, _, _ = self._jacobian_active_tail_nodes(jac_mean, jac_cov)
        n_new = int(X_new.shape[0])
        all_points = torch.cat([self.X_field, X_new], dim=0)
        k_all_unit, _, _, _, _ = self._probabilistic_projected_covariance_batch(
            all_points,
            jac_samples,
            tail_covariance=tail_cov,
        )
        k_all_unit = k_all_unit[0]
        k_oo_unit = k_all_unit[: self.n_field, : self.n_field]
        k_no_unit = k_all_unit[self.n_field : self.n_field + n_new, : self.n_field]
        k_nn_unit = k_all_unit[self.n_field : self.n_field + n_new, self.n_field : self.n_field + n_new]

        obs_base = symmetrize(self._observation_noise_matrix() + eta_cov[: self.n_field, : self.n_field])
        obs_cov = symmetrize(obs_base + sigma2 * k_oo_unit)
        residual = self.y_field.reshape(self.n_field) - eta_mean.reshape(self.n_field)
        _, chols, alphas, _ = self._component_gaussian_terms(
            residual.reshape(1, self.n_field),
            obs_cov.reshape(1, self.n_field, self.n_field),
        )
        cross = sigma2 * k_no_unit
        prior = symmetrize(sigma2 * k_nn_unit)
        mean = cross @ alphas[0]
        covariance = symmetrize(prior - cross @ torch.cholesky_solve(cross.T, chols[0]))
        return ConditionalGaussian(mean=mean, covariance=covariance)

    def posterior_discrepancy_mixture(self, X_new: Tensor, theta: Tensor) -> dict[str, Tensor]:
        """Return sigma2-mixture terms for p(delta(X_new) | y, theta) under POGC."""
        self._require_fit()
        assert self._sigma2_nodes is not None
        assert self._sigma2_log_weights is not None
        theta = self._as_theta_batch(theta)[0]
        X_new = as_2d_points(X_new, dtype=self.dtype, device=self.device)

        eta_mean, eta_cov, jac_mean, jac_cov, _ = self._geometry_posterior(theta)
        jac_samples, tail_cov, _, _, _, _ = self._jacobian_active_tail_nodes(jac_mean, jac_cov)
        n_new = int(X_new.shape[0])
        all_points = torch.cat([self.X_field, X_new], dim=0)
        k_all_unit, _, _, _, _ = self._probabilistic_projected_covariance_batch(
            all_points,
            jac_samples,
            tail_covariance=tail_cov,
        )
        k_all_unit = k_all_unit[0]
        k_oo_unit = k_all_unit[: self.n_field, : self.n_field]
        k_no_unit = k_all_unit[self.n_field : self.n_field + n_new, : self.n_field]
        k_nn_unit = k_all_unit[self.n_field : self.n_field + n_new, self.n_field : self.n_field + n_new]

        eta_cov = symmetrize(eta_cov[: self.n_field, : self.n_field])
        n_sigma = int(self._sigma2_nodes.numel())
        obs_base = symmetrize(self._observation_noise_matrix() + eta_cov)
        obs_covs = symmetrize(
            obs_base.reshape(1, self.n_field, self.n_field)
            + self._sigma2_nodes.reshape(n_sigma, 1, 1) * k_oo_unit.reshape(1, self.n_field, self.n_field)
        )
        residuals = (self.y_field.reshape(1, self.n_field) - eta_mean.reshape(1, self.n_field)).expand(n_sigma, -1)
        log_likes, chols, alphas, _ = self._component_gaussian_terms(residuals, obs_covs)
        log_terms = log_likes + self._sigma2_log_weights.reshape(-1)
        weights = torch.exp(log_terms - torch.logsumexp(log_terms, dim=0))

        sigma2 = self._sigma2_nodes.reshape(n_sigma, 1, 1)
        cross = sigma2 * k_no_unit.reshape(1, n_new, self.n_field)
        prior = sigma2 * k_nn_unit.reshape(1, n_new, n_new)
        means = torch.bmm(cross, alphas)
        solved = torch.cholesky_solve(cross.transpose(1, 2), chols)
        covs = symmetrize(prior - torch.bmm(cross, solved))
        return {
            "weights": weights,
            "means": means,
            "covariances": covs,
            "sigma2": self._sigma2_nodes.reshape(-1),
            "geometry_index": torch.zeros(n_sigma, dtype=torch.long, device=self.device),
            "sigma2_index": torch.arange(n_sigma, dtype=torch.long, device=self.device),
        }

    def posterior_discrepancy(self, X_new: Tensor, theta: Tensor) -> ConditionalGaussian:
        mixture = self.posterior_discrepancy_mixture(X_new, theta)
        weights = mixture["weights"]
        means = mixture["means"]
        covs = mixture["covariances"]
        mean = torch.sum(weights.reshape(-1, 1, 1) * means, dim=0)
        second = torch.sum(weights.reshape(-1, 1, 1) * (covs + means @ means.transpose(1, 2)), dim=0)
        covariance = symmetrize(second - mean @ mean.T)
        return ConditionalGaussian(mean=mean, covariance=covariance)

    def update_geometry_from_posterior(
        self,
        samples: Tensor,
        *,
        max_samples: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> dict[str, object]:
        result = super().update_geometry_from_posterior(samples, max_samples=max_samples, seed=seed)
        result.pop("tangent_projection_samples", None)
        result.pop("sigma2_quadrature_points", None)
        result.pop("sigma2_prior_alpha", None)
        result.pop("sigma2_prior_beta", None)
        result.update(
            {
                "geometry_mode": self.geometry_mode_label,
                "geometry_theory": self.geometry_theory_label,
                "orthogonality": "probabilistic orthogonal Gaussian closure of conditional hard OGP mixture",
                "outer_state": "[theta, log_sigma_delta2]",
                "random_geometry_marginalized": True,
                "geometry_marginalization": "second_moment_gaussian_closure_over_random_tangent_spaces",
                "geometry_closure": self.geometry_closure,
                "geometry_active_rank": self.geometry_active_rank,
                "active_rank_limit": self._active_rank_limit(),
                "geometry_component_rule": "theta_local_2r_rank_cubature_for_Qbar_estimation",
                "cubature_nodes_per_theta": "2 * rank_num(Sigma_M(theta))",
                "amplitude_treatment": "sampled_sigma_delta2_outer_tmcmc",
                "sigma2_quadrature_points": 0,
                "sigma2_prior_alpha": None,
                "sigma2_prior_beta": None,
            }
        )
        return result

    def hyperparameters(self) -> dict[str, object]:
        result = super().hyperparameters()
        result.pop("tangent_projection_samples", None)
        result.update(
            {
                "model": "RTKOH-POGC",
                "geometry_mode": self.geometry_mode_label,
                "geometry_theory": self.geometry_theory_label,
                "geometry_marginalization": "probabilistic_orthogonal_gaussian_closure",
                "geometry_closure": self.geometry_closure,
                "geometry_active_rank": self.geometry_active_rank,
                "active_rank_limit": self._active_rank_limit(),
                "geometry_component_rule": "theta_local_2r_rank_cubature_for_Qbar_estimation",
                "cubature_nodes_per_theta": "2 * rank_num(Sigma_M(theta))",
                "outputscale": None,
                "outputscale_semantics": "sampled sigma_delta2 in outer POGC posterior",
                "outputscale_estimated": False,
                "sigma2_prior_alpha": None,
                "sigma2_prior_beta": None,
                "sigma2_quadrature_points": 0,
                "likelihood_acceleration": "single_gaussian_closure_covariance_at_sampled_sigma_delta2",
            }
        )
        return result

    def method_report(self) -> dict[str, object]:
        return {
            "method": "RTKOH-POGC",
            "definition": "probabilistic_orthogonal_gaussian_closure",
            "prior": "second_order_gaussian_closure_of_rtkoh_random_tangent_space_mixture",
            "outer_inference_target": "fixed-sigma_delta2 Gaussian-closure likelihood for outer sampling",
            "pathwise_or_slice_mixture": False,
            "geometry_marginalization": "mean_projection_correction_over_random_tangent_spaces",
            "geometry_closure": self.geometry_closure,
            "geometry_active_rank": self.geometry_active_rank,
            "active_rank_limit": self._active_rank_limit(),
            "geometry_component_rule": "theta_local_2r_rank_cubature_for_Qbar_estimation",
            "cubature_nodes_per_theta": "2 * rank_num(Sigma_M(theta))",
            "adaptive_mixture": bool(self.adaptive_mixture),
            "tangent_integration_rule": self.tangent_integration_rule,
            "tangent_projection_pilot": dict(self.tangent_projection_pilot),
            "amplitude_treatment": "hierarchical_sigma_delta2",
            "outputscale_estimated": False,
            "likelihood_acceleration": "single_closed_gaussian_covariance_at_sampled_sigma_delta2",
            "theta_eval_parallel": "cpu_threaded_unique_theta" if self._theta_parallel_available() else "serial",
            "theta_eval_workers": int(self.theta_eval_workers),
        }
