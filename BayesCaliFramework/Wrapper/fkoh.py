# -*- coding: utf-8 -*-
"""Full Bayesian Kennedy-O'Hagan wrapper."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch

from BayesCaliFramework.Inference import (
    FullKOHCalibrator,
    FullKOHData,
    FullKOHBlockKernel,
    FullKOHLikelihood,
    FullKOHParameterPrior,
    PriorConfig,
    ThetaPrior,
)
from BayesCaliFramework.Inference.fkoh.likelihood import _stable_cholesky

Tensor = torch.Tensor


class FKOH:
    """Full Bayesian KOH over theta and GP hyperparameters.

    Unlike modular KOH wrappers, FKOH does not take a fitted emulator.  It uses
    field observations and simulator runs directly, constructs the KOH joint GP,
    and samples the joint state with TMCMC.
    """

    def __init__(
        self,
        *,
        theta_prior: ThetaPrior | Sequence[PriorConfig] | Sequence[tuple[float, float]],
        X_field: Tensor,
        y_field: Tensor,
        theta_sim: Tensor,
        y_sim: Tensor,
        X_sim: Optional[Tensor] = None,
        obs_noise_var: Optional[float] = None,
        sim_noise_var: Optional[float] = 1e-8,
        parameter_prior: Optional[FullKOHParameterPrior] = None,
        kernel: str = "rbf",
        use_discrepancy: bool = True,
        jitter: float = 1e-8,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> None:
        self.dtype = dtype
        self.device = torch.device("cpu") if device is None else torch.device(device)
        self.data = FullKOHData.from_tensors(
            X_field=X_field,
            y_field=y_field,
            X_sim=X_sim,
            theta_sim=theta_sim,
            y_sim=y_sim,
            dtype=self.dtype,
            device=self.device,
        )
        self.parameter_prior = (
            parameter_prior
            if parameter_prior is not None
            else FullKOHParameterPrior.from_data(
                theta_prior=theta_prior,
                data=self.data,
                obs_noise_var=obs_noise_var,
                sim_noise_var=sim_noise_var,
                dtype=self.dtype,
                device=self.device,
            )
        )
        self.kernel = FullKOHBlockKernel(
            dim_x=self.data.dim_x,
            dim_theta=self.data.dim_theta,
            kernel=kernel,  # type: ignore[arg-type]
            jitter=jitter,
        )
        self.use_discrepancy = bool(use_discrepancy)
        self.likelihood = FullKOHLikelihood(
            data=self.data,
            parameter_prior=self.parameter_prior,
            kernel=self.kernel,
            use_discrepancy=self.use_discrepancy,
        )
        self.calibrator: Optional[FullKOHCalibrator] = None
        self.is_fitted = False

    def fit(
        self,
        *,
        n_particles: int = 500,
        n_mh_steps: int = 20,
        initial_beta: float = 0.2,
        target_cov: float = 1.0,
        adapt_beta: bool = True,
        proposal_type: str = "hybrid_mixture",
        mcmc_verbose: bool = False,
        seed: Optional[int] = None,
    ) -> "FKOH":
        self.calibrator = FullKOHCalibrator(
            likelihood=self.likelihood,
            parameter_prior=self.parameter_prior,
        )
        self.calibrator.run(
            n_particles=n_particles,
            n_mh_steps=n_mh_steps,
            initial_beta=initial_beta,
            target_cov=target_cov,
            adapt_beta=adapt_beta,
            proposal_type=proposal_type,
            verbose=mcmc_verbose,
            seed=seed,
        )
        self.is_fitted = True
        return self

    def posterior_samples(self) -> np.ndarray:
        if not self.is_fitted or self.calibrator is None:
            raise RuntimeError("call fit() before requesting posterior samples")
        return self.calibrator.get_samples_numpy()

    def posterior_theta_samples(self, *, n_samples: Optional[int] = None) -> np.ndarray:
        if not self.is_fitted or self.calibrator is None:
            raise RuntimeError("call fit() before requesting posterior samples")
        return self.calibrator.get_theta_samples(n_samples=n_samples).detach().cpu().numpy()

    def posterior_summary(self) -> dict:
        if not self.is_fitted or self.calibrator is None:
            raise RuntimeError("call fit() before requesting posterior summary")
        summary = dict(self.calibrator.summary_dict())
        return {key: value for key, value in summary.items() if not (key.endswith("ci_lower") or key.endswith("ci_upper"))}

    def _select_samples(self, n_samples: Optional[int]) -> Tensor:
        if self.calibrator is None:
            raise RuntimeError("call fit() before prediction")
        samples = self.calibrator.get_samples()
        if n_samples is not None and int(n_samples) < samples.shape[0]:
            indices = torch.randperm(samples.shape[0], device=samples.device)[: int(n_samples)]
            return samples.index_select(0, indices)
        return samples

    @staticmethod
    def _to_numpy(value: Tensor) -> np.ndarray:
        return value.detach().cpu().numpy()

    def predict_with_uncertainty(
        self,
        X_new: Tensor,
        *,
        n_samples: Optional[int] = None,
        include_obs_noise: bool = False,
    ) -> dict[str, np.ndarray]:
        if not self.is_fitted:
            raise RuntimeError("call fit() before prediction")
        X_new = torch.as_tensor(X_new, dtype=self.dtype, device=self.device)
        if X_new.ndim == 1:
            X_new = X_new.reshape(-1, 1)
        samples = self._select_samples(n_samples)
        mean_terms = []
        variance_terms = []
        emulator_variance_terms = []
        discrepancy_variance_terms = []
        cross_terms = []
        for idx in range(samples.shape[0]):
            terms = self.likelihood.predict_zeta(
                samples[idx],
                X_new,
                include_obs_noise=False,
            )
            mean_terms.append(terms["mean"])
            variance_terms.append(terms["variance"])
            emulator_variance_terms.append(terms["emulator_variance"])
            discrepancy_variance_terms.append(terms["discrepancy_variance"])
            cross_terms.append(terms["emulator_discrepancy_cross_variance"])

        mean_samples = torch.stack(mean_terms, dim=0).to(torch.float64)
        variance_samples = torch.stack(variance_terms, dim=0).to(torch.float64)
        pred_mean = torch.mean(mean_samples, dim=0)
        var_parameter = torch.var(mean_samples, dim=0, unbiased=False)
        var_conditional = torch.mean(torch.clamp(variance_samples, min=0.0), dim=0)
        var_obs_noise = (
            torch.full_like(var_parameter, self.data.output_variance_scale() * 0.0)
            if not include_obs_noise
            else torch.mean(torch.stack([self.parameter_prior.unpack(sample).obs_noise_var for sample in samples])).reshape(())
            * torch.ones_like(var_parameter)
        )
        var_total = torch.clamp(var_parameter + var_conditional + var_obs_noise, min=0.0)

        var_emulator = torch.mean(torch.clamp(torch.stack(emulator_variance_terms, dim=0).to(torch.float64), min=0.0), dim=0)
        var_discrepancy = torch.mean(torch.clamp(torch.stack(discrepancy_variance_terms, dim=0).to(torch.float64), min=0.0), dim=0)
        var_cross = torch.mean(torch.stack(cross_terms, dim=0).to(torch.float64), dim=0)

        return {
            "mean": self._to_numpy(pred_mean),
            "var_total": self._to_numpy(var_total),
            "var": self._to_numpy(var_total),
            "std": self._to_numpy(torch.sqrt(var_total)),
            "std_total": self._to_numpy(torch.sqrt(var_total)),
            "var_parameter": self._to_numpy(torch.clamp(var_parameter, min=0.0)),
            "std_parameter": self._to_numpy(torch.sqrt(torch.clamp(var_parameter, min=0.0))),
            "var_theta": self._to_numpy(torch.clamp(var_parameter, min=0.0)),
            "std_theta": self._to_numpy(torch.sqrt(torch.clamp(var_parameter, min=0.0))),
            "var_conditional": self._to_numpy(torch.clamp(var_conditional, min=0.0)),
            "std_conditional": self._to_numpy(torch.sqrt(torch.clamp(var_conditional, min=0.0))),
            "var_emulator": self._to_numpy(var_emulator),
            "std_emulator": self._to_numpy(torch.sqrt(torch.clamp(var_emulator, min=0.0))),
            "var_discrepancy": self._to_numpy(var_discrepancy),
            "std_discrepancy": self._to_numpy(torch.sqrt(torch.clamp(var_discrepancy, min=0.0))),
            "var_delta": self._to_numpy(var_discrepancy),
            "std_delta": self._to_numpy(torch.sqrt(torch.clamp(var_discrepancy, min=0.0))),
            "var_emulator_discrepancy_cross": self._to_numpy(var_cross),
            "var_obs_noise": self._to_numpy(var_obs_noise),
            "var_total_decomposed": self._to_numpy(var_total),
            "std_total_decomposed": self._to_numpy(torch.sqrt(var_total)),
        }

    def predict_discrepancy_with_uncertainty(
        self,
        X_new: Tensor,
        *,
        n_samples: Optional[int] = None,
    ) -> dict[str, np.ndarray]:
        """Return the marginal posterior of the KOH discrepancy component.

        The returned variance applies the law of total variance over posterior
        state samples:

            Var[delta(x)] = Var_state(E[delta(x) | state])
                          + E_state(Var[delta(x) | state]).
        """
        if not self.is_fitted:
            raise RuntimeError("call fit() before prediction")
        X_new = torch.as_tensor(X_new, dtype=self.dtype, device=self.device)
        if X_new.ndim == 1:
            X_new = X_new.reshape(-1, 1)
        samples = self._select_samples(n_samples)
        mean_terms = []
        variance_terms = []
        likelihood = self.likelihood
        for idx in range(samples.shape[0]):
            state = samples[idx]
            theta, params = likelihood._kernel_params_from_state(state)
            train_inputs = likelihood.data.stacked_inputs(theta)
            target_inputs = likelihood.data.target_inputs(theta, X_new)
            Kxx = likelihood.kernel.training_covariance(
                train_inputs,
                n_field=likelihood.data.n_field,
                params=params,
                use_discrepancy=likelihood.use_discrepancy,
            )
            chol = _stable_cholesky(Kxx)
            alpha = torch.cholesky_solve(likelihood.y.reshape(-1, 1), chol)
            delta_cross = likelihood.kernel.delta_cross_covariance(
                train_inputs,
                target_inputs,
                n_field=likelihood.data.n_field,
                params=params,
            )
            if likelihood.use_discrepancy:
                delta_tt = likelihood.kernel.delta_target_covariance(target_inputs, params)
            else:
                delta_tt = torch.zeros(
                    target_inputs.shape[0],
                    target_inputs.shape[0],
                    dtype=target_inputs.dtype,
                    device=target_inputs.device,
                )
            delta_mean = (delta_cross.T @ alpha)[:, 0]
            delta_covariance = delta_tt - delta_cross.T @ torch.cholesky_solve(delta_cross, chol)
            delta_covariance = 0.5 * (delta_covariance + delta_covariance.T)
            mean_terms.append(delta_mean)
            variance_terms.append(torch.clamp(torch.diagonal(delta_covariance), min=0.0))

        mean_samples = torch.stack(mean_terms, dim=0).to(torch.float64)
        variance_samples = torch.stack(variance_terms, dim=0).to(torch.float64)
        pred_mean = torch.mean(mean_samples, dim=0)
        var_state = torch.var(mean_samples, dim=0, unbiased=False)
        var_conditional = torch.mean(torch.clamp(variance_samples, min=0.0), dim=0)
        var_total = torch.clamp(var_state + var_conditional, min=0.0)
        return {
            "mean": self._to_numpy(pred_mean),
            "var_total": self._to_numpy(var_total),
            "var": self._to_numpy(var_total),
            "std": self._to_numpy(torch.sqrt(var_total)),
            "std_total": self._to_numpy(torch.sqrt(var_total)),
            "var_state": self._to_numpy(torch.clamp(var_state, min=0.0)),
            "std_state": self._to_numpy(torch.sqrt(torch.clamp(var_state, min=0.0))),
            "var_conditional": self._to_numpy(torch.clamp(var_conditional, min=0.0)),
            "std_conditional": self._to_numpy(torch.sqrt(torch.clamp(var_conditional, min=0.0))),
        }

    def predict_decomposed_std(
        self,
        X_new: Tensor,
        *,
        n_samples: Optional[int] = None,
        include_obs_noise: bool = False,
        return_dict: bool = False,
    ) -> np.ndarray | dict[str, np.ndarray | list[str]]:
        """Return posterior mean and decomposed predictive STD columns."""
        result = self.predict_with_uncertainty(
            X_new,
            n_samples=n_samples,
            include_obs_noise=include_obs_noise,
        )
        column_names = ["mean", "std_parameter", "std_emulator", "std_discrepancy", "std_total"]
        columns = np.column_stack(
            [
                np.asarray(result["mean"], dtype=float).reshape(-1),
                np.asarray(result["std_parameter"], dtype=float).reshape(-1),
                np.asarray(result["std_emulator"], dtype=float).reshape(-1),
                np.asarray(result["std_discrepancy"], dtype=float).reshape(-1),
                np.asarray(result["std_total"], dtype=float).reshape(-1),
            ]
        )
        if return_dict:
            return {"columns": columns, "column_names": column_names}
        return columns

    def predict(self, X_new: Tensor, *, n_samples: Optional[int] = None, include_obs_noise: bool = False) -> tuple[np.ndarray, np.ndarray]:
        result = self.predict_with_uncertainty(
            X_new,
            n_samples=n_samples,
            include_obs_noise=include_obs_noise,
        )
        return result["mean"], result["std"]

    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted else "not fitted"
        return (
            "FKOH(\n"
            f"  dim_x={self.data.dim_x},\n"
            f"  dim_theta={self.data.dim_theta},\n"
            f"  n_field={self.data.n_field},\n"
            f"  n_sim={self.data.n_sim},\n"
            f"  state_dim={self.parameter_prior.spec.dim_state},\n"
            f"  status={status}\n"
            ")"
        )
