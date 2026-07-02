# -*- coding: utf-8 -*-
"""Posterior-reweighted EIG acquisition for scalar calibration emulators.

The acquisition uses the current calibration posterior samples as an empirical
reference measure.  For each candidate simulator run, fantasy responses are
drawn from the current emulator posterior.  The emulator is then conditioned on
each fantasy response while the existing OKOH/POGC likelihood is re-evaluated on
the same full posterior state samples.  This yields an importance-sampling
approximation to the posterior change induced by the candidate run.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Literal, Optional, Sequence

import numpy as np
import torch

from BayesCaliFramework.Simulator.gp_training import EmulatorGeometryPosterior, ScalarEmulator

Tensor = torch.Tensor
FantasyStrategy = Literal["gauss_hermite", "sample"]


@dataclass
class JointEIGResult:
    """Container returned by the posterior-reweighted EIG selectors."""

    selected_x: Tensor
    selected_theta: Tensor
    selected_inputs: Tensor
    selected_indices: Tensor
    selected_scores: Tensor
    selected_fantasy_values: Tensor
    candidate_x: Tensor
    candidate_theta: Tensor
    candidate_inputs: Tensor
    score_history: Tensor
    ess_history: Tensor
    state_samples: Tensor
    current_log_likelihood: Tensor
    metadata: dict[str, Any]

    def as_numpy(self) -> dict[str, Any]:
        """Return a NumPy-friendly dictionary for saving in artifacts."""

        def to_numpy(value: Tensor) -> np.ndarray:
            return value.detach().cpu().numpy()

        result: dict[str, Any] = {
            "selected_x": to_numpy(self.selected_x),
            "selected_theta": to_numpy(self.selected_theta),
            "selected_inputs": to_numpy(self.selected_inputs),
            "selected_indices": to_numpy(self.selected_indices),
            "selected_scores": to_numpy(self.selected_scores),
            "selected_fantasy_values": to_numpy(self.selected_fantasy_values),
            "candidate_x": to_numpy(self.candidate_x),
            "candidate_theta": to_numpy(self.candidate_theta),
            "candidate_inputs": to_numpy(self.candidate_inputs),
            "score_history": to_numpy(self.score_history),
            "ess_history": to_numpy(self.ess_history),
            "state_samples": to_numpy(self.state_samples),
            "current_log_likelihood": to_numpy(self.current_log_likelihood),
        }
        result["metadata"] = dict(self.metadata)
        return result


def _as_bounds(
    bounds: Tensor | np.ndarray | Sequence[tuple[float, float]] | Sequence[Sequence[float]],
    *,
    dim: Optional[int],
    name: str,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    value = torch.as_tensor(bounds, dtype=dtype, device=device)
    if value.ndim != 2:
        raise ValueError(f"{name} must be a 2D array with shape [dim, 2] or [2, dim]")
    if value.shape[-1] == 2:
        out = value
    elif value.shape[0] == 2:
        out = value.T
    else:
        raise ValueError(f"{name} must have shape [dim, 2] or [2, dim]")
    if dim is not None and int(out.shape[0]) != int(dim):
        raise ValueError(f"{name} dimension mismatch: expected {dim}, got {int(out.shape[0])}")
    if torch.any(out[:, 1] <= out[:, 0]):
        raise ValueError(f"{name} upper bounds must be larger than lower bounds")
    return out


def _as_matrix(
    value: Tensor | np.ndarray | Sequence[float] | Sequence[Sequence[float]],
    *,
    dim: int,
    name: str,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    out = torch.as_tensor(value, dtype=dtype, device=device)
    if out.ndim == 1:
        if dim == 1:
            out = out.reshape(-1, 1)
        elif out.numel() == dim:
            out = out.reshape(1, dim)
        else:
            raise ValueError(f"{name} is 1D but cannot be reshaped to dimension {dim}")
    if out.ndim != 2 or int(out.shape[1]) != int(dim):
        raise ValueError(f"{name} must have shape [n, {dim}], got {tuple(out.shape)}")
    return out


def _sobol_uniform(bounds: Tensor, n_points: int, *, seed: Optional[int]) -> Tensor:
    dim = int(bounds.shape[0])
    engine = torch.quasirandom.SobolEngine(dim, scramble=True, seed=seed)
    unit = engine.draw(int(n_points)).to(dtype=bounds.dtype, device=bounds.device)
    return bounds[:, 0].reshape(1, -1) + unit * (bounds[:, 1] - bounds[:, 0]).reshape(1, -1)


def _random_uniform(bounds: Tensor, n_points: int, *, seed: Optional[int]) -> Tensor:
    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(int(seed))
    unit = torch.rand((int(n_points), int(bounds.shape[0])), generator=generator, dtype=bounds.dtype)
    unit = unit.to(device=bounds.device)
    return bounds[:, 0].reshape(1, -1) + unit * (bounds[:, 1] - bounds[:, 0]).reshape(1, -1)


def _lhs_uniform(bounds: Tensor, n_points: int, *, seed: Optional[int]) -> Tensor:
    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(int(seed))
    n = int(n_points)
    dim = int(bounds.shape[0])
    unit = torch.empty((n, dim), dtype=bounds.dtype)
    base = torch.arange(n, dtype=bounds.dtype).reshape(-1, 1)
    for dim_index in range(dim):
        jitter = torch.rand((n, 1), generator=generator, dtype=bounds.dtype)
        perm = torch.randperm(n, generator=generator)
        unit[:, dim_index] = ((base + jitter) / float(n)).reshape(-1).index_select(0, perm)
    unit = unit.to(device=bounds.device)
    return bounds[:, 0].reshape(1, -1) + unit * (bounds[:, 1] - bounds[:, 0]).reshape(1, -1)


def _draw_uniform(
    bounds: Tensor,
    n_points: int,
    *,
    sampler: Literal["sobol", "random", "lhs"],
    seed: Optional[int],
) -> Tensor:
    if int(n_points) <= 0:
        raise ValueError("n_points must be positive")
    if sampler == "sobol":
        return _sobol_uniform(bounds, int(n_points), seed=seed)
    if sampler == "random":
        return _random_uniform(bounds, int(n_points), seed=seed)
    if sampler == "lhs":
        return _lhs_uniform(bounds, int(n_points), seed=seed)
    raise ValueError("sampler must be 'sobol', 'random', or 'lhs'")


def _subsample_rows_with_indices(
    values: Tensor,
    *,
    max_rows: Optional[int],
    seed: Optional[int],
) -> tuple[Tensor, Tensor]:
    if max_rows is None or int(max_rows) >= int(values.shape[0]):
        indices = torch.arange(int(values.shape[0]), dtype=torch.long, device=values.device)
        return values, indices
    if int(max_rows) <= 0:
        raise ValueError("max_rows must be positive when provided")
    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(int(seed))
    indices_cpu = torch.randperm(int(values.shape[0]), generator=generator)[: int(max_rows)]
    indices = indices_cpu.to(device=values.device)
    return values.index_select(0, indices), indices


def _systematic_state_rows_with_indices(
    values: Tensor,
    *,
    max_rows: Optional[int],
) -> tuple[Tensor, Tensor]:
    if max_rows is None or int(max_rows) >= int(values.shape[0]):
        indices = torch.arange(int(values.shape[0]), dtype=torch.long, device=values.device)
        return values, indices
    if int(max_rows) <= 0:
        raise ValueError("max_rows must be positive when provided")
    order = torch.argsort(values[:, 0])
    positions = torch.linspace(
        0,
        int(values.shape[0]) - 1,
        steps=int(max_rows),
        dtype=torch.float64,
        device=values.device,
    ).round().to(dtype=torch.long)
    indices = order.index_select(0, positions)
    return values.index_select(0, indices), indices


def _build_joint_grid(x_values: Tensor, theta_values: Tensor) -> Tensor:
    n_x = int(x_values.shape[0])
    n_theta = int(theta_values.shape[0])
    x_rep = x_values.repeat(n_theta, 1)
    theta_rep = theta_values.repeat_interleave(n_x, dim=0)
    return torch.cat([x_rep, theta_rep], dim=1)


def _split_inputs(inputs: Tensor, *, dim_x: int) -> tuple[Tensor, Tensor]:
    return inputs[:, :dim_x], inputs[:, dim_x:]


def _training_inputs(emulator: ScalarEmulator) -> Optional[Tensor]:
    if emulator.x_train is None or emulator.theta_train is None:
        return None
    return torch.cat([emulator.x_train, emulator.theta_train], dim=1)


def _mask_existing(
    candidate_inputs: Tensor,
    *,
    existing_inputs: Optional[Tensor],
    exclusion_radius: Optional[float],
    duplicate_atol: float,
) -> Tensor:
    keep = torch.ones(candidate_inputs.shape[0], dtype=torch.bool, device=candidate_inputs.device)
    if existing_inputs is None or int(existing_inputs.numel()) == 0:
        return keep
    existing_inputs = torch.as_tensor(
        existing_inputs,
        dtype=candidate_inputs.dtype,
        device=candidate_inputs.device,
    )
    if existing_inputs.ndim != 2 or existing_inputs.shape[1] != candidate_inputs.shape[1]:
        raise ValueError(
            "existing_inputs must have shape "
            f"[n, {candidate_inputs.shape[1]}], got {tuple(existing_inputs.shape)}"
        )
    radius = duplicate_atol if exclusion_radius is None else float(exclusion_radius)
    if radius < 0:
        raise ValueError("exclusion_radius must be nonnegative")
    for start in range(0, candidate_inputs.shape[0], 2048):
        stop = min(start + 2048, candidate_inputs.shape[0])
        distances = torch.cdist(candidate_inputs[start:stop], existing_inputs)
        keep[start:stop] = torch.min(distances, dim=1).values > radius
    return keep


def _cholesky_with_jitter(matrix: Tensor, *, jitter: float) -> Tensor:
    matrix = 0.5 * (matrix + matrix.T)
    eye = torch.eye(matrix.shape[0], dtype=matrix.dtype, device=matrix.device)
    current = max(float(jitter), 0.0)
    for _ in range(8):
        try:
            return torch.linalg.cholesky(matrix + current * eye)
        except RuntimeError:
            current = 1e-12 if current <= 0.0 else current * 10.0
    return torch.linalg.cholesky(matrix + current * eye)


def _symmetrize(matrix: Tensor) -> Tensor:
    return 0.5 * (matrix + matrix.transpose(-1, -2))


class FantasyScalarEmulator(ScalarEmulator):
    """Scalar emulator conditioned on pending/fantasy simulator responses.

    The wrapper keeps the trained GP hyperparameters fixed and applies the
    Gaussian conditioning formula in posterior space.  It is deliberately a
    ``ScalarEmulator`` subclass so the existing observation adapter and
    discrepancy likelihoods can use it without special cases.
    """

    def __init__(
        self,
        base: ScalarEmulator,
        condition_inputs: Tensor,
        condition_values: Tensor,
        *,
        observation_noise: float = 0.0,
        jitter: float = 1e-10,
    ) -> None:
        if not base.is_fitted or base.gp is None:
            raise RuntimeError("base emulator must be fitted before fantasy conditioning")
        if int(base.output_dim) != 1:
            raise ValueError("FantasyScalarEmulator currently supports scalar outputs only")
        self.base = base
        self.config = base.config
        self.device = base.device
        self.dtype = base.dtype
        self.dim_x = int(base.dim_x)
        self.dim_theta = int(base.dim_theta)
        self.output_dim = int(base.output_dim)
        self.gp = base.gp
        self.x_train = base.x_train
        self.theta_train = base.theta_train
        self.is_fitted = True
        self.condition_inputs = torch.as_tensor(condition_inputs, dtype=self.dtype, device=self.device)
        if self.condition_inputs.ndim == 1:
            self.condition_inputs = self.condition_inputs.reshape(1, -1)
        expected_dim = self.dim_x + self.dim_theta
        if self.condition_inputs.ndim != 2 or int(self.condition_inputs.shape[1]) != expected_dim:
            raise ValueError(
                "condition_inputs must have shape "
                f"[n, {expected_dim}], got {tuple(self.condition_inputs.shape)}"
            )
        self.condition_values = torch.as_tensor(condition_values, dtype=self.dtype, device=self.device).reshape(-1)
        if int(self.condition_values.numel()) != int(self.condition_inputs.shape[0]):
            raise ValueError("condition_values length must match condition_inputs")
        self.observation_noise = float(observation_noise)
        self.jitter = float(jitter)
        self._condition_cholesky: Optional[Tensor] = None
        self._condition_alpha: Optional[Tensor] = None
        self._condition_mean: Optional[Tensor] = None
        self._condition_covariance: Optional[Tensor] = None
        self._build_conditioning_state()

    @property
    def has_conditions(self) -> bool:
        return int(self.condition_inputs.shape[0]) > 0

    def _build_conditioning_state(self) -> None:
        if not self.has_conditions:
            return
        assert self.base.gp is not None
        mean, covariance = self.base.gp.posterior_full(self.condition_inputs, include_noise=False)
        mean_vec = mean[:, 0].to(dtype=self.dtype, device=self.device)
        covariance_matrix = covariance[0].to(dtype=self.dtype, device=self.device)
        eye = torch.eye(covariance_matrix.shape[0], dtype=self.dtype, device=self.device)
        covariance_matrix = _symmetrize(covariance_matrix + self.observation_noise * eye)
        chol = _cholesky_with_jitter(covariance_matrix, jitter=self.jitter)
        residual = (self.condition_values - mean_vec).reshape(-1, 1)
        alpha = torch.cholesky_solve(residual, chol).reshape(-1)
        self._condition_cholesky = chol
        self._condition_alpha = alpha
        self._condition_mean = mean_vec
        self._condition_covariance = covariance_matrix

    def _value_cross_to_conditions(self, query_inputs: Tensor) -> Tensor:
        if not self.has_conditions:
            return torch.empty(
                (query_inputs.shape[0], 0),
                dtype=self.dtype,
                device=self.device,
            )
        assert self.base.gp is not None
        cross = self.base.gp._posterior_cross_covariance_by_output(query_inputs, self.condition_inputs)
        return cross[0].to(dtype=self.dtype, device=self.device)

    def _condition_covariance_update(self, cross: Tensor) -> Tensor:
        if not self.has_conditions:
            return torch.zeros(
                (cross.shape[0], cross.shape[0]),
                dtype=self.dtype,
                device=self.device,
            )
        assert self._condition_cholesky is not None
        solve = torch.cholesky_solve(cross.T, self._condition_cholesky)
        return cross @ solve

    def _condition_mean_update(self, cross: Tensor) -> Tensor:
        if not self.has_conditions:
            return torch.zeros((cross.shape[0],), dtype=self.dtype, device=self.device)
        assert self._condition_alpha is not None
        return cross @ self._condition_alpha

    def _condition_value_posterior(
        self,
        value_inputs: Tensor,
        *,
        include_noise: bool = False,
    ) -> tuple[Tensor, Tensor]:
        assert self.base.gp is not None
        mean, covariance = self.base.gp.posterior_full(value_inputs, include_noise=include_noise)
        mean_vec = mean[:, 0].to(dtype=self.dtype, device=self.device)
        covariance_matrix = covariance[0].to(dtype=self.dtype, device=self.device)
        if not self.has_conditions:
            return mean_vec, _symmetrize(covariance_matrix)
        cross = self._value_cross_to_conditions(value_inputs)
        mean_vec = mean_vec + self._condition_mean_update(cross)
        covariance_matrix = covariance_matrix - self._condition_covariance_update(cross)
        return mean_vec, _symmetrize(covariance_matrix)

    def mean(self, x: Tensor, theta: Tensor) -> Tensor:
        value_inputs = self._pair_inputs(x, theta)
        mean_vec, _ = self._condition_value_posterior(value_inputs, include_noise=False)
        return mean_vec.reshape(-1, 1)

    def value_posterior(
        self,
        x: Tensor,
        theta: Tensor,
        *,
        include_noise: bool = False,
    ) -> tuple[Tensor, Tensor]:
        value_inputs = self._pair_inputs(x, theta)
        return self._condition_value_posterior(value_inputs, include_noise=include_noise)

    def predict(
        self,
        x: Tensor,
        theta: Tensor,
        return_std: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        mean_vec, covariance = self.value_posterior(x, theta, include_noise=False)
        mean = mean_vec.reshape(-1, 1)
        if not return_std:
            return mean
        std = torch.sqrt(torch.clamp(torch.diagonal(covariance), min=0.0)).reshape(-1, 1)
        return mean, std

    def __call__(self, x: Tensor, theta: Tensor) -> Tensor:
        return self.mean(x, theta)

    def _jacobian_condition_blocks(self, jacobian_inputs: Tensor) -> tuple[Tensor, Tensor]:
        """Return base Jacobian mean and Cov(f(condition), J(query))."""

        theta_dims = torch.arange(
            self.dim_x,
            self.dim_x + self.dim_theta,
            dtype=torch.long,
            device=self.device,
        )
        if not self.has_conditions:
            jacobian = self.base.gp.mean_jacobian(jacobian_inputs)
            return jacobian[:, 0, self.dim_x :], torch.empty(
                (0, jacobian_inputs.shape[0] * self.dim_theta),
                dtype=self.dtype,
                device=self.device,
            )
        assert self.base.gp is not None
        posterior = self.base.gp.value_jacobian_posterior(
            self.condition_inputs,
            jacobian_inputs=jacobian_inputs,
            jacobian_dims=theta_dims,
            include_value_noise=False,
        )
        jacobian_mean = posterior.jacobian_mean[:, 0, :].to(dtype=self.dtype, device=self.device)
        condition_jacobian_covariance = posterior.value_jacobian_covariance[0].to(
            dtype=self.dtype,
            device=self.device,
        )
        return jacobian_mean, condition_jacobian_covariance

    def mean_jacobian_theta(self, x: Tensor, theta: Tensor) -> Tensor:
        jacobian_inputs = self._pair_inputs(x, theta)
        jacobian_mean, condition_jacobian_covariance = self._jacobian_condition_blocks(jacobian_inputs)
        if self.has_conditions:
            update_flat = condition_jacobian_covariance.T @ self._condition_alpha  # type: ignore[operator]
            jacobian_mean = jacobian_mean + update_flat.reshape(jacobian_inputs.shape[0], self.dim_theta)
        return jacobian_mean.reshape(jacobian_inputs.shape[0], 1, self.dim_theta)

    def geometry_posterior(
        self,
        x: Tensor,
        theta: Tensor,
        *,
        jacobian_x: Optional[Tensor] = None,
        jacobian_theta: Optional[Tensor] = None,
        include_value_noise: bool = False,
    ) -> EmulatorGeometryPosterior:
        value_inputs = self._pair_inputs(x, theta)
        if jacobian_x is None:
            jacobian_x = x
        if jacobian_theta is None:
            jacobian_theta = theta
        jacobian_inputs = self._pair_inputs(jacobian_x, jacobian_theta)
        base = self.base.geometry_posterior(
            x,
            theta,
            jacobian_x=jacobian_x,
            jacobian_theta=jacobian_theta,
            include_value_noise=include_value_noise,
        )
        if not self.has_conditions:
            return base

        value_condition_covariance = self._value_cross_to_conditions(value_inputs)
        condition_jacobian_covariance = self._jacobian_condition_blocks(jacobian_inputs)[1]
        assert self._condition_cholesky is not None
        assert self._condition_alpha is not None

        value_mean = base.value_mean + value_condition_covariance @ self._condition_alpha
        jacobian_update = condition_jacobian_covariance.T @ self._condition_alpha
        jacobian_mean = base.jacobian_mean + jacobian_update.reshape(
            base.jacobian_mean.shape[0],
            base.jacobian_mean.shape[1],
        )

        solve_value = torch.cholesky_solve(value_condition_covariance.T, self._condition_cholesky)
        solve_jac = torch.cholesky_solve(condition_jacobian_covariance, self._condition_cholesky)
        value_covariance = base.value_covariance - value_condition_covariance @ solve_value
        jacobian_covariance = base.jacobian_covariance - condition_jacobian_covariance.T @ solve_jac
        value_jacobian_covariance = (
            base.value_jacobian_covariance - value_condition_covariance @ solve_jac
        )

        return EmulatorGeometryPosterior(
            value_mean=value_mean,
            value_covariance=_symmetrize(value_covariance),
            jacobian_mean=jacobian_mean,
            jacobian_covariance=_symmetrize(jacobian_covariance),
            value_jacobian_covariance=value_jacobian_covariance,
            value_points=base.value_points,
            jacobian_points=base.jacobian_points,
            jacobian_qmc_mean=base.jacobian_qmc_mean,
            jacobian_qmc_covariance=base.jacobian_qmc_covariance,
            value_jacobian_qmc_covariance=base.value_jacobian_qmc_covariance,
            jacobian_qmc_decoder=base.jacobian_qmc_decoder,
            jacobian_qmc_space=base.jacobian_qmc_space,
        )

    def geometry_posterior_batch(
        self,
        x: Tensor,
        theta_batch: Tensor,
        *,
        jacobian_x: Optional[Tensor] = None,
        include_value_noise: bool = False,
    ) -> EmulatorGeometryPosterior:
        theta_batch = self._prepare_theta(theta_batch, as_single_if_1d=self.dim_theta > 1)
        rows = [
            self.geometry_posterior(
                x,
                theta_batch[index].reshape(1, -1),
                jacobian_x=jacobian_x,
                include_value_noise=include_value_noise,
            )
            for index in range(int(theta_batch.shape[0]))
        ]
        return EmulatorGeometryPosterior(
            value_mean=torch.stack([row.value_mean.reshape(-1) for row in rows], dim=0),
            value_covariance=torch.stack([row.value_covariance for row in rows], dim=0),
            jacobian_mean=torch.stack([row.jacobian_mean for row in rows], dim=0),
            jacobian_covariance=torch.stack([row.jacobian_covariance for row in rows], dim=0),
            value_jacobian_covariance=torch.stack([row.value_jacobian_covariance for row in rows], dim=0),
            value_points=rows[0].value_points,
            jacobian_points=rows[0].jacobian_points,
            jacobian_qmc_space=rows[0].jacobian_qmc_space,
        )


def _empty_condition_inputs(emulator: ScalarEmulator) -> Tensor:
    return torch.empty(
        (0, emulator.dim_x + emulator.dim_theta),
        dtype=emulator.dtype,
        device=emulator.device,
    )


def _empty_condition_values(emulator: ScalarEmulator) -> Tensor:
    return torch.empty((0,), dtype=emulator.dtype, device=emulator.device)


def _make_conditioned_emulator(
    emulator: ScalarEmulator,
    condition_inputs: Optional[Tensor],
    condition_values: Optional[Tensor],
    *,
    observation_noise: float,
    jitter: float,
) -> ScalarEmulator:
    if condition_inputs is None or int(condition_inputs.shape[0]) == 0:
        return emulator
    if condition_values is None:
        raise ValueError("condition_values must be supplied when condition_inputs is nonempty")
    return FantasyScalarEmulator(
        emulator,
        condition_inputs,
        condition_values,
        observation_noise=observation_noise,
        jitter=jitter,
    )


def _value_mean_variance(emulator: ScalarEmulator, inputs: Tensor) -> tuple[Tensor, Tensor]:
    x, theta = _split_inputs(inputs, dim_x=emulator.dim_x)
    mean, covariance = emulator.value_posterior(x, theta, include_noise=False)
    variance = torch.clamp(torch.diagonal(covariance), min=0.0)
    return mean.reshape(-1), variance.reshape(-1)


def _fantasy_values(
    *,
    mean: Tensor,
    variance: Tensor,
    n_fantasies: int,
    strategy: FantasyStrategy,
    generator: Optional[torch.Generator],
) -> tuple[Tensor, Tensor]:
    mean = mean.reshape(())
    variance = torch.clamp(variance.reshape(()), min=0.0)
    std = torch.sqrt(variance)
    if int(n_fantasies) <= 0:
        raise ValueError("n_fantasies must be positive")
    if strategy == "gauss_hermite":
        if int(n_fantasies) < 2:
            raise ValueError("gauss_hermite EIG requires n_fantasies >= 2")
        nodes_np, weights_np = np.polynomial.hermite.hermgauss(int(n_fantasies))
        nodes = torch.as_tensor(nodes_np, dtype=mean.dtype, device=mean.device)
        weights = torch.as_tensor(weights_np / np.sqrt(np.pi), dtype=torch.float64, device=mean.device)
        values = mean + torch.sqrt(torch.as_tensor(2.0, dtype=mean.dtype, device=mean.device)) * std * nodes
        return values.reshape(-1), weights / torch.sum(weights)
    if strategy == "sample":
        if generator is None:
            noise = torch.randn((int(n_fantasies),), dtype=mean.dtype, device=mean.device)
        else:
            noise = torch.randn(
                (int(n_fantasies),),
                generator=generator,
                dtype=mean.dtype,
                device="cpu",
            ).to(device=mean.device)
        values = mean + std * noise
        weights = torch.full((int(n_fantasies),), 1.0 / float(n_fantasies), dtype=torch.float64, device=mean.device)
        return values, weights
    raise ValueError("fantasy_strategy must be 'gauss_hermite' or 'sample'")


def _posterior_reweighted_kl(
    *,
    log_likelihood_new: Tensor,
    log_likelihood_current: Tensor,
    jitter: float,
) -> tuple[Tensor, Tensor]:
    log_ratio = (log_likelihood_new.reshape(-1) - log_likelihood_current.reshape(-1)).to(dtype=torch.float64)
    finite = torch.isfinite(log_ratio)
    if not bool(torch.any(finite).detach().cpu().item()):
        return (
            torch.as_tensor(-torch.inf, dtype=torch.float64, device=log_ratio.device),
            torch.as_tensor(0.0, dtype=torch.float64, device=log_ratio.device),
        )
    floor = torch.min(log_ratio[finite]) - 100.0
    log_ratio = torch.where(finite, log_ratio, floor)
    log_norm = torch.logsumexp(log_ratio, dim=0)
    log_weights = log_ratio - log_norm
    weights = torch.exp(log_weights)
    n_states = torch.as_tensor(float(log_ratio.numel()), dtype=torch.float64, device=log_ratio.device)
    kl = torch.sum(weights * (torch.log(torch.clamp(n_states * weights, min=float(jitter)))))
    kl = torch.clamp(kl, min=0.0)
    ess = 1.0 / torch.clamp(torch.sum(weights.square()), min=float(jitter))
    return kl, ess


@contextmanager
def _temporary_emulator(model: Any, emulator: ScalarEmulator) -> Iterator[None]:
    saved_model_emulator = getattr(model, "emulator", None)
    adapter = getattr(model, "observation_adapter", None)
    saved_adapter_emulator = getattr(adapter, "emulator", None) if adapter is not None else None
    discrepancy = getattr(model, "discrepancy", None)
    discrepancy_adapter = getattr(discrepancy, "adapter", None)
    saved_discrepancy_adapter_emulator = (
        getattr(discrepancy_adapter, "emulator", None) if discrepancy_adapter is not None else None
    )
    try:
        if hasattr(model, "emulator"):
            model.emulator = emulator
        if adapter is not None and hasattr(adapter, "emulator"):
            adapter.emulator = emulator
        if discrepancy_adapter is not None and hasattr(discrepancy_adapter, "emulator"):
            discrepancy_adapter.emulator = emulator
        yield
    finally:
        if hasattr(model, "emulator"):
            model.emulator = saved_model_emulator
        if adapter is not None and hasattr(adapter, "emulator"):
            adapter.emulator = saved_adapter_emulator
        if discrepancy_adapter is not None and hasattr(discrepancy_adapter, "emulator"):
            discrepancy_adapter.emulator = saved_discrepancy_adapter_emulator


def _get_state_samples(model: Any, state_samples: Optional[Tensor | np.ndarray], *, dtype: torch.dtype, device: torch.device) -> Tensor:
    if state_samples is not None:
        samples = torch.as_tensor(state_samples, dtype=dtype, device=device)
    elif hasattr(model, "posterior_state_samples"):
        samples = torch.as_tensor(model.posterior_state_samples(), dtype=dtype, device=device)
    elif getattr(model, "calibrator", None) is not None and hasattr(model.calibrator, "get_samples"):
        samples = model.calibrator.get_samples().to(dtype=dtype, device=device)
    else:
        raise RuntimeError("model must expose posterior_state_samples() or calibrator.get_samples()")
    if samples.ndim == 1:
        samples = samples.reshape(1, -1)
    if samples.ndim != 2:
        raise ValueError("state_samples must be a 2D tensor")
    return samples


def _log_likelihood_batch(model: Any, state_samples: Tensor, *, state_chunk_size: int) -> Tensor:
    if getattr(model, "likelihood", None) is None:
        raise RuntimeError("model.likelihood is required for EIG selection")
    values: list[Tensor] = []
    for start in range(0, int(state_samples.shape[0]), int(state_chunk_size)):
        stop = min(start + int(state_chunk_size), int(state_samples.shape[0]))
        values.append(model.likelihood.log_likelihood_batch(state_samples[start:stop]).reshape(-1))
    return torch.cat(values, dim=0)


def _candidate_pool_from_inputs(
    *,
    emulator: ScalarEmulator,
    theta_samples: Tensor,
    x_bounds: Optional[Tensor],
    candidate_pool: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]],
    x_candidate_pool: Optional[Tensor | np.ndarray | Sequence[float] | Sequence[Sequence[float]]],
    theta_candidate_pool: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]],
    n_x_candidates: int,
    max_theta_candidates: Optional[int],
    candidate_pairing: Literal["random", "cartesian"],
    n_candidates: int,
    sampler: Literal["sobol", "random", "lhs"],
    seed: Optional[int],
) -> tuple[Tensor, str, dict[str, Any]]:
    dim_x = int(emulator.dim_x)
    dim_theta = int(emulator.dim_theta)
    total_dim = dim_x + dim_theta
    device = emulator.device
    dtype = emulator.dtype

    if candidate_pool is not None:
        return (
            _as_matrix(candidate_pool, dim=total_dim, name="candidate_pool", dtype=dtype, device=device),
            "explicit_pool",
            {},
        )

    if theta_candidate_pool is None:
        theta_candidates, theta_indices = _subsample_rows_with_indices(
            theta_samples,
            max_rows=max_theta_candidates,
            seed=None if seed is None else seed + 41,
        )
    else:
        theta_candidates = _as_matrix(
            theta_candidate_pool,
            dim=dim_theta,
            name="theta_candidate_pool",
            dtype=dtype,
            device=device,
        )
        theta_indices = torch.arange(theta_candidates.shape[0], dtype=torch.long, device=device)

    if x_candidate_pool is None:
        if x_bounds is None:
            raise ValueError("x_bounds is required when neither candidate_pool nor x_candidate_pool is supplied")
        x_candidates = _draw_uniform(
            x_bounds,
            int(n_x_candidates),
            sampler=sampler,
            seed=None if seed is None else seed + 43,
        )
    else:
        x_candidates = _as_matrix(
            x_candidate_pool,
            dim=dim_x,
            name="x_candidate_pool",
            dtype=dtype,
            device=device,
        )

    if candidate_pairing == "cartesian":
        candidate_inputs = _build_joint_grid(x_candidates, theta_candidates)
        generation = "x_space_filling_by_posterior_theta_cartesian"
    elif candidate_pairing == "random":
        if int(n_candidates) <= 0:
            raise ValueError("n_candidates must be positive")
        generator = torch.Generator(device="cpu")
        if seed is not None:
            generator.manual_seed(int(seed) + 47)
        x_indices = torch.randint(
            high=int(x_candidates.shape[0]),
            size=(int(n_candidates),),
            generator=generator,
            dtype=torch.long,
        ).to(device=device)
        theta_indices_random = torch.randint(
            high=int(theta_candidates.shape[0]),
            size=(int(n_candidates),),
            generator=generator,
            dtype=torch.long,
        ).to(device=device)
        candidate_inputs = torch.cat(
            [
                x_candidates.index_select(0, x_indices),
                theta_candidates.index_select(0, theta_indices_random),
            ],
            dim=1,
        )
        generation = "x_space_filling_by_posterior_theta_random_pairing"
    else:
        raise ValueError("candidate_pairing must be 'random' or 'cartesian'")

    metadata = {
        "n_x_candidates": int(x_candidates.shape[0]),
        "n_theta_candidates": int(theta_candidates.shape[0]),
        "theta_candidate_indices": theta_indices.detach().cpu().numpy().tolist(),
    }
    return candidate_inputs, generation, metadata


def _score_one_candidate(
    *,
    model: Any,
    base_emulator: ScalarEmulator,
    candidate_input: Tensor,
    state_samples: Tensor,
    log_likelihood_current: Tensor,
    pending_inputs: Optional[Tensor],
    pending_values: Optional[Tensor],
    n_fantasies: int,
    fantasy_strategy: FantasyStrategy,
    observation_noise: float,
    jitter: float,
    state_chunk_size: int,
    generator: Optional[torch.Generator],
) -> tuple[Tensor, Tensor, Tensor]:
    pending_emulator = _make_conditioned_emulator(
        base_emulator,
        pending_inputs,
        pending_values,
        observation_noise=observation_noise,
        jitter=jitter,
    )
    candidate = candidate_input.reshape(1, -1)
    mean, variance = _value_mean_variance(pending_emulator, candidate)
    fantasies, fantasy_weights = _fantasy_values(
        mean=mean[0],
        variance=variance[0],
        n_fantasies=int(n_fantasies),
        strategy=fantasy_strategy,
        generator=generator,
    )
    eig_values: list[Tensor] = []
    ess_values: list[Tensor] = []
    for fantasy_value, fantasy_weight in zip(fantasies, fantasy_weights):
        if pending_inputs is None or int(pending_inputs.shape[0]) == 0:
            condition_inputs = candidate
            condition_values = fantasy_value.reshape(1)
        else:
            assert pending_values is not None
            condition_inputs = torch.cat([pending_inputs, candidate], dim=0)
            condition_values = torch.cat([pending_values.reshape(-1), fantasy_value.reshape(1)], dim=0)
        fantasy_emulator = FantasyScalarEmulator(
            base_emulator,
            condition_inputs,
            condition_values,
            observation_noise=observation_noise,
            jitter=jitter,
        )
        with _temporary_emulator(model, fantasy_emulator):
            log_likelihood_new = _log_likelihood_batch(
                model,
                state_samples,
                state_chunk_size=int(state_chunk_size),
            )
        kl, ess = _posterior_reweighted_kl(
            log_likelihood_new=log_likelihood_new,
            log_likelihood_current=log_likelihood_current,
            jitter=jitter,
        )
        eig_values.append(kl.to(dtype=torch.float64) * fantasy_weight.to(dtype=torch.float64))
        ess_values.append(ess.to(dtype=torch.float64) * fantasy_weight.to(dtype=torch.float64))
    score = torch.sum(torch.stack(eig_values))
    ess_mean = torch.sum(torch.stack(ess_values))
    return score.to(dtype=base_emulator.dtype), ess_mean.to(dtype=base_emulator.dtype), mean[0]


def _score_candidates(
    *,
    model: Any,
    base_emulator: ScalarEmulator,
    candidate_inputs: Tensor,
    valid_mask: Tensor,
    state_samples: Tensor,
    log_likelihood_current: Tensor,
    pending_inputs: Optional[Tensor],
    pending_values: Optional[Tensor],
    n_fantasies: int,
    fantasy_strategy: FantasyStrategy,
    observation_noise: float,
    jitter: float,
    candidate_chunk_size: int,
    state_chunk_size: int,
    generator: Optional[torch.Generator],
) -> tuple[Tensor, Tensor, Tensor]:
    scores = torch.full(
        (candidate_inputs.shape[0],),
        -torch.inf,
        dtype=base_emulator.dtype,
        device=base_emulator.device,
    )
    ess_scores = torch.zeros_like(scores)
    fantasy_means = torch.zeros_like(scores)
    valid_indices = torch.nonzero(valid_mask, as_tuple=False).reshape(-1)
    for start in range(0, int(valid_indices.numel()), int(candidate_chunk_size)):
        stop = min(start + int(candidate_chunk_size), int(valid_indices.numel()))
        chunk_indices = valid_indices[start:stop]
        for index in chunk_indices:
            score, ess, fantasy_mean = _score_one_candidate(
                model=model,
                base_emulator=base_emulator,
                candidate_input=candidate_inputs[index],
                state_samples=state_samples,
                log_likelihood_current=log_likelihood_current,
                pending_inputs=pending_inputs,
                pending_values=pending_values,
                n_fantasies=int(n_fantasies),
                fantasy_strategy=fantasy_strategy,
                observation_noise=float(observation_noise),
                jitter=float(jitter),
                state_chunk_size=int(state_chunk_size),
                generator=generator,
            )
            scores[index] = score
            ess_scores[index] = ess
            fantasy_means[index] = fantasy_mean
    return scores, ess_scores, fantasy_means


def _score_one_linearized_candidate(
    *,
    model: Any,
    base_emulator: ScalarEmulator,
    candidate_input: Tensor,
    state_samples: Tensor,
    pending_inputs: Optional[Tensor],
    pending_values: Optional[Tensor],
    observation_noise: float,
    jitter: float,
    state_chunk_size: int,
    linearization_scale: float,
) -> tuple[Tensor, Tensor, Tensor]:
    pending_emulator = _make_conditioned_emulator(
        base_emulator,
        pending_inputs,
        pending_values,
        observation_noise=observation_noise,
        jitter=jitter,
    )
    candidate = candidate_input.reshape(1, -1)
    mean, variance = _value_mean_variance(pending_emulator, candidate)
    variance_scalar = torch.clamp(variance[0], min=0.0)
    std_scalar = torch.sqrt(variance_scalar)
    if float(std_scalar.detach().cpu().item()) <= 0.0:
        zero = torch.as_tensor(0.0, dtype=base_emulator.dtype, device=base_emulator.device)
        return zero, torch.as_tensor(float(state_samples.shape[0]), dtype=base_emulator.dtype, device=base_emulator.device), mean[0]

    step = torch.clamp(
        torch.as_tensor(float(linearization_scale), dtype=base_emulator.dtype, device=base_emulator.device),
        min=torch.as_tensor(float(jitter), dtype=base_emulator.dtype, device=base_emulator.device),
    ) * std_scalar
    condition_values_base = pending_values.reshape(-1) if pending_values is not None else _empty_condition_values(base_emulator)
    condition_inputs_base = pending_inputs if pending_inputs is not None else _empty_condition_inputs(base_emulator)
    condition_inputs = torch.cat([condition_inputs_base, candidate], dim=0)

    log_values: list[Tensor] = []
    for sign in (1.0, -1.0):
        fantasy_value = mean[0] + float(sign) * step
        condition_values = torch.cat([condition_values_base, fantasy_value.reshape(1)], dim=0)
        fantasy_emulator = FantasyScalarEmulator(
            base_emulator,
            condition_inputs,
            condition_values,
            observation_noise=observation_noise,
            jitter=jitter,
        )
        with _temporary_emulator(model, fantasy_emulator):
            log_values.append(
                _log_likelihood_batch(
                    model,
                    state_samples,
                    state_chunk_size=int(state_chunk_size),
                ).to(dtype=torch.float64)
            )
    log_plus, log_minus = log_values
    sensitivity = (log_plus.reshape(-1) - log_minus.reshape(-1)) / (2.0 * step.to(dtype=torch.float64))
    finite = torch.isfinite(sensitivity)
    if not bool(torch.any(finite).detach().cpu().item()):
        zero = torch.as_tensor(0.0, dtype=base_emulator.dtype, device=base_emulator.device)
        return zero, torch.as_tensor(0.0, dtype=base_emulator.dtype, device=base_emulator.device), mean[0]
    sensitivity = sensitivity[finite]
    centered = sensitivity - torch.mean(sensitivity)
    fisher = torch.mean(centered.square())
    score = 0.5 * torch.log1p(torch.clamp(variance_scalar.to(dtype=torch.float64) * fisher, min=0.0))
    ess = torch.as_tensor(float(sensitivity.numel()), dtype=torch.float64, device=base_emulator.device)
    return score.to(dtype=base_emulator.dtype), ess.to(dtype=base_emulator.dtype), mean[0]


def _score_linearized_candidates(
    *,
    model: Any,
    base_emulator: ScalarEmulator,
    candidate_inputs: Tensor,
    valid_mask: Tensor,
    state_samples: Tensor,
    pending_inputs: Optional[Tensor],
    pending_values: Optional[Tensor],
    observation_noise: float,
    jitter: float,
    candidate_chunk_size: int,
    state_chunk_size: int,
    linearization_scale: float,
) -> tuple[Tensor, Tensor, Tensor]:
    scores = torch.full(
        (candidate_inputs.shape[0],),
        -torch.inf,
        dtype=base_emulator.dtype,
        device=base_emulator.device,
    )
    ess_scores = torch.zeros_like(scores)
    fantasy_means = torch.zeros_like(scores)
    valid_indices = torch.nonzero(valid_mask, as_tuple=False).reshape(-1)
    for start in range(0, int(valid_indices.numel()), int(candidate_chunk_size)):
        stop = min(start + int(candidate_chunk_size), int(valid_indices.numel()))
        chunk_indices = valid_indices[start:stop]
        for index in chunk_indices:
            score, ess, fantasy_mean = _score_one_linearized_candidate(
                model=model,
                base_emulator=base_emulator,
                candidate_input=candidate_inputs[index],
                state_samples=state_samples,
                pending_inputs=pending_inputs,
                pending_values=pending_values,
                observation_noise=float(observation_noise),
                jitter=float(jitter),
                state_chunk_size=int(state_chunk_size),
                linearization_scale=float(linearization_scale),
            )
            scores[index] = score
            ess_scores[index] = ess
            fantasy_means[index] = fantasy_mean
    return scores, ess_scores, fantasy_means


def _select_eig_points(
    *,
    model: Any,
    method: Literal["OKOH", "POGC"],
    state_samples: Optional[Tensor | np.ndarray] = None,
    x_bounds: Optional[Tensor | np.ndarray | Sequence[tuple[float, float]] | Sequence[Sequence[float]]] = None,
    candidate_pool: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    x_candidate_pool: Optional[Tensor | np.ndarray | Sequence[float] | Sequence[Sequence[float]]] = None,
    theta_candidate_pool: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    n_x_candidates: int = 128,
    max_theta_candidates: Optional[int] = 128,
    candidate_pairing: Literal["random", "cartesian"] = "random",
    n_candidates: int = 2048,
    max_state_samples: Optional[int] = None,
    n_fantasies: int = 5,
    fantasy_strategy: FantasyStrategy = "gauss_hermite",
    batch_size: int = 1,
    sampler: Literal["sobol", "random", "lhs"] = "sobol",
    candidate_chunk_size: int = 32,
    state_chunk_size: int = 64,
    existing_inputs: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    exclude_training_inputs: bool = True,
    exclusion_radius: Optional[float] = None,
    duplicate_atol: float = 1e-10,
    observation_noise: float = 0.0,
    jitter: float = 1e-10,
    seed: Optional[int] = None,
    linearized: bool = False,
    linearization_scale: float = 1.0,
) -> JointEIGResult:
    emulator = getattr(model, "emulator", None)
    if not isinstance(emulator, ScalarEmulator):
        raise TypeError("posterior-reweighted EIG currently supports ScalarEmulator-based calibration models only")
    if not emulator.is_fitted or emulator.gp is None:
        raise RuntimeError("model.emulator must be fitted before EIG selection")
    if int(emulator.output_dim) != 1:
        raise ValueError("posterior-reweighted EIG currently supports scalar simulator outputs only")
    if getattr(model, "likelihood", None) is None:
        raise RuntimeError("model.likelihood is required for EIG selection")
    if getattr(model, "parameter_prior", None) is None:
        raise RuntimeError("model.parameter_prior is required for EIG selection")
    if int(batch_size) <= 0:
        raise ValueError("batch_size must be positive")
    if int(candidate_chunk_size) <= 0:
        raise ValueError("candidate_chunk_size must be positive")
    if int(state_chunk_size) <= 0:
        raise ValueError("state_chunk_size must be positive")
    if float(observation_noise) < 0.0:
        raise ValueError("observation_noise must be nonnegative")

    device = emulator.device
    dtype = emulator.dtype
    dim_x = int(emulator.dim_x)
    dim_theta = int(model.parameter_prior.dim_theta)
    if dim_theta != int(emulator.dim_theta):
        raise ValueError("model.parameter_prior dimension does not match emulator.dim_theta")
    total_dim = dim_x + dim_theta

    if x_bounds is None:
        x_bounds_t = None
    else:
        x_bounds_t = _as_bounds(x_bounds, dim=dim_x, name="x_bounds", dtype=dtype, device=device)

    states = _get_state_samples(model, state_samples, dtype=dtype, device=device)
    if int(states.shape[1]) < dim_theta + 1:
        raise ValueError("state_samples must contain theta plus the discrepancy variance/outputscale state")
    if max_state_samples is not None and int(max_state_samples) < int(states.shape[0]):
        states, state_indices = _systematic_state_rows_with_indices(
            states,
            max_rows=int(max_state_samples),
        )
    else:
        state_indices = torch.arange(int(states.shape[0]), dtype=torch.long, device=device)
    theta_samples = states[:, :dim_theta]

    log_likelihood_current = _log_likelihood_batch(
        model,
        states,
        state_chunk_size=int(state_chunk_size),
    ).detach()

    candidate_inputs, candidate_generation, candidate_metadata = _candidate_pool_from_inputs(
        emulator=emulator,
        theta_samples=theta_samples,
        x_bounds=x_bounds_t,
        candidate_pool=candidate_pool,
        x_candidate_pool=x_candidate_pool,
        theta_candidate_pool=theta_candidate_pool,
        n_x_candidates=int(n_x_candidates),
        max_theta_candidates=max_theta_candidates,
        candidate_pairing=candidate_pairing,
        n_candidates=int(n_candidates),
        sampler=sampler,
        seed=seed,
    )
    if candidate_inputs.ndim != 2 or int(candidate_inputs.shape[1]) != total_dim:
        raise ValueError(f"candidate inputs must have shape [n, {total_dim}]")
    candidate_x, candidate_theta = _split_inputs(candidate_inputs, dim_x=dim_x)

    existing_list: list[Tensor] = []
    if exclude_training_inputs:
        training = _training_inputs(emulator)
        if training is not None:
            existing_list.append(training.to(dtype=dtype, device=device))
    if existing_inputs is not None:
        existing_list.append(
            _as_matrix(existing_inputs, dim=total_dim, name="existing_inputs", dtype=dtype, device=device)
        )
    existing_all = torch.cat(existing_list, dim=0) if existing_list else None
    valid_mask = _mask_existing(
        candidate_inputs,
        existing_inputs=existing_all,
        exclusion_radius=exclusion_radius,
        duplicate_atol=float(duplicate_atol),
    )
    if int(torch.sum(valid_mask).detach().cpu().item()) < int(batch_size):
        raise ValueError("not enough valid candidates after excluding existing points")

    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(int(seed) + 503)

    selected_indices: list[Tensor] = []
    selected_scores: list[Tensor] = []
    selected_fantasy_values: list[Tensor] = []
    score_history: list[Tensor] = []
    ess_history: list[Tensor] = []
    pending_inputs: Tensor = _empty_condition_inputs(emulator)
    pending_values: Tensor = _empty_condition_values(emulator)
    active_mask = valid_mask.clone()
    batch_exclusion_radius = duplicate_atol if exclusion_radius is None else float(exclusion_radius)

    for _selection_step in range(int(batch_size)):
        pending_inputs_arg = pending_inputs if int(pending_inputs.shape[0]) > 0 else None
        pending_values_arg = pending_values if int(pending_values.shape[0]) > 0 else None
        if bool(linearized):
            scores, ess_scores, fantasy_means = _score_linearized_candidates(
                model=model,
                base_emulator=emulator,
                candidate_inputs=candidate_inputs,
                valid_mask=active_mask,
                state_samples=states,
                pending_inputs=pending_inputs_arg,
                pending_values=pending_values_arg,
                observation_noise=float(observation_noise),
                jitter=float(jitter),
                candidate_chunk_size=int(candidate_chunk_size),
                state_chunk_size=int(state_chunk_size),
                linearization_scale=float(linearization_scale),
            )
        else:
            scores, ess_scores, fantasy_means = _score_candidates(
                model=model,
                base_emulator=emulator,
                candidate_inputs=candidate_inputs,
                valid_mask=active_mask,
                state_samples=states,
                log_likelihood_current=log_likelihood_current,
                pending_inputs=pending_inputs_arg,
                pending_values=pending_values_arg,
                n_fantasies=int(n_fantasies),
                fantasy_strategy=fantasy_strategy,
                observation_noise=float(observation_noise),
                jitter=float(jitter),
                candidate_chunk_size=int(candidate_chunk_size),
                state_chunk_size=int(state_chunk_size),
                generator=generator,
            )
        if not bool(torch.any(torch.isfinite(scores)).detach().cpu().item()):
            raise RuntimeError("all EIG candidate scores are non-finite")
        best_index = torch.argmax(scores)
        selected_indices.append(best_index.reshape(()))
        selected_scores.append(scores[best_index].reshape(()))
        selected_fantasy_values.append(fantasy_means[best_index].reshape(()))
        score_history.append(scores.detach().clone())
        ess_history.append(ess_scores.detach().clone())

        new_input = candidate_inputs[best_index].reshape(1, -1)
        new_value = fantasy_means[best_index].reshape(1)
        pending_inputs = torch.cat([pending_inputs, new_input], dim=0)
        pending_values = torch.cat([pending_values, new_value], dim=0)

        selected_so_far = candidate_inputs.index_select(
            0,
            torch.stack(selected_indices).to(dtype=torch.long, device=device).reshape(-1),
        )
        distances = torch.cdist(candidate_inputs, selected_so_far)
        active_mask = active_mask & (torch.min(distances, dim=1).values > batch_exclusion_radius)

    selected_indices_t = torch.stack(selected_indices).to(dtype=torch.long, device=device).reshape(-1)
    selected_scores_t = torch.stack(selected_scores).to(dtype=dtype, device=device).reshape(-1)
    selected_fantasy_values_t = torch.stack(selected_fantasy_values).to(dtype=dtype, device=device).reshape(-1)
    selected_inputs = candidate_inputs.index_select(0, selected_indices_t)
    selected_x, selected_theta = _split_inputs(selected_inputs, dim_x=dim_x)
    score_history_t = torch.stack(score_history, dim=0)
    ess_history_t = torch.stack(ess_history, dim=0)

    metadata: dict[str, Any] = {
        "method": method,
        "acquisition": "linearized_fisher_eig" if bool(linearized) else "posterior_reweighted_eig",
        "eig_definition": (
            "0.5*log(1 + Var_y_candidate * Var_posterior[d log L / d y_candidate])"
            if bool(linearized)
            else "E_y[KL(pi_{t+1}(state | y_candidate) || pi_t(state))]"
        ),
        "state_semantics": "[theta, log_outputscale]" if method == "OKOH" else "[theta, log_sigma_delta2]",
        "uses_full_state_samples": True,
        "reestimate_discrepancy_scale_per_candidate": False,
        "fantasy_conditioning": "fixed-hyperparameter GP posterior conditioning",
        "linearized": bool(linearized),
        "linearization_scale": float(linearization_scale),
        "candidate_generation": candidate_generation,
        "candidate_pairing": candidate_pairing,
        "batch_strategy": "greedy_kriging_believer_current_posterior_reference",
        "n_state_samples": int(states.shape[0]),
        "state_sample_indices": state_indices.detach().cpu().numpy().tolist(),
        "state_subsample_strategy": "systematic_sorted_first_theta",
        "n_candidates": int(candidate_inputs.shape[0]),
        "n_fantasies": int(n_fantasies),
        "fantasy_strategy": fantasy_strategy,
        "observation_noise": float(observation_noise),
        "jitter": float(jitter),
        "exclude_training_inputs": bool(exclude_training_inputs),
        "duplicate_atol": float(duplicate_atol),
        "exclusion_radius": None if exclusion_radius is None else float(exclusion_radius),
    }
    metadata.update(candidate_metadata)

    return JointEIGResult(
        selected_x=selected_x,
        selected_theta=selected_theta,
        selected_inputs=selected_inputs,
        selected_indices=selected_indices_t,
        selected_scores=selected_scores_t,
        selected_fantasy_values=selected_fantasy_values_t,
        candidate_x=candidate_x,
        candidate_theta=candidate_theta,
        candidate_inputs=candidate_inputs,
        score_history=score_history_t,
        ess_history=ess_history_t,
        state_samples=states,
        current_log_likelihood=log_likelihood_current,
        metadata=metadata,
    )


def select_okoh_eig_points(
    *,
    model: Any,
    state_samples: Optional[Tensor | np.ndarray] = None,
    x_bounds: Optional[Tensor | np.ndarray | Sequence[tuple[float, float]] | Sequence[Sequence[float]]] = None,
    candidate_pool: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    x_candidate_pool: Optional[Tensor | np.ndarray | Sequence[float] | Sequence[Sequence[float]]] = None,
    theta_candidate_pool: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    n_x_candidates: int = 128,
    max_theta_candidates: Optional[int] = 128,
    candidate_pairing: Literal["random", "cartesian"] = "random",
    n_candidates: int = 2048,
    max_state_samples: Optional[int] = None,
    n_fantasies: int = 5,
    fantasy_strategy: FantasyStrategy = "gauss_hermite",
    batch_size: int = 1,
    sampler: Literal["sobol", "random", "lhs"] = "sobol",
    candidate_chunk_size: int = 32,
    state_chunk_size: int = 64,
    existing_inputs: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    exclude_training_inputs: bool = True,
    exclusion_radius: Optional[float] = None,
    duplicate_atol: float = 1e-10,
    observation_noise: float = 0.0,
    jitter: float = 1e-10,
    seed: Optional[int] = None,
) -> JointEIGResult:
    """Select joint ``[x, theta]`` simulator runs for OKOH by EIG."""

    return _select_eig_points(
        model=model,
        method="OKOH",
        state_samples=state_samples,
        x_bounds=x_bounds,
        candidate_pool=candidate_pool,
        x_candidate_pool=x_candidate_pool,
        theta_candidate_pool=theta_candidate_pool,
        n_x_candidates=n_x_candidates,
        max_theta_candidates=max_theta_candidates,
        candidate_pairing=candidate_pairing,
        n_candidates=n_candidates,
        max_state_samples=max_state_samples,
        n_fantasies=n_fantasies,
        fantasy_strategy=fantasy_strategy,
        batch_size=batch_size,
        sampler=sampler,
        candidate_chunk_size=candidate_chunk_size,
        state_chunk_size=state_chunk_size,
        existing_inputs=existing_inputs,
        exclude_training_inputs=exclude_training_inputs,
        exclusion_radius=exclusion_radius,
        duplicate_atol=duplicate_atol,
        observation_noise=observation_noise,
        jitter=jitter,
        seed=seed,
    )


def select_pogc_eig_points(
    *,
    model: Any,
    state_samples: Optional[Tensor | np.ndarray] = None,
    x_bounds: Optional[Tensor | np.ndarray | Sequence[tuple[float, float]] | Sequence[Sequence[float]]] = None,
    candidate_pool: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    x_candidate_pool: Optional[Tensor | np.ndarray | Sequence[float] | Sequence[Sequence[float]]] = None,
    theta_candidate_pool: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    n_x_candidates: int = 128,
    max_theta_candidates: Optional[int] = 128,
    candidate_pairing: Literal["random", "cartesian"] = "random",
    n_candidates: int = 2048,
    max_state_samples: Optional[int] = None,
    n_fantasies: int = 5,
    fantasy_strategy: FantasyStrategy = "gauss_hermite",
    batch_size: int = 1,
    sampler: Literal["sobol", "random", "lhs"] = "sobol",
    candidate_chunk_size: int = 16,
    state_chunk_size: int = 32,
    existing_inputs: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    exclude_training_inputs: bool = True,
    exclusion_radius: Optional[float] = None,
    duplicate_atol: float = 1e-10,
    observation_noise: float = 0.0,
    jitter: float = 1e-10,
    seed: Optional[int] = None,
) -> JointEIGResult:
    """Select joint ``[x, theta]`` simulator runs for RTKOH-POGC by EIG.

    The acquisition does not define a separate gradient target.  POGC-specific
    value/gradient geometry enters only through the existing POGC likelihood
    evaluated under each fantasy-conditioned emulator.
    """

    return _select_eig_points(
        model=model,
        method="POGC",
        state_samples=state_samples,
        x_bounds=x_bounds,
        candidate_pool=candidate_pool,
        x_candidate_pool=x_candidate_pool,
        theta_candidate_pool=theta_candidate_pool,
        n_x_candidates=n_x_candidates,
        max_theta_candidates=max_theta_candidates,
        candidate_pairing=candidate_pairing,
        n_candidates=n_candidates,
        max_state_samples=max_state_samples,
        n_fantasies=n_fantasies,
        fantasy_strategy=fantasy_strategy,
        batch_size=batch_size,
        sampler=sampler,
        candidate_chunk_size=candidate_chunk_size,
        state_chunk_size=state_chunk_size,
        existing_inputs=existing_inputs,
        exclude_training_inputs=exclude_training_inputs,
        exclusion_radius=exclusion_radius,
        duplicate_atol=duplicate_atol,
        observation_noise=observation_noise,
        jitter=jitter,
        seed=seed,
    )


def select_okoh_linearized_eig_points(
    *,
    model: Any,
    state_samples: Optional[Tensor | np.ndarray] = None,
    x_bounds: Optional[Tensor | np.ndarray | Sequence[tuple[float, float]] | Sequence[Sequence[float]]] = None,
    candidate_pool: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    x_candidate_pool: Optional[Tensor | np.ndarray | Sequence[float] | Sequence[Sequence[float]]] = None,
    theta_candidate_pool: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    n_x_candidates: int = 128,
    max_theta_candidates: Optional[int] = 128,
    candidate_pairing: Literal["random", "cartesian"] = "random",
    n_candidates: int = 2048,
    max_state_samples: Optional[int] = None,
    batch_size: int = 1,
    sampler: Literal["sobol", "random", "lhs"] = "sobol",
    candidate_chunk_size: int = 32,
    state_chunk_size: int = 64,
    existing_inputs: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    exclude_training_inputs: bool = True,
    exclusion_radius: Optional[float] = None,
    duplicate_atol: float = 1e-10,
    observation_noise: float = 0.0,
    jitter: float = 1e-10,
    linearization_scale: float = 1.0,
    seed: Optional[int] = None,
) -> JointEIGResult:
    """Select joint ``[x, theta]`` simulator runs for OKOH by linearized Fisher EIG."""

    return _select_eig_points(
        model=model,
        method="OKOH",
        state_samples=state_samples,
        x_bounds=x_bounds,
        candidate_pool=candidate_pool,
        x_candidate_pool=x_candidate_pool,
        theta_candidate_pool=theta_candidate_pool,
        n_x_candidates=n_x_candidates,
        max_theta_candidates=max_theta_candidates,
        candidate_pairing=candidate_pairing,
        n_candidates=n_candidates,
        max_state_samples=max_state_samples,
        n_fantasies=2,
        fantasy_strategy="gauss_hermite",
        batch_size=batch_size,
        sampler=sampler,
        candidate_chunk_size=candidate_chunk_size,
        state_chunk_size=state_chunk_size,
        existing_inputs=existing_inputs,
        exclude_training_inputs=exclude_training_inputs,
        exclusion_radius=exclusion_radius,
        duplicate_atol=duplicate_atol,
        observation_noise=observation_noise,
        jitter=jitter,
        seed=seed,
        linearized=True,
        linearization_scale=linearization_scale,
    )


def select_pogc_linearized_eig_points(
    *,
    model: Any,
    state_samples: Optional[Tensor | np.ndarray] = None,
    x_bounds: Optional[Tensor | np.ndarray | Sequence[tuple[float, float]] | Sequence[Sequence[float]]] = None,
    candidate_pool: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    x_candidate_pool: Optional[Tensor | np.ndarray | Sequence[float] | Sequence[Sequence[float]]] = None,
    theta_candidate_pool: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    n_x_candidates: int = 128,
    max_theta_candidates: Optional[int] = 128,
    candidate_pairing: Literal["random", "cartesian"] = "random",
    n_candidates: int = 2048,
    max_state_samples: Optional[int] = None,
    batch_size: int = 1,
    sampler: Literal["sobol", "random", "lhs"] = "sobol",
    candidate_chunk_size: int = 16,
    state_chunk_size: int = 32,
    existing_inputs: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    exclude_training_inputs: bool = True,
    exclusion_radius: Optional[float] = None,
    duplicate_atol: float = 1e-10,
    observation_noise: float = 0.0,
    jitter: float = 1e-10,
    linearization_scale: float = 1.0,
    seed: Optional[int] = None,
) -> JointEIGResult:
    """Select joint ``[x, theta]`` simulator runs for POGC by linearized Fisher EIG."""

    return _select_eig_points(
        model=model,
        method="POGC",
        state_samples=state_samples,
        x_bounds=x_bounds,
        candidate_pool=candidate_pool,
        x_candidate_pool=x_candidate_pool,
        theta_candidate_pool=theta_candidate_pool,
        n_x_candidates=n_x_candidates,
        max_theta_candidates=max_theta_candidates,
        candidate_pairing=candidate_pairing,
        n_candidates=n_candidates,
        max_state_samples=max_state_samples,
        n_fantasies=2,
        fantasy_strategy="gauss_hermite",
        batch_size=batch_size,
        sampler=sampler,
        candidate_chunk_size=candidate_chunk_size,
        state_chunk_size=state_chunk_size,
        existing_inputs=existing_inputs,
        exclude_training_inputs=exclude_training_inputs,
        exclusion_radius=exclusion_radius,
        duplicate_atol=duplicate_atol,
        observation_noise=observation_noise,
        jitter=jitter,
        seed=seed,
        linearized=True,
        linearization_scale=linearization_scale,
    )


__all__ = [
    "FantasyScalarEmulator",
    "JointEIGResult",
    "select_okoh_linearized_eig_points",
    "select_okoh_eig_points",
    "select_pogc_linearized_eig_points",
    "select_pogc_eig_points",
]
