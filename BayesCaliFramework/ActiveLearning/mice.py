# -*- coding: utf-8 -*-
"""Mutual-information active learning for scalar calibration emulators.

The public API deliberately separates OKOH and POGC selection while sharing the
same Gaussian mutual-information core.  OKOH uses the standard value target
``eta(T)``.  POGC can either use the same value target or augment it with the
calibration Jacobian ``d eta(T) / d theta`` so that the acquisition also reduces
the emulator uncertainty that drives the POGC tangent-space correction.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional, Sequence

import numpy as np
import torch

from BayesCaliFramework.Simulator.gp_training import ScalarEmulator

Tensor = torch.Tensor


@dataclass
class JointMICEResult:
    """Container returned by the MICE-type selection functions."""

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
    target_x: Tensor
    target_theta: Tensor
    target_inputs: Tensor
    jacobian_target_x: Tensor
    jacobian_target_theta: Tensor
    jacobian_target_inputs: Tensor
    target_theta_indices: Tensor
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
            "target_x": to_numpy(self.target_x),
            "target_theta": to_numpy(self.target_theta),
            "target_inputs": to_numpy(self.target_inputs),
            "jacobian_target_x": to_numpy(self.jacobian_target_x),
            "jacobian_target_theta": to_numpy(self.jacobian_target_theta),
            "jacobian_target_inputs": to_numpy(self.jacobian_target_inputs),
            "target_theta_indices": to_numpy(self.target_theta_indices),
        }
        result["metadata"] = dict(self.metadata)
        return result


@dataclass
class _TargetConditioningState:
    target_covariance: Tensor
    target_covariance_conditioned: Tensor
    target_cholesky: Tensor
    selected_cholesky: Optional[Tensor]
    target_selected_covariance: Optional[Tensor]
    target_variable_count: int
    target_value_count: int
    target_jacobian_count: int
    selected_count: int
    target_regularization: float


@dataclass
class _ChunkBlocks:
    target_candidate_covariance: Tensor
    selected_candidate_covariance: Optional[Tensor]
    candidate_variance: Tensor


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


def _normalize_weights(weights: Tensor, *, name: str) -> Tensor:
    weights = torch.as_tensor(weights, dtype=torch.float64, device=weights.device).reshape(-1)
    if weights.numel() == 0:
        raise ValueError(f"{name} cannot be empty")
    if torch.any(weights < 0):
        raise ValueError(f"{name} must be nonnegative")
    total = torch.sum(weights)
    if not torch.isfinite(total) or float(total.detach().cpu().item()) <= 0.0:
        raise ValueError(f"{name} must have positive finite sum")
    return weights / total


def _weighted_indices(
    weights: Tensor,
    n_points: int,
    *,
    seed: Optional[int],
    name: str,
) -> Tensor:
    weights_cpu = torch.as_tensor(weights, dtype=torch.float64, device="cpu").reshape(-1)
    weights_cpu = _normalize_weights(weights_cpu, name=name)
    if int(n_points) > int(weights_cpu.numel()):
        raise ValueError("n_points cannot exceed the number of weights")
    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(int(seed))
    return torch.multinomial(weights_cpu, int(n_points), replacement=False, generator=generator)


def _subsample_rows_with_indices(
    values: Tensor,
    *,
    max_rows: Optional[int],
    seed: Optional[int],
    weights: Optional[Tensor] = None,
    weight_name: str = "weights",
) -> tuple[Tensor, Tensor]:
    if max_rows is None or int(max_rows) >= int(values.shape[0]):
        indices = torch.arange(int(values.shape[0]), dtype=torch.long, device=values.device)
        return values, indices
    if int(max_rows) <= 0:
        raise ValueError("max_rows must be positive when provided")
    if weights is None:
        generator = torch.Generator(device="cpu")
        if seed is not None:
            generator.manual_seed(int(seed))
        indices_cpu = torch.randperm(int(values.shape[0]), generator=generator)[: int(max_rows)]
    else:
        if int(torch.as_tensor(weights).numel()) != int(values.shape[0]):
            raise ValueError(f"{weight_name} length must match values rows")
        indices_cpu = _weighted_indices(weights, int(max_rows), seed=seed, name=weight_name)
    indices = indices_cpu.to(device=values.device)
    return values.index_select(0, indices), indices


def _sobol_uniform(
    bounds: Tensor,
    n_points: int,
    *,
    seed: Optional[int],
) -> Tensor:
    dim = int(bounds.shape[0])
    engine = torch.quasirandom.SobolEngine(dim, scramble=True, seed=seed)
    unit = engine.draw(int(n_points)).to(dtype=bounds.dtype, device=bounds.device)
    return bounds[:, 0].reshape(1, -1) + unit * (bounds[:, 1] - bounds[:, 0]).reshape(1, -1)


def _random_uniform(
    bounds: Tensor,
    n_points: int,
    *,
    seed: Optional[int],
) -> Tensor:
    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(int(seed))
    unit = torch.rand((int(n_points), int(bounds.shape[0])), generator=generator, dtype=bounds.dtype)
    unit = unit.to(device=bounds.device)
    return bounds[:, 0].reshape(1, -1) + unit * (bounds[:, 1] - bounds[:, 0]).reshape(1, -1)


def _draw_uniform(
    bounds: Tensor,
    n_points: int,
    *,
    sampler: Literal["sobol", "random"],
    seed: Optional[int],
) -> Tensor:
    if int(n_points) <= 0:
        raise ValueError("n_points must be positive")
    if sampler == "sobol":
        return _sobol_uniform(bounds, int(n_points), seed=seed)
    if sampler == "random":
        return _random_uniform(bounds, int(n_points), seed=seed)
    raise ValueError("sampler must be 'sobol' or 'random'")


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


def _regularization_from_scale(
    matrix: Tensor,
    *,
    absolute: float,
    relative: float,
) -> float:
    diag = torch.diagonal(matrix).detach()
    if int(diag.numel()) == 0:
        return float(absolute)
    scale = torch.mean(torch.clamp(torch.abs(diag), min=0.0))
    scale_value = float(scale.detach().cpu().item())
    if not np.isfinite(scale_value):
        scale_value = 1.0
    return max(float(absolute), float(relative) * max(scale_value, 1e-30))


def _value_mean(emulator: ScalarEmulator, inputs: Tensor) -> Tensor:
    x, theta = _split_inputs(inputs, dim_x=emulator.dim_x)
    mean = emulator.mean(x, theta)
    return mean.reshape(inputs.shape[0], -1)[:, 0].to(dtype=emulator.dtype, device=emulator.device)


def _value_covariance(emulator: ScalarEmulator, inputs: Tensor) -> Tensor:
    x, theta = _split_inputs(inputs, dim_x=emulator.dim_x)
    _, covariance = emulator.value_posterior(x, theta, include_noise=False)
    return covariance.to(dtype=emulator.dtype, device=emulator.device)


def _build_target_grid(
    *,
    x_target: Tensor,
    theta_target: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    n_x = int(x_target.shape[0])
    n_theta = int(theta_target.shape[0])
    target_x = x_target.repeat(n_theta, 1)
    target_theta = theta_target.repeat_interleave(n_x, dim=0)
    target_inputs = torch.cat([target_x, target_theta], dim=1)
    return target_x, target_theta, target_inputs


def _pogc_default_projection_points_from_bounds(
    bounds: Tensor,
    n_points: int,
    *,
    seed: Optional[int],
) -> Tensor:
    """Mirror POGC's default projection-point rule on an explicit box."""

    n_points = int(n_points)
    if n_points <= 0:
        raise ValueError("n_jacobian_x_target must be positive")
    dim_x = int(bounds.shape[0])
    if dim_x == 1:
        return torch.linspace(
            float(bounds[0, 0].detach().cpu().item()),
            float(bounds[0, 1].detach().cpu().item()),
            n_points,
            dtype=bounds.dtype,
            device=bounds.device,
        ).reshape(-1, 1)
    return _random_uniform(bounds, n_points, seed=seed)


def _build_random_paired_candidates(
    *,
    x_candidates: Tensor,
    theta_candidates: Tensor,
    n_candidates: int,
    seed: Optional[int],
) -> Tensor:
    if int(n_candidates) <= 0:
        raise ValueError("n_candidates must be positive")
    if int(x_candidates.shape[0]) <= 0 or int(theta_candidates.shape[0]) <= 0:
        raise ValueError("x_candidates and theta_candidates must be nonempty")
    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(int(seed))
    x_index = torch.randint(
        int(x_candidates.shape[0]),
        (int(n_candidates),),
        generator=generator,
        device="cpu",
    ).to(device=x_candidates.device)
    theta_index = torch.randint(
        int(theta_candidates.shape[0]),
        (int(n_candidates),),
        generator=generator,
        device="cpu",
    ).to(device=theta_candidates.device)
    return torch.cat(
        [
            x_candidates.index_select(0, x_index),
            theta_candidates.index_select(0, theta_index),
        ],
        dim=1,
    )


def _build_cartesian_candidates(
    *,
    x_candidates: Tensor,
    theta_candidates: Tensor,
) -> Tensor:
    n_x = int(x_candidates.shape[0])
    n_theta = int(theta_candidates.shape[0])
    candidate_x = x_candidates.repeat(n_theta, 1)
    candidate_theta = theta_candidates.repeat_interleave(n_x, dim=0)
    return torch.cat([candidate_x, candidate_theta], dim=1)


def _value_target_blocks(
    *,
    emulator: ScalarEmulator,
    target_inputs: Tensor,
    selected_inputs: Optional[Tensor],
) -> tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
    n_target = int(target_inputs.shape[0])
    n_selected = 0 if selected_inputs is None else int(selected_inputs.shape[0])
    inputs = target_inputs if n_selected == 0 else torch.cat([target_inputs, selected_inputs], dim=0)
    covariance = _value_covariance(emulator, inputs)
    target_cov = covariance[:n_target, :n_target]
    if n_selected == 0:
        return target_cov, None, None
    selected_slice = slice(n_target, n_target + n_selected)
    target_selected_cov = covariance[:n_target, selected_slice]
    selected_cov = covariance[selected_slice, selected_slice]
    return target_cov, target_selected_cov, selected_cov


def _geometry_target_blocks(
    *,
    emulator: ScalarEmulator,
    value_target_inputs: Tensor,
    jacobian_target_inputs: Tensor,
    selected_inputs: Optional[Tensor],
) -> tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
    assert emulator.gp is not None
    n_value = int(value_target_inputs.shape[0])
    n_selected = 0 if selected_inputs is None else int(selected_inputs.shape[0])
    value_inputs = (
        value_target_inputs
        if n_selected == 0
        else torch.cat([value_target_inputs, selected_inputs], dim=0)
    )
    posterior = emulator.gp.value_jacobian_posterior(
        value_inputs,
        jacobian_inputs=jacobian_target_inputs,
        jacobian_dims=torch.arange(
            emulator.dim_x,
            emulator.dim_x + emulator.dim_theta,
            dtype=torch.long,
            device=emulator.device,
        ),
        include_value_noise=False,
    )
    value_cov = posterior.value_covariance[0].to(dtype=emulator.dtype, device=emulator.device)
    value_jac_cov = posterior.value_jacobian_covariance[0].to(dtype=emulator.dtype, device=emulator.device)
    jac_cov = posterior.jacobian_covariance[0].to(dtype=emulator.dtype, device=emulator.device)

    value_target_cov = value_cov[:n_value, :n_value]
    value_jac_target_cov = value_jac_cov[:n_value, :]
    target_cov = torch.cat(
        [
            torch.cat([value_target_cov, value_jac_target_cov], dim=1),
            torch.cat([value_jac_target_cov.T, jac_cov], dim=1),
        ],
        dim=0,
    )
    target_cov = 0.5 * (target_cov + target_cov.T)
    if n_selected == 0:
        return target_cov, None, None

    selected_slice = slice(n_value, n_value + n_selected)
    target_selected_top = value_cov[:n_value, selected_slice]
    target_selected_bottom = value_jac_cov[selected_slice, :].T
    target_selected_cov = torch.cat([target_selected_top, target_selected_bottom], dim=0)
    selected_cov = value_cov[selected_slice, selected_slice]
    return target_cov, target_selected_cov, selected_cov


def _make_target_state(
    *,
    emulator: ScalarEmulator,
    target_inputs: Tensor,
    jacobian_target_inputs: Tensor,
    selected_inputs: Optional[Tensor],
    include_gradient_target: bool,
    observation_noise: float,
    target_regularization: float,
    relative_target_regularization: float,
    jitter: float,
) -> _TargetConditioningState:
    if include_gradient_target:
        target_cov, target_selected_cov, selected_cov = _geometry_target_blocks(
            emulator=emulator,
            value_target_inputs=target_inputs,
            jacobian_target_inputs=jacobian_target_inputs,
            selected_inputs=selected_inputs,
        )
        target_jacobian_count = int(jacobian_target_inputs.shape[0]) * int(emulator.dim_theta)
    else:
        target_cov, target_selected_cov, selected_cov = _value_target_blocks(
            emulator=emulator,
            target_inputs=target_inputs,
            selected_inputs=selected_inputs,
        )
        target_jacobian_count = 0

    n_selected = 0 if selected_inputs is None else int(selected_inputs.shape[0])
    selected_chol: Optional[Tensor] = None
    target_cov_conditioned = target_cov
    if n_selected > 0:
        assert target_selected_cov is not None
        assert selected_cov is not None
        eye_selected = torch.eye(n_selected, dtype=selected_cov.dtype, device=selected_cov.device)
        selected_chol = _cholesky_with_jitter(
            selected_cov + float(observation_noise) * eye_selected,
            jitter=float(jitter),
        )
        solved_selected_target = torch.cholesky_solve(target_selected_cov.T, selected_chol)
        target_cov_conditioned = target_cov - target_selected_cov @ solved_selected_target
        target_cov_conditioned = 0.5 * (target_cov_conditioned + target_cov_conditioned.T)

    target_reg = _regularization_from_scale(
        target_cov_conditioned,
        absolute=float(target_regularization),
        relative=float(relative_target_regularization),
    )
    eye_target = torch.eye(
        target_cov_conditioned.shape[0],
        dtype=target_cov_conditioned.dtype,
        device=target_cov_conditioned.device,
    )
    target_chol = _cholesky_with_jitter(
        target_cov_conditioned + target_reg * eye_target,
        jitter=float(jitter),
    )
    return _TargetConditioningState(
        target_covariance=target_cov,
        target_covariance_conditioned=target_cov_conditioned,
        target_cholesky=target_chol,
        selected_cholesky=selected_chol,
        target_selected_covariance=target_selected_cov,
        target_variable_count=int(target_cov.shape[0]),
        target_value_count=int(target_inputs.shape[0]),
        target_jacobian_count=target_jacobian_count,
        selected_count=n_selected,
        target_regularization=float(target_reg),
    )


def _value_chunk_blocks(
    *,
    emulator: ScalarEmulator,
    target_inputs: Tensor,
    selected_inputs: Optional[Tensor],
    candidate_chunk: Tensor,
) -> _ChunkBlocks:
    n_target = int(target_inputs.shape[0])
    n_selected = 0 if selected_inputs is None else int(selected_inputs.shape[0])
    if n_selected > 0:
        value_inputs = torch.cat([target_inputs, selected_inputs, candidate_chunk], dim=0)
    else:
        value_inputs = torch.cat([target_inputs, candidate_chunk], dim=0)
    covariance = _value_covariance(emulator, value_inputs)
    cand_start = n_target + n_selected
    target_candidate_cov = covariance[:n_target, cand_start:]
    candidate_variance = torch.diagonal(covariance[cand_start:, cand_start:]).clone()
    selected_candidate_cov = None
    if n_selected > 0:
        selected_slice = slice(n_target, n_target + n_selected)
        selected_candidate_cov = covariance[selected_slice, cand_start:]
    return _ChunkBlocks(
        target_candidate_covariance=target_candidate_cov,
        selected_candidate_covariance=selected_candidate_cov,
        candidate_variance=candidate_variance,
    )


def _geometry_chunk_blocks(
    *,
    emulator: ScalarEmulator,
    value_target_inputs: Tensor,
    jacobian_target_inputs: Tensor,
    selected_inputs: Optional[Tensor],
    candidate_chunk: Tensor,
) -> _ChunkBlocks:
    assert emulator.gp is not None
    n_value = int(value_target_inputs.shape[0])
    n_selected = 0 if selected_inputs is None else int(selected_inputs.shape[0])
    if n_selected > 0:
        value_inputs = torch.cat([value_target_inputs, selected_inputs, candidate_chunk], dim=0)
    else:
        value_inputs = torch.cat([value_target_inputs, candidate_chunk], dim=0)
    posterior = emulator.gp.value_jacobian_posterior(
        value_inputs,
        jacobian_inputs=jacobian_target_inputs,
        jacobian_dims=torch.arange(
            emulator.dim_x,
            emulator.dim_x + emulator.dim_theta,
            dtype=torch.long,
            device=emulator.device,
        ),
        include_value_noise=False,
    )
    value_cov = posterior.value_covariance[0].to(dtype=emulator.dtype, device=emulator.device)
    value_jac_cov = posterior.value_jacobian_covariance[0].to(dtype=emulator.dtype, device=emulator.device)

    cand_start = n_value + n_selected
    value_target_candidate_cov = value_cov[:n_value, cand_start:]
    jacobian_target_candidate_cov = value_jac_cov[cand_start:, :].T
    target_candidate_cov = torch.cat([value_target_candidate_cov, jacobian_target_candidate_cov], dim=0)
    candidate_variance = torch.diagonal(value_cov[cand_start:, cand_start:]).clone()
    selected_candidate_cov = None
    if n_selected > 0:
        selected_slice = slice(n_value, n_value + n_selected)
        selected_candidate_cov = value_cov[selected_slice, cand_start:]
    return _ChunkBlocks(
        target_candidate_covariance=target_candidate_cov,
        selected_candidate_covariance=selected_candidate_cov,
        candidate_variance=candidate_variance,
    )


def _score_candidate_chunk(
    *,
    emulator: ScalarEmulator,
    target_inputs: Tensor,
    jacobian_target_inputs: Tensor,
    candidate_chunk: Tensor,
    selected_inputs: Optional[Tensor],
    target_state: _TargetConditioningState,
    include_gradient_target: bool,
    observation_noise: float,
    jitter: float,
) -> Tensor:
    if include_gradient_target:
        blocks = _geometry_chunk_blocks(
            emulator=emulator,
            value_target_inputs=target_inputs,
            jacobian_target_inputs=jacobian_target_inputs,
            selected_inputs=selected_inputs,
            candidate_chunk=candidate_chunk,
        )
    else:
        blocks = _value_chunk_blocks(
            emulator=emulator,
            target_inputs=target_inputs,
            selected_inputs=selected_inputs,
            candidate_chunk=candidate_chunk,
        )

    target_candidate_cov = blocks.target_candidate_covariance
    candidate_variance = blocks.candidate_variance
    if target_state.selected_count > 0:
        assert target_state.selected_cholesky is not None
        assert target_state.target_selected_covariance is not None
        assert blocks.selected_candidate_covariance is not None
        solved_selected_candidate = torch.cholesky_solve(
            blocks.selected_candidate_covariance,
            target_state.selected_cholesky,
        )
        target_candidate_cov = (
            target_candidate_cov
            - target_state.target_selected_covariance @ solved_selected_candidate
        )
        candidate_variance = candidate_variance - torch.sum(
            blocks.selected_candidate_covariance * solved_selected_candidate,
            dim=0,
        )

    solved_target_candidate = torch.cholesky_solve(
        target_candidate_cov,
        target_state.target_cholesky,
    )
    candidate_variance = torch.clamp(candidate_variance, min=0.0)
    conditional_variance = candidate_variance - torch.sum(target_candidate_cov * solved_target_candidate, dim=0)
    conditional_variance = torch.clamp(conditional_variance, min=0.0)

    numerator = torch.clamp(candidate_variance + float(observation_noise), min=float(jitter))
    denominator = torch.clamp(conditional_variance + float(observation_noise), min=float(jitter))
    scores = 0.5 * torch.log(numerator / denominator)
    return torch.clamp(scores, min=0.0)


def _score_all_candidates(
    *,
    emulator: ScalarEmulator,
    target_inputs: Tensor,
    jacobian_target_inputs: Tensor,
    candidate_inputs: Tensor,
    selected_inputs: Optional[Tensor],
    valid_mask: Tensor,
    target_state: _TargetConditioningState,
    include_gradient_target: bool,
    candidate_chunk_size: int,
    observation_noise: float,
    jitter: float,
) -> Tensor:
    scores = torch.full(
        (candidate_inputs.shape[0],),
        -torch.inf,
        dtype=emulator.dtype,
        device=emulator.device,
    )
    valid_indices = torch.nonzero(valid_mask, as_tuple=False).reshape(-1)
    for start in range(0, int(valid_indices.numel()), int(candidate_chunk_size)):
        stop = min(start + int(candidate_chunk_size), int(valid_indices.numel()))
        chunk_indices = valid_indices[start:stop]
        chunk = candidate_inputs.index_select(0, chunk_indices)
        chunk_scores = _score_candidate_chunk(
            emulator=emulator,
            target_inputs=target_inputs,
            jacobian_target_inputs=jacobian_target_inputs,
            candidate_chunk=chunk,
            selected_inputs=selected_inputs,
            target_state=target_state,
            include_gradient_target=include_gradient_target,
            observation_noise=float(observation_noise),
            jitter=float(jitter),
        )
        scores.index_copy_(0, chunk_indices, chunk_scores.to(dtype=scores.dtype))
    return scores


def _select_mi_points(
    *,
    method: Literal["OKOH", "POGC"],
    emulator: ScalarEmulator,
    theta_samples: Tensor | np.ndarray | Sequence[Sequence[float]],
    x_bounds: Optional[
        Tensor | np.ndarray | Sequence[tuple[float, float]] | Sequence[Sequence[float]]
    ] = None,
    theta_weights: Optional[Tensor | np.ndarray | Sequence[float]] = None,
    candidate_pool: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    x_candidate_pool: Optional[Tensor | np.ndarray | Sequence[float] | Sequence[Sequence[float]]] = None,
    theta_candidate_pool: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    n_x_target: int = 64,
    jacobian_x_target: Optional[Tensor | np.ndarray | Sequence[float] | Sequence[Sequence[float]]] = None,
    n_jacobian_x_target: Optional[int] = None,
    n_x_candidates: int = 256,
    max_theta_candidates: Optional[int] = 512,
    candidate_pairing: Literal["random", "cartesian"] = "random",
    n_candidates: int = 4096,
    max_theta_targets: Optional[int] = 96,
    max_target_points: Optional[int] = 4096,
    max_jacobian_target_points: Optional[int] = 2048,
    batch_size: int = 1,
    sampler: Literal["sobol", "random"] = "sobol",
    candidate_chunk_size: int = 128,
    existing_inputs: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    exclude_training_inputs: bool = True,
    exclusion_radius: Optional[float] = None,
    duplicate_atol: float = 1e-10,
    observation_noise: float = 0.0,
    target_regularization: float = 1e-10,
    relative_target_regularization: float = 1e-8,
    jitter: float = 1e-10,
    seed: Optional[int] = None,
    include_gradient_target: bool = False,
) -> JointMICEResult:
    if not isinstance(emulator, ScalarEmulator):
        raise TypeError("MICE selection currently supports ScalarEmulator only")
    if not emulator.is_fitted or emulator.gp is None:
        raise RuntimeError("emulator must be fitted before MICE selection")
    if int(emulator.output_dim) != 1:
        raise ValueError("MICE selection currently supports scalar emulator outputs only")
    batch_size = int(batch_size)
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if int(candidate_chunk_size) <= 0:
        raise ValueError("candidate_chunk_size must be positive")
    if float(observation_noise) < 0.0:
        raise ValueError("observation_noise must be nonnegative")
    if float(target_regularization) < 0.0:
        raise ValueError("target_regularization must be nonnegative")
    if float(relative_target_regularization) < 0.0:
        raise ValueError("relative_target_regularization must be nonnegative")
    if candidate_pairing not in {"random", "cartesian"}:
        raise ValueError("candidate_pairing must be 'random' or 'cartesian'")
    if int(n_x_target) <= 0:
        raise ValueError("n_x_target must be positive")
    if n_jacobian_x_target is not None and int(n_jacobian_x_target) <= 0:
        raise ValueError("n_jacobian_x_target must be positive when provided")
    if int(n_x_candidates) <= 0:
        raise ValueError("n_x_candidates must be positive")

    device = emulator.device
    dtype = emulator.dtype
    dim_x = int(emulator.dim_x)
    dim_theta = int(emulator.dim_theta)
    total_dim = dim_x + dim_theta

    theta_samples_all = _as_matrix(
        theta_samples,
        dim=dim_theta,
        name="theta_samples",
        dtype=dtype,
        device=device,
    )
    theta_weights_all = None
    if theta_weights is not None:
        theta_weights_all = torch.as_tensor(theta_weights, dtype=torch.float64, device=device).reshape(-1)
        if int(theta_weights_all.numel()) != int(theta_samples_all.shape[0]):
            raise ValueError("theta_weights length must match theta_samples")
        theta_weights_all = _normalize_weights(theta_weights_all, name="theta_weights")

    theta_targets, theta_indices = _subsample_rows_with_indices(
        theta_samples_all,
        max_rows=max_theta_targets,
        seed=seed,
        weights=theta_weights_all,
        weight_name="theta_weights",
    )
    theta_subsampled = int(theta_targets.shape[0]) != int(theta_samples_all.shape[0])

    if x_bounds is None:
        raise ValueError("x_bounds is required for MICE target and candidate generation")
    x_bounds_t = _as_bounds(x_bounds, dim=dim_x, name="x_bounds", dtype=dtype, device=device)
    x_target_t = _draw_uniform(
        x_bounds_t,
        int(n_x_target),
        sampler=sampler,
        seed=None if seed is None else seed + 17,
    )
    x_target_mode = "domain_sobol" if sampler == "sobol" else "domain_random"
    target_x, target_theta, target_inputs = _build_target_grid(
        x_target=x_target_t,
        theta_target=theta_targets,
    )
    target_subsampled = False
    if max_target_points is not None and int(target_inputs.shape[0]) > int(max_target_points):
        target_inputs, target_point_indices = _subsample_rows_with_indices(
            target_inputs,
            max_rows=max_target_points,
            seed=None if seed is None else seed + 29,
        )
        target_x, target_theta = _split_inputs(target_inputs, dim_x=dim_x)
        target_subsampled = True
    else:
        target_point_indices = torch.arange(int(target_inputs.shape[0]), dtype=torch.long, device=device)

    if include_gradient_target:
        if jacobian_x_target is None:
            n_jac_x = max(64, int(n_x_target)) if n_jacobian_x_target is None else int(n_jacobian_x_target)
            jacobian_x_target_t = _pogc_default_projection_points_from_bounds(
                x_bounds_t,
                n_jac_x,
                seed=None if seed is None else seed + 31,
            )
            jacobian_target_mode = "pogc_default_projection_from_x_bounds"
        else:
            jacobian_x_target_t = _as_matrix(
                jacobian_x_target,
                dim=dim_x,
                name="jacobian_x_target",
                dtype=dtype,
                device=device,
            )
            n_jac_x = int(jacobian_x_target_t.shape[0])
            jacobian_target_mode = "explicit_projection_points"
        jacobian_target_x, jacobian_target_theta, jacobian_target_inputs = _build_target_grid(
            x_target=jacobian_x_target_t,
            theta_target=theta_targets,
        )
        jacobian_target_subsampled = False
        if (
            max_jacobian_target_points is not None
            and int(jacobian_target_inputs.shape[0]) > int(max_jacobian_target_points)
        ):
            jacobian_target_inputs, jacobian_target_point_indices = _subsample_rows_with_indices(
                jacobian_target_inputs,
                max_rows=int(max_jacobian_target_points),
                seed=None if seed is None else seed + 37,
            )
            jacobian_target_x, jacobian_target_theta = _split_inputs(jacobian_target_inputs, dim_x=dim_x)
            jacobian_target_subsampled = True
        else:
            jacobian_target_point_indices = torch.arange(
                int(jacobian_target_inputs.shape[0]),
                dtype=torch.long,
                device=device,
            )
    else:
        n_jac_x = 0
        jacobian_x_target_t = torch.empty((0, dim_x), dtype=dtype, device=device)
        jacobian_target_x = jacobian_x_target_t
        jacobian_target_theta = torch.empty((0, dim_theta), dtype=dtype, device=device)
        jacobian_target_inputs = torch.empty((0, total_dim), dtype=dtype, device=device)
        jacobian_target_point_indices = torch.empty((0,), dtype=torch.long, device=device)
        jacobian_target_subsampled = False
        jacobian_target_mode = "disabled"

    if candidate_pool is None:
        if x_candidate_pool is None:
            x_candidates = _draw_uniform(
                x_bounds_t,
                int(n_x_candidates),
                sampler=sampler,
                seed=None if seed is None else seed + 43,
            )
            x_candidate_mode = "domain_sobol" if sampler == "sobol" else "domain_random"
        else:
            x_candidates = _as_matrix(
                x_candidate_pool,
                dim=dim_x,
                name="x_candidate_pool",
                dtype=dtype,
                device=device,
            )
            x_candidate_mode = "explicit"

        if theta_candidate_pool is None:
            theta_candidates, theta_candidate_indices = _subsample_rows_with_indices(
                theta_samples_all,
                max_rows=max_theta_candidates,
                seed=None if seed is None else seed + 53,
                weights=theta_weights_all,
                weight_name="theta_weights",
            )
            theta_candidate_mode = "posterior_particles"
        else:
            theta_candidates = _as_matrix(
                theta_candidate_pool,
                dim=dim_theta,
                name="theta_candidate_pool",
                dtype=dtype,
                device=device,
            )
            theta_candidate_indices = torch.arange(
                int(theta_candidates.shape[0]),
                dtype=torch.long,
                device=device,
            )
            theta_candidate_mode = "explicit"

        if candidate_pairing == "cartesian":
            candidate_inputs = _build_cartesian_candidates(
                x_candidates=x_candidates,
                theta_candidates=theta_candidates,
            )
            if int(candidate_inputs.shape[0]) > int(n_candidates):
                candidate_inputs, _ = _subsample_rows_with_indices(
                    candidate_inputs,
                    max_rows=int(n_candidates),
                    seed=None if seed is None else seed + 59,
                )
        else:
            candidate_inputs = _build_random_paired_candidates(
                x_candidates=x_candidates,
                theta_candidates=theta_candidates,
                n_candidates=int(n_candidates),
                seed=None if seed is None else seed + 59,
            )
    else:
        candidate_inputs = _as_matrix(
            candidate_pool,
            dim=total_dim,
            name="candidate_pool",
            dtype=dtype,
            device=device,
        )
        x_candidates, theta_candidates = _split_inputs(candidate_inputs, dim_x=dim_x)
        theta_candidate_indices = torch.arange(int(theta_candidates.shape[0]), dtype=torch.long, device=device)
        x_candidate_mode = "joint_pool"
        theta_candidate_mode = "joint_pool"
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

    selected_indices: list[Tensor] = []
    selected_scores: list[Tensor] = []
    selected_fantasy_values: list[Tensor] = []
    selected_inputs: Optional[Tensor] = None
    score_history: list[Tensor] = []
    target_regularization_history: list[float] = []
    target_variable_count_history: list[int] = []
    active_mask = valid_mask.clone()
    batch_exclusion_radius = duplicate_atol if exclusion_radius is None else float(exclusion_radius)

    for selection_step in range(batch_size):
        target_state = _make_target_state(
            emulator=emulator,
            target_inputs=target_inputs,
            jacobian_target_inputs=jacobian_target_inputs,
            selected_inputs=selected_inputs,
            include_gradient_target=include_gradient_target,
            observation_noise=float(observation_noise),
            target_regularization=float(target_regularization),
            relative_target_regularization=float(relative_target_regularization),
            jitter=float(jitter),
        )
        target_regularization_history.append(target_state.target_regularization)
        target_variable_count_history.append(target_state.target_variable_count)
        scores = _score_all_candidates(
            emulator=emulator,
            target_inputs=target_inputs,
            jacobian_target_inputs=jacobian_target_inputs,
            candidate_inputs=candidate_inputs,
            selected_inputs=selected_inputs,
            valid_mask=active_mask,
            target_state=target_state,
            include_gradient_target=include_gradient_target,
            candidate_chunk_size=int(candidate_chunk_size),
            observation_noise=float(observation_noise),
            jitter=float(jitter),
        )
        if not bool(torch.any(torch.isfinite(scores)).detach().cpu().item()):
            raise RuntimeError("all MICE candidate scores are non-finite")
        best_index = torch.argmax(scores)
        best_score = scores[best_index]
        selected_indices.append(best_index.reshape(()))
        selected_scores.append(best_score.reshape(()))
        new_input = candidate_inputs[best_index].reshape(1, -1)
        selected_fantasy_values.append(_value_mean(emulator, new_input).reshape(()))
        distances_to_new = torch.linalg.vector_norm(candidate_inputs - new_input, dim=1)
        active_mask = active_mask & (distances_to_new > float(batch_exclusion_radius))
        selected_inputs = new_input if selected_inputs is None else torch.cat([selected_inputs, new_input], dim=0)
        score_history.append(scores)
        remaining_needed = batch_size - int(selection_step) - 1
        if remaining_needed > 0 and int(torch.sum(active_mask).detach().cpu().item()) < remaining_needed:
            raise ValueError("not enough valid candidates remain for the requested batch size")

    assert selected_inputs is not None
    selected_indices_t = torch.stack(selected_indices).to(dtype=torch.long, device=device)
    selected_scores_t = torch.stack(selected_scores).to(dtype=dtype, device=device)
    selected_fantasy_values_t = torch.stack(selected_fantasy_values).to(dtype=dtype, device=device)
    score_history_t = torch.stack(score_history, dim=0)
    selected_x, selected_theta = _split_inputs(selected_inputs, dim_x=dim_x)

    target_mode = "value_jacobian" if include_gradient_target else "value"
    metadata = {
        "acquisition": "mice_type_mutual_information",
        "method": method,
        "target_mode": target_mode,
        "include_gradient_uncertainty": bool(include_gradient_target),
        "batch_strategy": "greedy_conditional_mutual_information",
        "batch_size": int(batch_size),
        "fantasy_values_affect_scores": False,
        "pending_covariance_update": "schur_complement",
        "emulator": "ScalarEmulator",
        "dim_x": dim_x,
        "dim_theta": dim_theta,
        "n_theta_samples_original": int(theta_samples_all.shape[0]),
        "n_theta_targets": int(theta_targets.shape[0]),
        "theta_target_subsampled": bool(theta_subsampled),
        "theta_target_weight_mode": (
            "weighted_mc_subsample" if theta_weights_all is not None else "uniform_empirical"
        ),
        "x_target_mode": x_target_mode,
        "n_x_target": int(x_target_t.shape[0]),
        "n_target_points": int(target_inputs.shape[0]),
        "target_point_subsampled": bool(target_subsampled),
        "target_value_count": int(target_inputs.shape[0]),
        "jacobian_target_mode": jacobian_target_mode,
        "n_jacobian_x_target": int(jacobian_x_target_t.shape[0]),
        "n_jacobian_target_points": int(jacobian_target_inputs.shape[0]),
        "jacobian_target_point_subsampled": bool(jacobian_target_subsampled),
        "jacobian_target_point_indices": jacobian_target_point_indices.detach().cpu().numpy().tolist(),
        "target_jacobian_count": int(jacobian_target_inputs.shape[0] * dim_theta),
        "target_variable_count": int(target_inputs.shape[0] + jacobian_target_inputs.shape[0] * dim_theta),
        "target_regularization": float(target_regularization),
        "relative_target_regularization": float(relative_target_regularization),
        "target_regularization_history": list(target_regularization_history),
        "target_variable_count_history": list(target_variable_count_history),
        "candidate_x_mode": x_candidate_mode,
        "candidate_theta_mode": theta_candidate_mode,
        "candidate_pairing": candidate_pairing,
        "n_x_candidates_base": int(x_candidates.shape[0]),
        "n_theta_candidates_base": int(theta_candidates.shape[0]),
        "theta_candidate_indices": theta_candidate_indices.detach().cpu().numpy().tolist(),
        "n_candidates": int(candidate_inputs.shape[0]),
        "n_valid_candidates": int(torch.sum(valid_mask).detach().cpu().item()),
        "sampler": sampler,
        "candidate_chunk_size": int(candidate_chunk_size),
        "observation_noise": float(observation_noise),
        "jitter": float(jitter),
        "exclude_training_inputs": bool(exclude_training_inputs),
        "exclusion_radius": None if exclusion_radius is None else float(exclusion_radius),
        "duplicate_atol": float(duplicate_atol),
        "max_theta_targets": None if max_theta_targets is None else int(max_theta_targets),
        "max_theta_candidates": None if max_theta_candidates is None else int(max_theta_candidates),
        "n_x_target_requested": int(n_x_target),
        "n_jacobian_x_target_requested": None if n_jacobian_x_target is None else int(n_jacobian_x_target),
        "n_x_candidates_requested": int(n_x_candidates),
        "max_target_points": None if max_target_points is None else int(max_target_points),
        "max_jacobian_target_points": (
            None if max_jacobian_target_points is None else int(max_jacobian_target_points)
        ),
        "target_point_indices": target_point_indices.detach().cpu().numpy().tolist(),
    }
    return JointMICEResult(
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
        target_x=target_x,
        target_theta=target_theta,
        target_inputs=target_inputs,
        jacobian_target_x=jacobian_target_x,
        jacobian_target_theta=jacobian_target_theta,
        jacobian_target_inputs=jacobian_target_inputs,
        target_theta_indices=theta_indices,
        metadata=metadata,
    )


def select_okoh_mice_points(
    *,
    emulator: ScalarEmulator,
    theta_samples: Tensor | np.ndarray | Sequence[Sequence[float]],
    x_bounds: Optional[
        Tensor | np.ndarray | Sequence[tuple[float, float]] | Sequence[Sequence[float]]
    ] = None,
    theta_weights: Optional[Tensor | np.ndarray | Sequence[float]] = None,
    candidate_pool: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    x_candidate_pool: Optional[Tensor | np.ndarray | Sequence[float] | Sequence[Sequence[float]]] = None,
    theta_candidate_pool: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    n_x_target: int = 64,
    n_x_candidates: int = 256,
    max_theta_candidates: Optional[int] = 512,
    candidate_pairing: Literal["random", "cartesian"] = "random",
    n_candidates: int = 4096,
    max_theta_targets: Optional[int] = 96,
    max_target_points: Optional[int] = 4096,
    batch_size: int = 1,
    sampler: Literal["sobol", "random"] = "sobol",
    candidate_chunk_size: int = 128,
    existing_inputs: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    exclude_training_inputs: bool = True,
    exclusion_radius: Optional[float] = None,
    duplicate_atol: float = 1e-10,
    observation_noise: float = 0.0,
    target_regularization: float = 1e-10,
    relative_target_regularization: float = 1e-8,
    jitter: float = 1e-10,
    seed: Optional[int] = None,
) -> JointMICEResult:
    """Select ``[x, theta]`` points with value-only MICE for OKOH.

    The physical-space target ``X_MI`` and candidate ``x`` values are generated
    internally from ``x_bounds``.  Candidate ``theta`` values are posterior
    particles by default.
    """

    return _select_mi_points(
        method="OKOH",
        emulator=emulator,
        theta_samples=theta_samples,
        x_bounds=x_bounds,
        theta_weights=theta_weights,
        candidate_pool=candidate_pool,
        x_candidate_pool=x_candidate_pool,
        theta_candidate_pool=theta_candidate_pool,
        n_x_target=n_x_target,
        jacobian_x_target=None,
        n_x_candidates=n_x_candidates,
        max_theta_candidates=max_theta_candidates,
        candidate_pairing=candidate_pairing,
        n_candidates=n_candidates,
        max_theta_targets=max_theta_targets,
        max_target_points=max_target_points,
        batch_size=batch_size,
        sampler=sampler,
        candidate_chunk_size=candidate_chunk_size,
        existing_inputs=existing_inputs,
        exclude_training_inputs=exclude_training_inputs,
        exclusion_radius=exclusion_radius,
        duplicate_atol=duplicate_atol,
        observation_noise=observation_noise,
        target_regularization=target_regularization,
        relative_target_regularization=relative_target_regularization,
        jitter=jitter,
        seed=seed,
        include_gradient_target=False,
    )


def select_pogc_mice_points(
    *,
    emulator: ScalarEmulator,
    theta_samples: Tensor | np.ndarray | Sequence[Sequence[float]],
    x_bounds: Optional[
        Tensor | np.ndarray | Sequence[tuple[float, float]] | Sequence[Sequence[float]]
    ] = None,
    theta_weights: Optional[Tensor | np.ndarray | Sequence[float]] = None,
    candidate_pool: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    x_candidate_pool: Optional[Tensor | np.ndarray | Sequence[float] | Sequence[Sequence[float]]] = None,
    theta_candidate_pool: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    n_x_target: int = 64,
    jacobian_x_target: Optional[Tensor | np.ndarray | Sequence[float] | Sequence[Sequence[float]]] = None,
    n_jacobian_x_target: Optional[int] = None,
    n_x_candidates: int = 256,
    max_theta_candidates: Optional[int] = 512,
    candidate_pairing: Literal["random", "cartesian"] = "random",
    n_candidates: int = 4096,
    max_theta_targets: Optional[int] = 64,
    max_target_points: Optional[int] = 2048,
    max_jacobian_target_points: Optional[int] = 2048,
    batch_size: int = 1,
    sampler: Literal["sobol", "random"] = "sobol",
    candidate_chunk_size: int = 64,
    existing_inputs: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    exclude_training_inputs: bool = True,
    exclusion_radius: Optional[float] = None,
    duplicate_atol: float = 1e-10,
    observation_noise: float = 0.0,
    target_regularization: float = 1e-10,
    relative_target_regularization: float = 1e-8,
    jitter: float = 1e-10,
    seed: Optional[int] = None,
    include_gradient_uncertainty: bool = False,
) -> JointMICEResult:
    """Select ``[x, theta]`` points with a POGC-aware MICE-type criterion.

    When ``include_gradient_uncertainty`` is true, the target random variable is
    ``[eta(T), vec(d eta(T) / d theta)]``.  ``jacobian_x_target`` can be used
    to pass the fitted POGC discrepancy projection points so the derivative
    target is evaluated on the same empirical geometry measure as the POGC
    likelihood.  Setting ``include_gradient_uncertainty`` to false gives the
    value-only posterior target while keeping the POGC posterior samples.
    """

    return _select_mi_points(
        method="POGC",
        emulator=emulator,
        theta_samples=theta_samples,
        x_bounds=x_bounds,
        theta_weights=theta_weights,
        candidate_pool=candidate_pool,
        x_candidate_pool=x_candidate_pool,
        theta_candidate_pool=theta_candidate_pool,
        n_x_target=n_x_target,
        jacobian_x_target=jacobian_x_target,
        n_jacobian_x_target=n_jacobian_x_target,
        n_x_candidates=n_x_candidates,
        max_theta_candidates=max_theta_candidates,
        candidate_pairing=candidate_pairing,
        n_candidates=n_candidates,
        max_theta_targets=max_theta_targets,
        max_target_points=max_target_points,
        max_jacobian_target_points=max_jacobian_target_points,
        batch_size=batch_size,
        sampler=sampler,
        candidate_chunk_size=candidate_chunk_size,
        existing_inputs=existing_inputs,
        exclude_training_inputs=exclude_training_inputs,
        exclusion_radius=exclusion_radius,
        duplicate_atol=duplicate_atol,
        observation_noise=observation_noise,
        target_regularization=target_regularization,
        relative_target_regularization=relative_target_regularization,
        jitter=jitter,
        seed=seed,
        include_gradient_target=bool(include_gradient_uncertainty),
    )


__all__ = [
    "JointMICEResult",
    "select_okoh_mice_points",
    "select_pogc_mice_points",
]
