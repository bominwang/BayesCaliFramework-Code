# -*- coding: utf-8 -*-
"""Posterior-weighted joint WIMSE acquisition for scalar emulators.

This module treats the calibration method as a black box.  The only method
output it consumes is a set of posterior samples for ``theta``.  The acquisition
itself uses the trained scalar GP emulator to compute the one-step posterior
variance reduction at target inputs ``[x, theta]``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional, Sequence

import numpy as np
import torch

from BayesCaliFramework.Simulator.gp_training import ScalarEmulator

Tensor = torch.Tensor


@dataclass
class JointWIMSEResult:
    """Container returned by :func:`select_joint_wimse_points`."""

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
    target_weights: Tensor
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
            "target_weights": to_numpy(self.target_weights),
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


def _lhs_uniform(
    bounds: Tensor,
    n_points: int,
    *,
    seed: Optional[int],
) -> Tensor:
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


def _subsample_rows(
    values: Tensor,
    *,
    max_rows: Optional[int],
    seed: Optional[int],
) -> Tensor:
    rows, _ = _subsample_rows_with_indices(values, max_rows=max_rows, seed=seed)
    return rows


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


def _uniform_weights(n_points: int, *, device: torch.device) -> Tensor:
    if int(n_points) <= 0:
        raise ValueError("n_points must be positive")
    return torch.full((int(n_points),), 1.0 / float(n_points), dtype=torch.float64, device=device)


def _cholesky_with_jitter(matrix: Tensor, *, jitter: float) -> Tensor:
    matrix = 0.5 * (matrix + matrix.T)
    eye = torch.eye(matrix.shape[0], dtype=matrix.dtype, device=matrix.device)
    current = max(float(jitter), 0.0)
    for _ in range(7):
        try:
            return torch.linalg.cholesky(matrix + current * eye)
        except RuntimeError:
            current = 1e-12 if current <= 0.0 else current * 10.0
    return torch.linalg.cholesky(matrix + current * eye)


def _build_target_grid(
    *,
    x_target: Tensor,
    theta_target: Tensor,
    x_weights: Optional[Tensor],
    theta_weights: Optional[Tensor],
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    n_x = int(x_target.shape[0])
    n_theta = int(theta_target.shape[0])
    target_x = x_target.repeat(n_theta, 1)
    target_theta = theta_target.repeat_interleave(n_x, dim=0)
    target_inputs = torch.cat([target_x, target_theta], dim=1)

    if x_weights is None:
        wx = _uniform_weights(n_x, device=x_target.device)
    else:
        wx = _normalize_weights(x_weights.to(device=x_target.device), name="x_weights")
        if int(wx.numel()) != n_x:
            raise ValueError(f"x_weights length mismatch: expected {n_x}, got {int(wx.numel())}")
    if theta_weights is None:
        wt = _uniform_weights(n_theta, device=x_target.device)
    else:
        wt = _normalize_weights(theta_weights.to(device=x_target.device), name="theta_weights")
        if int(wt.numel()) != n_theta:
            raise ValueError(f"theta_weights length mismatch: expected {n_theta}, got {int(wt.numel())}")
    target_weights = (wt.reshape(-1, 1) * wx.reshape(1, -1)).reshape(-1)
    target_weights = target_weights / torch.sum(target_weights)
    return target_x, target_theta, target_inputs, target_weights


def _build_joint_grid(x_values: Tensor, theta_values: Tensor) -> Tensor:
    n_x = int(x_values.shape[0])
    n_theta = int(theta_values.shape[0])
    x_rep = x_values.repeat(n_theta, 1)
    theta_rep = theta_values.repeat_interleave(n_x, dim=0)
    return torch.cat([x_rep, theta_rep], dim=1)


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
    # Chunk the distance check to keep memory bounded for large candidate pools.
    for start in range(0, candidate_inputs.shape[0], 2048):
        stop = min(start + 2048, candidate_inputs.shape[0])
        distances = torch.cdist(candidate_inputs[start:stop], existing_inputs)
        keep[start:stop] = torch.min(distances, dim=1).values > radius
    return keep


def _split_inputs(inputs: Tensor, *, dim_x: int) -> tuple[Tensor, Tensor]:
    return inputs[:, :dim_x], inputs[:, dim_x:]


def _value_covariance(emulator: ScalarEmulator, inputs: Tensor) -> Tensor:
    x, theta = _split_inputs(inputs, dim_x=emulator.dim_x)
    _, covariance = emulator.value_posterior(x, theta, include_noise=False)
    return covariance.to(dtype=emulator.dtype, device=emulator.device)


def _value_mean(emulator: ScalarEmulator, inputs: Tensor) -> Tensor:
    x, theta = _split_inputs(inputs, dim_x=emulator.dim_x)
    mean = emulator.mean(x, theta)
    return mean.reshape(inputs.shape[0], -1)[:, 0].to(dtype=emulator.dtype, device=emulator.device)


def _score_candidate_chunk(
    *,
    emulator: ScalarEmulator,
    target_inputs: Tensor,
    target_weights: Tensor,
    candidate_chunk: Tensor,
    selected_inputs: Optional[Tensor],
    observation_noise: float,
    jitter: float,
) -> Tensor:
    n_target = int(target_inputs.shape[0])
    n_selected = 0 if selected_inputs is None else int(selected_inputs.shape[0])
    if n_selected > 0:
        joint_inputs = torch.cat([target_inputs, selected_inputs, candidate_chunk], dim=0)
    else:
        joint_inputs = torch.cat([target_inputs, candidate_chunk], dim=0)
    covariance = _value_covariance(emulator, joint_inputs)

    cand_start = n_target + n_selected
    k_tc = covariance[:n_target, cand_start:]
    k_cc_diag = torch.diagonal(covariance[cand_start:, cand_start:]).clone()

    if n_selected > 0:
        selected_slice = slice(n_target, n_target + n_selected)
        k_tb = covariance[:n_target, selected_slice]
        k_bc = covariance[selected_slice, cand_start:]
        k_bb = covariance[selected_slice, selected_slice]
        eye_b = torch.eye(n_selected, dtype=covariance.dtype, device=covariance.device)
        k_bb = k_bb + float(observation_noise) * eye_b
        chol_b = _cholesky_with_jitter(k_bb, jitter=float(jitter))
        solve_b_c = torch.cholesky_solve(k_bc, chol_b)
        # Kriging-believer pending update: condition on earlier batch points
        # using fantasy observations at their predictive means.
        k_tc = k_tc - k_tb @ solve_b_c
        k_cc_diag = k_cc_diag - torch.sum(k_bc * solve_b_c, dim=0)

    denominator = torch.clamp(k_cc_diag + float(observation_noise), min=float(jitter))
    weighted_cross = target_weights.to(dtype=k_tc.dtype).reshape(-1, 1) * k_tc.square()
    return torch.sum(weighted_cross, dim=0) / denominator


def _score_all_candidates(
    *,
    emulator: ScalarEmulator,
    target_inputs: Tensor,
    target_weights: Tensor,
    candidate_inputs: Tensor,
    selected_inputs: Optional[Tensor],
    valid_mask: Tensor,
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
            target_weights=target_weights,
            candidate_chunk=chunk,
            selected_inputs=selected_inputs,
            observation_noise=observation_noise,
            jitter=jitter,
        )
        scores.index_copy_(0, chunk_indices, chunk_scores.to(dtype=scores.dtype))
    return scores


def _current_integrated_variance(
    *,
    emulator: ScalarEmulator,
    target_inputs: Tensor,
    target_weights: Tensor,
) -> Tensor:
    covariance = _value_covariance(emulator, target_inputs)
    variances = torch.clamp(torch.diagonal(covariance), min=0.0)
    return torch.sum(target_weights.to(dtype=variances.dtype) * variances)


def select_joint_wimse_points(
    *,
    emulator: ScalarEmulator,
    theta_samples: Tensor | np.ndarray | Sequence[Sequence[float]],
    theta_bounds: Optional[
        Tensor | np.ndarray | Sequence[tuple[float, float]] | Sequence[Sequence[float]]
    ] = None,
    x_bounds: Optional[Tensor | np.ndarray | Sequence[tuple[float, float]] | Sequence[Sequence[float]]] = None,
    x_target: Optional[Tensor | np.ndarray | Sequence[float] | Sequence[Sequence[float]]] = None,
    x_weights: Optional[Tensor | np.ndarray | Sequence[float]] = None,
    theta_weights: Optional[Tensor | np.ndarray | Sequence[float]] = None,
    candidate_pool: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    n_candidates: int = 4096,
    n_x_candidates: Optional[int] = None,
    max_theta_candidates: Optional[int] = 128,
    n_x_target: int = 64,
    max_theta_targets: Optional[int] = 256,
    max_target_points: Optional[int] = 4096,
    batch_size: int = 1,
    sampler: Literal["sobol", "random", "lhs"] = "sobol",
    candidate_chunk_size: int = 128,
    existing_inputs: Optional[Tensor | np.ndarray | Sequence[Sequence[float]]] = None,
    exclude_training_inputs: bool = True,
    exclusion_radius: Optional[float] = None,
    duplicate_atol: float = 1e-10,
    observation_noise: float = 0.0,
    jitter: float = 1e-10,
    seed: Optional[int] = None,
) -> JointWIMSEResult:
    """Select joint ``[x, theta]`` points by posterior-weighted WIMSE.

    Parameters
    ----------
    emulator:
        A fitted :class:`ScalarEmulator`.  Field emulators are intentionally not
        supported here because a field simulator run has a different cost model.
    theta_samples:
        Posterior samples from the current calibration method.  OKOH and POGC
        can therefore be used as black boxes.
    x_bounds:
        Bounds used to generate space-filling physical candidate inputs when
        ``candidate_pool`` is not supplied.  ``x_bounds`` is also used to
        generate target integration points when ``x_target`` is not supplied.
    theta_bounds:
        Retained for backward compatibility.  Default candidate generation uses
        posterior ``theta_samples`` rather than uniformly sampling this box.
    x_target:
        Physical input points for the WIMSE integration.  If omitted, Sobol or
        random points are drawn from ``x_bounds``.
    candidate_pool:
        Optional explicit candidate inputs with shape ``[n, dim_x + dim_theta]``.
    n_candidates:
        Approximate total number of joint candidates when ``candidate_pool`` is
        not supplied.  The generated candidate pool is the Cartesian product of
        ``n_x_candidates`` physical inputs and posterior theta candidates, so
        the final count may be slightly larger than this value.
    n_x_candidates:
        Number of physical input candidates drawn from ``x_bounds``.  If omitted,
        it is chosen from ``n_candidates`` and the number of theta candidates.
    max_theta_candidates:
        Maximum number of posterior theta samples used to form the candidate
        theta set.  Set to ``None`` to use all supplied posterior samples.
    batch_size:
        Number of simulator inputs to select in the current batch.
    observation_noise:
        Noise variance for future simulator observations.  Use zero for
        deterministic simulator calls.

    Returns
    -------
    JointWIMSEResult
        Selected ``x``, ``theta`` and diagnostic tensors.  The acquisition score
        is the expected reduction in emulator posterior variance over the
        empirical target measure defined by ``x_target`` and ``theta_samples``.
        For ``batch_size > 1``, points are selected by a Kriging-believer
        batch-sequential rule: previously selected batch points are treated as
        pending observations at the emulator predictive mean.  Because WIMSE
        only depends on posterior covariance, the implementation uses the
        equivalent Schur-complement covariance update; the fantasy means are
        recorded for diagnostics but do not affect the scores.
    """

    if not isinstance(emulator, ScalarEmulator):
        raise TypeError("select_joint_wimse_points currently supports ScalarEmulator only")
    if not emulator.is_fitted or emulator.gp is None:
        raise RuntimeError("emulator must be fitted before WIMSE selection")
    if int(emulator.output_dim) != 1:
        raise ValueError("joint WIMSE currently supports scalar emulator outputs only")
    batch_size = int(batch_size)
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if int(candidate_chunk_size) <= 0:
        raise ValueError("candidate_chunk_size must be positive")
    if float(observation_noise) < 0.0:
        raise ValueError("observation_noise must be nonnegative")

    device = emulator.device
    dtype = emulator.dtype
    dim_x = int(emulator.dim_x)
    dim_theta = int(emulator.dim_theta)
    total_dim = dim_x + dim_theta

    theta_bounds_t = None
    if theta_bounds is not None:
        theta_bounds_t = _as_bounds(theta_bounds, dim=dim_theta, name="theta_bounds", dtype=dtype, device=device)
    if x_bounds is not None:
        x_bounds_t = _as_bounds(x_bounds, dim=dim_x, name="x_bounds", dtype=dtype, device=device)
    else:
        x_bounds_t = None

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
            raise ValueError("theta_weights length must match the original theta_samples length")
        theta_weights_all = _normalize_weights(theta_weights_all, name="theta_weights")

    theta_samples_t, _theta_indices = _subsample_rows_with_indices(
        theta_samples_all,
        max_rows=max_theta_targets,
        seed=seed,
        weights=theta_weights_all,
        weight_name="theta_weights",
    )
    theta_subsampled = int(theta_samples_t.shape[0]) != int(theta_samples_all.shape[0])
    if theta_weights_all is not None and not theta_subsampled:
        theta_weights_t = theta_weights_all
    else:
        theta_weights_t = None

    if x_target is None:
        if x_bounds_t is None:
            raise ValueError("x_bounds is required when x_target is not supplied")
        x_target_t = _draw_uniform(x_bounds_t, int(n_x_target), sampler=sampler, seed=None if seed is None else seed + 17)
    else:
        x_target_t = _as_matrix(x_target, dim=dim_x, name="x_target", dtype=dtype, device=device)
    x_weights_t = None if x_weights is None else torch.as_tensor(x_weights, dtype=torch.float64, device=device)

    target_x, target_theta, target_inputs, target_weights = _build_target_grid(
        x_target=x_target_t,
        theta_target=theta_samples_t,
        x_weights=x_weights_t,
        theta_weights=theta_weights_t,
    )
    if max_target_points is not None and int(target_inputs.shape[0]) > int(max_target_points):
        target_inputs, _ = _subsample_rows_with_indices(
            target_inputs,
            max_rows=max_target_points,
            seed=None if seed is None else seed + 29,
            weights=target_weights,
            weight_name="target_weights",
        )
        target_x, target_theta = _split_inputs(target_inputs, dim_x=dim_x)
        target_weights = _uniform_weights(int(target_inputs.shape[0]), device=device)

    current_integrated_variance = _current_integrated_variance(
        emulator=emulator,
        target_inputs=target_inputs,
        target_weights=target_weights,
    )

    theta_candidates = None
    theta_candidate_indices = None
    theta_candidate_subsampled = False
    candidate_generation = "explicit_pool"
    n_x_candidates_actual = None
    if candidate_pool is None:
        if x_bounds_t is None:
            raise ValueError("x_bounds is required when candidate_pool is not supplied")
        theta_candidates, theta_candidate_indices = _subsample_rows_with_indices(
            theta_samples_all,
            max_rows=max_theta_candidates,
            seed=None if seed is None else seed + 41,
            weights=theta_weights_all,
            weight_name="theta_weights",
        )
        theta_candidate_subsampled = int(theta_candidates.shape[0]) != int(theta_samples_all.shape[0])
        if int(theta_candidates.shape[0]) <= 0:
            raise ValueError("theta candidate set cannot be empty")
        if n_x_candidates is None:
            n_x_candidates_actual = max(
                1,
                int(np.ceil(float(n_candidates) / float(theta_candidates.shape[0]))),
            )
        else:
            n_x_candidates_actual = int(n_x_candidates)
            if n_x_candidates_actual <= 0:
                raise ValueError("n_x_candidates must be positive when provided")
        x_candidates = _draw_uniform(
            x_bounds_t,
            n_x_candidates_actual,
            sampler=sampler,
            seed=None if seed is None else seed + 43,
        )
        candidate_inputs = _build_joint_grid(x_candidates, theta_candidates)
        candidate_generation = "x_space_filling_by_posterior_theta_cartesian"
    else:
        candidate_inputs = _as_matrix(
            candidate_pool,
            dim=total_dim,
            name="candidate_pool",
            dtype=dtype,
            device=device,
        )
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
    active_mask = valid_mask.clone()

    batch_exclusion_radius = duplicate_atol if exclusion_radius is None else float(exclusion_radius)
    for selection_step in range(batch_size):
        scores = _score_all_candidates(
            emulator=emulator,
            target_inputs=target_inputs,
            target_weights=target_weights,
            candidate_inputs=candidate_inputs,
            selected_inputs=selected_inputs,
            valid_mask=active_mask,
            candidate_chunk_size=int(candidate_chunk_size),
            observation_noise=float(observation_noise),
            jitter=float(jitter),
        )
        if not bool(torch.any(torch.isfinite(scores)).detach().cpu().item()):
            raise RuntimeError("all WIMSE candidate scores are non-finite")
        best_index = torch.argmax(scores)
        best_score = scores[best_index]
        selected_indices.append(best_index.reshape(()))
        selected_scores.append(best_score.reshape(()))
        new_input = candidate_inputs[best_index].reshape(1, -1)
        fantasy_value = _value_mean(emulator, new_input).reshape(())
        selected_fantasy_values.append(fantasy_value)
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
    total_selected_reduction = torch.sum(selected_scores_t)
    best_one_step_reduction = selected_scores_t[0]
    relative_one_step_reduction = best_one_step_reduction / torch.clamp(
        current_integrated_variance.to(dtype=selected_scores_t.dtype),
        min=float(jitter),
    )
    relative_batch_reduction = total_selected_reduction / torch.clamp(
        current_integrated_variance.to(dtype=selected_scores_t.dtype),
        min=float(jitter),
    )
    estimated_integrated_variance_after_batch = torch.clamp(
        current_integrated_variance.to(dtype=selected_scores_t.dtype) - total_selected_reduction,
        min=0.0,
    )

    metadata = {
        "acquisition": "posterior_weighted_joint_wimse",
        "batch_strategy": "kriging_believer",
        "batch_size": int(batch_size),
        "fantasy_observation": "emulator_predictive_mean",
        "fantasy_values_affect_scores": False,
        "pending_covariance_update": "schur_complement",
        "emulator": "ScalarEmulator",
        "dim_x": dim_x,
        "dim_theta": dim_theta,
        "n_theta_samples_original": int(theta_samples_all.shape[0]),
        "n_theta_targets": int(theta_samples_t.shape[0]),
        "theta_target_subsampled": bool(theta_subsampled),
        "theta_target_weight_mode": (
            "explicit"
            if theta_weights_all is not None and not theta_subsampled
            else "weighted_mc_subsample"
            if theta_weights_all is not None
            else "uniform_empirical"
        ),
        "n_x_targets": int(x_target_t.shape[0]),
        "n_target_points": int(target_inputs.shape[0]),
        "target_point_weight_mode": (
            "weighted_mc_subsample"
            if max_target_points is not None
            and int(theta_samples_t.shape[0]) * int(x_target_t.shape[0]) > int(max_target_points)
            else "explicit_product"
        ),
        "n_candidates": int(candidate_inputs.shape[0]),
        "requested_n_candidates": int(n_candidates),
        "n_valid_candidates": int(torch.sum(valid_mask).detach().cpu().item()),
        "candidate_generation": candidate_generation,
        "n_x_candidates": None if n_x_candidates_actual is None else int(n_x_candidates_actual),
        "n_theta_candidates": (
            None if theta_candidates is None else int(theta_candidates.shape[0])
        ),
        "max_theta_candidates": None if max_theta_candidates is None else int(max_theta_candidates),
        "theta_candidate_subsampled": bool(theta_candidate_subsampled),
        "theta_candidate_weight_mode": (
            "explicit_pool"
            if theta_candidates is None
            else "explicit"
            if theta_weights_all is not None and not theta_candidate_subsampled
            else "weighted_mc_subsample"
            if theta_weights_all is not None
            else "uniform_empirical"
        ),
        "theta_candidate_indices": (
            None if theta_candidate_indices is None else theta_candidate_indices.detach().cpu().numpy().tolist()
        ),
        "sampler": sampler,
        "candidate_chunk_size": int(candidate_chunk_size),
        "observation_noise": float(observation_noise),
        "jitter": float(jitter),
        "current_integrated_variance": float(current_integrated_variance.detach().cpu().item()),
        "estimated_integrated_variance_after_batch": float(
            estimated_integrated_variance_after_batch.detach().cpu().item()
        ),
        "best_one_step_reduction": float(best_one_step_reduction.detach().cpu().item()),
        "total_selected_reduction": float(total_selected_reduction.detach().cpu().item()),
        "relative_one_step_reduction": float(relative_one_step_reduction.detach().cpu().item()),
        "relative_batch_reduction": float(relative_batch_reduction.detach().cpu().item()),
        "exclude_training_inputs": bool(exclude_training_inputs),
        "exclusion_radius": None if exclusion_radius is None else float(exclusion_radius),
        "duplicate_atol": float(duplicate_atol),
        "max_theta_targets": None if max_theta_targets is None else int(max_theta_targets),
        "max_target_points": None if max_target_points is None else int(max_target_points),
    }
    return JointWIMSEResult(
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
        target_weights=target_weights,
        metadata=metadata,
    )
