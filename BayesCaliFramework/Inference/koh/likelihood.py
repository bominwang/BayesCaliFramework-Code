# -*- coding: utf-8 -*-
"""KOH-style calibration likelihood and simulator observation adapter."""
from __future__ import annotations

import math
from typing import Optional, Sequence

import torch

from BayesCaliFramework.Discrepancy import KOHDiscrepancy
from BayesCaliFramework.Discrepancy.gp_kernel import as_2d_points, as_column, stable_cholesky
from BayesCaliFramework.Simulator.gp_training import EmulatorGeometryPosterior, FieldEmulator, ScalarEmulator

Tensor = torch.Tensor


class SimulatorObservationAdapter:
    """
    Uniform observation interface for ScalarEmulator and FieldEmulator.

    Semantics:
    - X_obs: physical coordinates of the observation vector and discrepancy domain.
    - H_obs: linear map from the full discrete field to observations.
    - X_field/observation_matrix are accepted only as compatibility aliases.
    """

    def __init__(
        self,
        *,
        emulator: ScalarEmulator | FieldEmulator,
        X_obs: Optional[Tensor] = None,
        H_obs: Optional[Tensor] = None,
        observation_indices: Optional[Sequence[int] | Tensor] = None,
        X_field: Optional[Tensor] = None,
        observation_matrix: Optional[Tensor] = None,
    ) -> None:
        self.emulator = emulator
        self.device = emulator.device
        self.dtype = emulator.dtype

        if X_obs is None and X_field is not None:
            X_obs = X_field
        if H_obs is None and observation_matrix is not None:
            H_obs = observation_matrix

        self.observation_indices = observation_indices
        self.H_obs = None if H_obs is None else torch.as_tensor(H_obs, dtype=self.dtype, device=self.device)
        self.observation_matrix = self.H_obs

        if isinstance(emulator, ScalarEmulator):
            if X_obs is None:
                raise ValueError("ScalarEmulator requires X_obs")
            if self.H_obs is not None or observation_indices is not None:
                raise ValueError("ScalarEmulator predicts directly at X_obs; do not pass H_obs or indices")
            self.mode = "scalar"
            self.X_obs = as_2d_points(X_obs, dtype=self.dtype, device=self.device)
            self.n_obs = int(self.X_obs.shape[0])
            self.dim_theta = emulator.dim_theta
        elif isinstance(emulator, FieldEmulator):
            self.mode = "field"
            self.X_obs = None if X_obs is None else as_2d_points(X_obs, dtype=self.dtype, device=self.device)
            if self.H_obs is not None and observation_indices is not None:
                raise ValueError("H_obs and observation_indices cannot both be supplied")

            if observation_indices is not None:
                index_tensor = torch.as_tensor(observation_indices, dtype=torch.long, device=self.device).reshape(-1)
                self.n_obs = int(index_tensor.numel())
                if self.X_obs is None:
                    if emulator.field_points is None:
                        raise ValueError("observation_indices require X_obs or emulator.field_points")
                    self.X_obs = emulator.field_points.to(dtype=self.dtype, device=self.device).index_select(
                        0,
                        index_tensor,
                    )
            elif self.H_obs is not None:
                self.n_obs = int(self.H_obs.shape[0])
                if self.X_obs is None:
                    raise ValueError("H_obs requires matching X_obs as discrepancy coordinates")
            else:
                if self.X_obs is None:
                    if emulator.field_points is not None:
                        self.X_obs = emulator.field_points.to(dtype=self.dtype, device=self.device)
                    self.n_obs = emulator.field_dim
                elif emulator.field_points is not None:
                    field_points = emulator.field_points.to(dtype=self.dtype, device=self.device)
                    same_full_grid = self.X_obs.shape == field_points.shape and torch.allclose(
                        self.X_obs,
                        field_points,
                    )
                    if same_full_grid:
                        self.n_obs = emulator.field_dim
                    else:
                        self.H_obs = emulator.build_interpolation_matrix(self.X_obs)
                        self.observation_matrix = self.H_obs
                        self.n_obs = int(self.H_obs.shape[0])
                elif self.X_obs.shape[0] == emulator.field_dim:
                    self.n_obs = emulator.field_dim
                else:
                    raise ValueError(
                        "FieldEmulator needs H_obs/observation_indices, or field_points for interpolation"
                    )

            if self.X_obs is not None and self.X_obs.shape[0] != self.n_obs:
                raise ValueError("X_obs length must match the observation vector length")
            if self.H_obs is not None:
                if self.H_obs.ndim != 2:
                    raise ValueError("H_obs must be a 2D matrix")
                if self.H_obs.shape[1] != emulator.field_dim:
                    raise ValueError("H_obs columns must equal FieldEmulator.field_dim")
                if self.H_obs.shape[0] != self.n_obs:
                    raise ValueError("H_obs rows must equal the observation vector length")
            self.dim_theta = emulator.dim_theta
        else:
            raise TypeError("emulator must be ScalarEmulator or FieldEmulator")

        self.X_field = self.X_obs

    def mean_batch(self, theta_batch: Tensor) -> Tensor:
        """Return observation means with shape [batch, n_obs]."""
        theta_batch = torch.as_tensor(theta_batch, dtype=self.dtype, device=self.device)
        if theta_batch.ndim == 1:
            theta_batch = theta_batch.reshape(1, -1)
        if theta_batch.shape[1] != self.dim_theta:
            raise ValueError(f"theta dimension mismatch: expected {self.dim_theta}, got {theta_batch.shape[1]}")

        if self.mode == "scalar":
            assert self.X_obs is not None
            x_rep = self.X_obs.repeat(theta_batch.shape[0], 1)
            theta_rep = theta_batch.repeat_interleave(self.n_obs, dim=0)
            return self.emulator.mean(x_rep, theta_rep).reshape(theta_batch.shape[0], self.n_obs)

        values = self.emulator.predict_observations(
            theta_batch,
            observation_indices=self.observation_indices,
            observation_matrix=self.H_obs,
        )
        return values.reshape(theta_batch.shape[0], self.n_obs)

    def mean(self, theta: Tensor) -> Tensor:
        """Return observation mean as [n_obs, 1]."""
        return self.mean_batch(theta).reshape(-1, 1)

    def jacobian_theta(self, points: Tensor, theta: Tensor) -> Tensor:
        """Return d eta(points, theta) / d theta with shape [n_points, dim_theta]."""
        theta = torch.as_tensor(theta, dtype=self.dtype, device=self.device).reshape(-1)
        points = as_2d_points(points, dtype=self.dtype, device=self.device)
        if theta.numel() != self.dim_theta:
            raise ValueError(f"theta dimension mismatch: expected {self.dim_theta}, got {theta.numel()}")

        if self.mode == "scalar":
            jacobian = self.emulator.mean_jacobian_theta(points, theta)
            if jacobian.shape[1] != 1:
                raise ValueError("Current discrepancy models require scalar observation outputs")
            return jacobian[:, 0, :]

        if self.X_obs is not None and points.shape == self.X_obs.shape and torch.allclose(points, self.X_obs):
            jacobian = self.emulator.mean_jacobian_observations(
                theta.reshape(1, -1),
                observation_indices=self.observation_indices,
                observation_matrix=self.H_obs,
            )
        else:
            jacobian = self.emulator.mean_jacobian_at_points(theta.reshape(1, -1), target_points=points)
        return jacobian[0]

    def jacobian_theta_batch(self, points: Tensor, theta_batch: Tensor) -> Tensor:
        """Return batched d eta(points, theta) / d theta with shape [batch, n_points, dim_theta]."""
        points = as_2d_points(points, dtype=self.dtype, device=self.device)
        theta_batch = torch.as_tensor(theta_batch, dtype=self.dtype, device=self.device)
        if theta_batch.ndim == 1:
            theta_batch = theta_batch.reshape(1, -1)
        if theta_batch.shape[1] != self.dim_theta:
            raise ValueError(f"theta dimension mismatch: expected {self.dim_theta}, got {theta_batch.shape[1]}")

        if self.mode == "scalar":
            n_points = int(points.shape[0])
            x_rep = points.repeat(theta_batch.shape[0], 1)
            theta_rep = theta_batch.repeat_interleave(n_points, dim=0)
            jacobian = self.emulator.mean_jacobian_theta(x_rep, theta_rep)
            if jacobian.shape[1] != 1:
                raise ValueError("Current discrepancy models require scalar observation outputs")
            return jacobian[:, 0, :].reshape(theta_batch.shape[0], n_points, self.dim_theta)

        if self.X_obs is not None and points.shape == self.X_obs.shape and torch.allclose(points, self.X_obs):
            jacobian = self.emulator.mean_jacobian_observations(
                theta_batch,
                observation_indices=self.observation_indices,
                observation_matrix=self.H_obs,
            )
        else:
            jacobian = self.emulator.mean_jacobian_at_points(theta_batch, target_points=points)
        return jacobian

    def value_posterior(
        self,
        theta: Tensor,
        *,
        include_value_noise: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Return emulator value posterior in the calibration observation space."""
        theta = torch.as_tensor(theta, dtype=self.dtype, device=self.device)
        if theta.ndim == 1:
            theta = theta.reshape(1, -1)
        if theta.shape[0] != 1:
            raise ValueError("value_posterior currently expects one theta at a time")
        if theta.shape[1] != self.dim_theta:
            raise ValueError(f"theta dimension mismatch: expected {self.dim_theta}, got {theta.shape[1]}")

        if self.mode == "scalar":
            assert self.X_obs is not None
            return self.emulator.value_posterior(self.X_obs, theta, include_noise=include_value_noise)

        return self.emulator.value_posterior_observations(
            theta,
            observation_indices=self.observation_indices,
            observation_matrix=self.H_obs,
            include_noise=include_value_noise,
        )

    def joint_value_posterior(
        self,
        theta: Tensor,
        *,
        X_target: Tensor,
        target_observation_indices: Optional[Sequence[int] | Tensor] = None,
        target_observation_matrix: Optional[Tensor] = None,
        target_use_full_field: bool = False,
        interpolation_method: str = "linear",
        allow_extrapolation: bool = False,
        include_value_noise: bool = False,
    ) -> tuple[Tensor, Tensor, int]:
        """Return joint emulator value posterior for observation and prediction values."""
        theta = torch.as_tensor(theta, dtype=self.dtype, device=self.device)
        if theta.ndim == 1:
            theta = theta.reshape(1, -1)
        if theta.shape[0] != 1:
            raise ValueError("joint_value_posterior currently expects one theta at a time")
        if theta.shape[1] != self.dim_theta:
            raise ValueError(f"theta dimension mismatch: expected {self.dim_theta}, got {theta.shape[1]}")

        if self.mode == "scalar":
            assert self.X_obs is not None
            X_target = as_2d_points(X_target, dtype=self.dtype, device=self.device)
            X_value = torch.cat([self.X_obs, X_target], dim=0)
            mean, covariance = self.emulator.value_posterior(
                X_value,
                theta,
                include_noise=include_value_noise,
            )
            return mean, covariance, int(X_target.shape[0])

        obs_matrix = self._field_observation_matrix()
        target_matrix = self._field_target_matrix(
            X_target=X_target,
            target_observation_indices=target_observation_indices,
            target_observation_matrix=target_observation_matrix,
            target_use_full_field=target_use_full_field,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        combined_matrix = torch.cat([obs_matrix, target_matrix], dim=0)
        mean, covariance = self.emulator.value_posterior_observations(
            theta,
            observation_matrix=combined_matrix,
            include_noise=include_value_noise,
        )
        return mean, covariance, int(target_matrix.shape[0])

    def geometry_posterior(
        self,
        theta: Tensor,
        *,
        jacobian_points: Optional[Tensor] = None,
        include_value_noise: bool = False,
    ) -> EmulatorGeometryPosterior:
        """Return emulator value/Jacobian posterior at one theta.

        The value blocks are always in the observation vector space used by the
        Gaussian likelihood.  If ``jacobian_points`` is supplied, the Jacobian
        blocks are tangent functions evaluated at those projection/quadrature
        points.  Geometry-aware discrepancy models use these blocks to build
        theta-local tangent constraints or precision penalties; they are not
        likelihood-precision observation weights.
        """
        theta = torch.as_tensor(theta, dtype=self.dtype, device=self.device)
        if theta.ndim == 1:
            theta = theta.reshape(1, -1)
        if theta.shape[0] != 1:
            raise ValueError("geometry_posterior currently expects one theta at a time")
        if theta.shape[1] != self.dim_theta:
            raise ValueError(f"theta dimension mismatch: expected {self.dim_theta}, got {theta.shape[1]}")

        if self.mode == "scalar":
            assert self.X_obs is not None
            return self.emulator.geometry_posterior(
                self.X_obs,
                theta,
                jacobian_x=self.X_obs if jacobian_points is None else jacobian_points,
                jacobian_theta=theta,
                include_value_noise=include_value_noise,
            )

        jacobian_kwargs = {}
        if jacobian_points is not None:
            jacobian_points = as_2d_points(jacobian_points, dtype=self.dtype, device=self.device)
            same_as_observation_points = (
                self.X_obs is not None
                and jacobian_points.shape == self.X_obs.shape
                and torch.allclose(jacobian_points, self.X_obs)
            )
            if not same_as_observation_points:
                jacobian_kwargs["jacobian_observation_points"] = jacobian_points

        return self.emulator.geometry_posterior(
            theta,
            observation_indices=self.observation_indices,
            observation_matrix=self.H_obs,
            include_value_noise=include_value_noise,
            **jacobian_kwargs,
        )

    def geometry_posterior_batch(
        self,
        theta_batch: Tensor,
        *,
        jacobian_points: Optional[Tensor] = None,
        include_value_noise: bool = False,
    ) -> EmulatorGeometryPosterior:
        """Return batched observation-space geometry posterior when the emulator supports it."""
        theta_batch = torch.as_tensor(theta_batch, dtype=self.dtype, device=self.device)
        if theta_batch.ndim == 1:
            theta_batch = theta_batch.reshape(1, -1)
        if theta_batch.ndim != 2 or theta_batch.shape[1] != self.dim_theta:
            raise ValueError(f"theta dimension mismatch: expected {self.dim_theta}, got {theta_batch.shape[-1]}")

        if self.mode == "scalar":
            assert self.X_obs is not None
            jacobian_x = self.X_obs if jacobian_points is None else as_2d_points(
                jacobian_points,
                dtype=self.dtype,
                device=self.device,
            )
            return self.emulator.geometry_posterior_batch(
                self.X_obs,
                theta_batch,
                jacobian_x=jacobian_x,
                include_value_noise=include_value_noise,
            )

        jacobian_kwargs = {}
        if jacobian_points is not None:
            jacobian_points = as_2d_points(jacobian_points, dtype=self.dtype, device=self.device)
            same_as_observation_points = (
                self.X_obs is not None
                and jacobian_points.shape == self.X_obs.shape
                and torch.allclose(jacobian_points, self.X_obs)
            )
            if not same_as_observation_points:
                jacobian_kwargs["jacobian_observation_points"] = jacobian_points

        return self.emulator.geometry_posterior_batch(
            theta_batch,
            observation_indices=self.observation_indices,
            observation_matrix=self.H_obs,
            include_value_noise=include_value_noise,
            **jacobian_kwargs,
        )

    def _indices_to_field_matrix(self, indices: Sequence[int] | Tensor) -> Tensor:
        index_tensor = torch.as_tensor(indices, dtype=torch.long, device=self.device).reshape(-1)
        matrix = torch.zeros(
            index_tensor.numel(),
            self.emulator.field_dim,  # type: ignore[union-attr]
            dtype=self.dtype,
            device=self.device,
        )
        matrix[torch.arange(index_tensor.numel(), dtype=torch.long, device=self.device), index_tensor] = 1.0
        return matrix

    def _field_observation_matrix(self) -> Tensor:
        if self.mode != "field":
            raise RuntimeError("_field_observation_matrix is only valid for FieldEmulator")
        if self.H_obs is not None:
            return self.H_obs
        if self.observation_indices is not None:
            return self._indices_to_field_matrix(self.observation_indices)
        if self.n_obs == self.emulator.field_dim:  # type: ignore[union-attr]
            return torch.eye(self.emulator.field_dim, dtype=self.dtype, device=self.device)  # type: ignore[union-attr]
        if self.X_obs is not None:
            return self.emulator.build_interpolation_matrix(self.X_obs)  # type: ignore[union-attr]
        raise RuntimeError("cannot construct FieldEmulator observation matrix")

    def _field_target_matrix(
        self,
        *,
        X_target: Optional[Tensor],
        target_observation_indices: Optional[Sequence[int] | Tensor] = None,
        target_observation_matrix: Optional[Tensor] = None,
        target_use_full_field: bool = False,
        interpolation_method: str = "linear",
        allow_extrapolation: bool = False,
    ) -> Tensor:
        if self.mode != "field":
            raise RuntimeError("_field_target_matrix is only valid for FieldEmulator")
        supplied = sum(
            item is not None
            for item in (target_observation_indices, target_observation_matrix)
        ) + int(bool(target_use_full_field))
        if supplied > 1:
            raise ValueError("target observation indices, matrix and full-field flag are mutually exclusive")
        if target_observation_matrix is not None:
            matrix = torch.as_tensor(target_observation_matrix, dtype=self.dtype, device=self.device)
            if matrix.ndim != 2 or matrix.shape[1] != self.emulator.field_dim:  # type: ignore[union-attr]
                raise ValueError("target_observation_matrix must have shape [n_target, field_dim]")
            return matrix
        if target_observation_indices is not None:
            return self._indices_to_field_matrix(target_observation_indices)
        if target_use_full_field:
            return torch.eye(self.emulator.field_dim, dtype=self.dtype, device=self.device)  # type: ignore[union-attr]
        if X_target is None:
            raise ValueError("FieldEmulator prediction needs X_target or a target observation operator")
        X_target = as_2d_points(X_target, dtype=self.dtype, device=self.device)
        return self.emulator.build_interpolation_matrix(  # type: ignore[union-attr]
            X_target,
            method=interpolation_method,  # type: ignore[arg-type]
            allow_extrapolation=allow_extrapolation,
        )

    def joint_geometry_posterior(
        self,
        theta: Tensor,
        *,
        X_target: Tensor,
        jacobian_points: Optional[Tensor] = None,
        target_observation_indices: Optional[Sequence[int] | Tensor] = None,
        target_observation_matrix: Optional[Tensor] = None,
        target_use_full_field: bool = False,
        interpolation_method: str = "linear",
        allow_extrapolation: bool = False,
        include_value_noise: bool = False,
    ) -> tuple[EmulatorGeometryPosterior, int]:
        """Return joint emulator posterior for observation and prediction values.

        The value vector is ordered as ``[observed values, prediction values]``.
        The Jacobian block is still evaluated at ``jacobian_points`` because it
        defines the discrepancy orthogonality geometry, not the prediction
        target.
        """
        theta = torch.as_tensor(theta, dtype=self.dtype, device=self.device)
        if theta.ndim == 1:
            theta = theta.reshape(1, -1)
        if theta.shape[0] != 1:
            raise ValueError("joint_geometry_posterior currently expects one theta at a time")
        if theta.shape[1] != self.dim_theta:
            raise ValueError(f"theta dimension mismatch: expected {self.dim_theta}, got {theta.shape[1]}")

        if self.mode == "scalar":
            assert self.X_obs is not None
            X_target = as_2d_points(X_target, dtype=self.dtype, device=self.device)
            X_value = torch.cat([self.X_obs, X_target], dim=0)
            posterior = self.emulator.geometry_posterior(
                X_value,
                theta,
                jacobian_x=self.X_obs if jacobian_points is None else jacobian_points,
                jacobian_theta=theta,
                include_value_noise=include_value_noise,
            )
            return posterior, int(X_target.shape[0])

        obs_matrix = self._field_observation_matrix()
        target_matrix = self._field_target_matrix(
            X_target=X_target,
            target_observation_indices=target_observation_indices,
            target_observation_matrix=target_observation_matrix,
            target_use_full_field=target_use_full_field,
            interpolation_method=interpolation_method,
            allow_extrapolation=allow_extrapolation,
        )
        combined_matrix = torch.cat([obs_matrix, target_matrix], dim=0)
        jacobian_kwargs = {}
        if jacobian_points is not None:
            jacobian_kwargs["jacobian_observation_points"] = as_2d_points(
                jacobian_points,
                dtype=self.dtype,
                device=self.device,
            )
        posterior = self.emulator.geometry_posterior(
            theta,
            observation_matrix=combined_matrix,
            include_value_noise=include_value_noise,
            **jacobian_kwargs,
        )
        return posterior, int(target_matrix.shape[0])


class KOHCalibrationLikelihood:
    """
    KOH theta likelihood with fixed plug-in discrepancy hyperparameters.

    If ``include_emulator_uncertainty`` is false, the simulator emulator is
    treated as a deterministic mean predictor and the Cholesky factor can be
    cached.  If it is true, the simulator value process is marginalized at the
    observation locations, so its value covariance is added to the likelihood
    covariance at each theta.
    """

    def __init__(
        self,
        *,
        observation_adapter: SimulatorObservationAdapter,
        y_field: Tensor,
        discrepancy: Optional[KOHDiscrepancy],
        obs_noise_var: float,
        include_discrepancy: bool = True,
        include_emulator_uncertainty: bool = False,
    ) -> None:
        self.adapter = observation_adapter
        self.device = observation_adapter.device
        self.dtype = observation_adapter.dtype
        self.y_field = as_column(y_field, dtype=self.dtype, device=self.device)
        self.n_obs = int(self.y_field.shape[0])
        self.obs_noise_var = float(obs_noise_var)
        self.discrepancy = discrepancy if include_discrepancy else None
        self.include_discrepancy = self.discrepancy is not None
        self.include_emulator_uncertainty = bool(include_emulator_uncertainty)

        if self.n_obs != self.adapter.n_obs:
            raise ValueError("y_field length does not match simulator observation length")

        self.identity = torch.eye(self.n_obs, dtype=self.dtype, device=self.device)
        if self.include_discrepancy:
            if self.adapter.X_obs is None:
                raise ValueError("KOH discrepancy requires X_obs")
            self.delta_mean = self.discrepancy.mean(self.adapter.X_obs)
            self.discrepancy_cov = self.discrepancy.covariance(self.adapter.X_obs)
        else:
            self.delta_mean = torch.zeros(self.n_obs, 1, dtype=self.dtype, device=self.device)
            self.discrepancy_cov = torch.zeros(self.n_obs, self.n_obs, dtype=self.dtype, device=self.device)

        self.base_cov = self.discrepancy_cov + self.obs_noise_var * self.identity
        self.base_cholesky = stable_cholesky(self.base_cov)
        self.base_logdet = 2.0 * torch.sum(torch.log(torch.diagonal(self.base_cholesky)))

    def _log_likelihood_one_with_emulator_uncertainty(self, theta: Tensor) -> Tensor:
        eta, eta_cov = self.adapter.value_posterior(theta, include_value_noise=False)
        eta = eta.reshape(self.n_obs)
        eta_cov = eta_cov[: self.n_obs, : self.n_obs]
        covariance = self.base_cov + 0.5 * (eta_cov + eta_cov.T)
        cholesky = stable_cholesky(covariance)
        residual = self.y_field[:, 0] - eta - self.delta_mean[:, 0]
        whitened = torch.linalg.solve_triangular(cholesky, residual.reshape(-1, 1), upper=False)
        quadratic = torch.sum(whitened.square())
        logdet = 2.0 * torch.sum(torch.log(torch.diagonal(cholesky)))
        return -0.5 * (self.n_obs * math.log(2.0 * math.pi) + logdet + quadratic)

    def log_likelihood_batch(self, theta_batch: Tensor) -> Tensor:
        theta_batch = torch.as_tensor(theta_batch, dtype=self.dtype, device=self.device)
        if theta_batch.ndim == 1:
            theta_batch = theta_batch.reshape(1, -1)
        if self.include_emulator_uncertainty:
            values = [
                self._log_likelihood_one_with_emulator_uncertainty(theta_batch[idx])
                for idx in range(theta_batch.shape[0])
            ]
            return torch.stack(values).reshape(-1, 1)
        eta = self.adapter.mean_batch(theta_batch)
        pred_mean = eta + self.delta_mean[:, 0].unsqueeze(0)
        residual = self.y_field[:, 0].unsqueeze(0) - pred_mean
        whitened = torch.linalg.solve_triangular(self.base_cholesky, residual.T, upper=False)
        quadratic = torch.sum(whitened.square(), dim=0)
        log_likelihood = -0.5 * (
            self.n_obs * math.log(2.0 * math.pi)
            + self.base_logdet
            + quadratic
        )
        return log_likelihood.reshape(-1, 1)

    def log_likelihood(self, theta: Tensor) -> float:
        return float(self.log_likelihood_batch(theta).reshape(-1)[0].item())

    def residual_at_theta(self, theta: Tensor) -> Tensor:
        return self.y_field - self.adapter.mean(theta) - self.delta_mean
