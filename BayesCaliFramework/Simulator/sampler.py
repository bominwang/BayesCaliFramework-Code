# -*- coding: utf-8 -*-
"""Space-filling samplers for simulator design of experiments."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
import torch
from scipy.stats.qmc import LatinHypercube, Sobol

try:
    import openturns as ot
except ImportError:  # pragma: no cover
    ot = None


ArrayLikeBounds = Sequence[float] | np.ndarray | torch.Tensor


def _as_bounds(bounds: ArrayLikeBounds, *, name: str) -> np.ndarray:
    """Convert bounds to a one-dimensional float array."""
    arr = np.asarray(bounds, dtype=float).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{name} cannot be empty")
    return arr


def _validate_bounds(dimension: int, lower: ArrayLikeBounds, upper: ArrayLikeBounds) -> tuple[np.ndarray, np.ndarray]:
    """Validate and return lower/upper bounds."""
    lower_arr = _as_bounds(lower, name="lower")
    upper_arr = _as_bounds(upper, name="upper")
    if int(dimension) <= 0:
        raise ValueError("dimension must be positive")
    if lower_arr.size != int(dimension) or upper_arr.size != int(dimension):
        raise ValueError(
            f"bounds length ({lower_arr.size}, {upper_arr.size}) does not match dimension={dimension}"
        )
    if np.any(upper_arr <= lower_arr):
        raise ValueError("each upper bound must be strictly larger than the lower bound")
    return lower_arr, upper_arr


@dataclass
class StandardLHS:
    """
    Latin hypercube sampler using SciPy's discrepancy-optimized ``random-cd`` design.

    The sampler returns a torch tensor for compatibility with the emulator code.
    """

    dimension: int
    low_bound: ArrayLikeBounds
    upper_bound: ArrayLikeBounds
    dtype: torch.dtype = torch.float64

    def __post_init__(self) -> None:
        self.lower, self.upper = _validate_bounds(self.dimension, self.low_bound, self.upper_bound)

    def _map_to_bounds(self, unit_samples: np.ndarray) -> np.ndarray:
        return self.lower.reshape(1, -1) + (self.upper - self.lower).reshape(1, -1) * unit_samples

    def sample_numpy(self, num_samples: int, seed: int = 42) -> np.ndarray:
        """Return samples as a NumPy array with shape ``[num_samples, dimension]``."""
        if int(num_samples) <= 0:
            raise ValueError("num_samples must be positive")
        sampler = LatinHypercube(d=self.dimension, optimization="random-cd", seed=seed)
        return self._map_to_bounds(sampler.random(n=int(num_samples)))

    def __call__(self, num_samples: int, seed: int = 42) -> torch.Tensor:
        return torch.as_tensor(self.sample_numpy(num_samples, seed=seed), dtype=self.dtype)


@dataclass
class SobolSampler:
    """
    Scrambled Sobol sequence sampler for low-discrepancy simulator designs.

    Powers of two are generated with ``random_base2`` to preserve Sobol balance.
    Non-power-of-two sample sizes are still supported through SciPy's ``random``.
    """

    dimension: int
    low_bound: ArrayLikeBounds
    upper_bound: ArrayLikeBounds
    scramble: bool = True
    dtype: torch.dtype = torch.float64

    def __post_init__(self) -> None:
        self.lower, self.upper = _validate_bounds(self.dimension, self.low_bound, self.upper_bound)

    def _map_to_bounds(self, unit_samples: np.ndarray) -> np.ndarray:
        return self.lower.reshape(1, -1) + (self.upper - self.lower).reshape(1, -1) * unit_samples

    @staticmethod
    def _is_power_of_two(num_samples: int) -> bool:
        return num_samples > 0 and (num_samples & (num_samples - 1)) == 0

    def sample_numpy(self, num_samples: int, seed: int = 42) -> np.ndarray:
        """Return samples as a NumPy array with shape ``[num_samples, dimension]``."""
        num_samples = int(num_samples)
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        sampler = Sobol(d=self.dimension, scramble=self.scramble, seed=int(seed))
        if self._is_power_of_two(num_samples):
            unit_samples = sampler.random_base2(m=int(np.log2(num_samples)))
        else:
            unit_samples = sampler.random(n=num_samples)
        return self._map_to_bounds(np.asarray(unit_samples, dtype=float))

    def __call__(self, num_samples: int, seed: int = 42) -> torch.Tensor:
        return torch.as_tensor(self.sample_numpy(num_samples, seed=seed), dtype=self.dtype)


@dataclass
class OptLHS:
    """
    Optimized Latin hypercube sampler based on OpenTURNS.

    ``method='MCS'`` searches over many shuffled LHS candidates, while ``method='SA'``
    applies simulated annealing. ``metric='PhiP'`` is the default space-filling
    criterion and works well for low-to-moderate dimensional simulator designs.
    """

    dimension: int
    low_bound: ArrayLikeBounds
    upper_bound: ArrayLikeBounds
    method: Literal["MCS", "SA"] = "MCS"
    metric: Literal["C2", "Min", "PhiP"] = "PhiP"
    dtype: torch.dtype = torch.float64

    def __post_init__(self) -> None:
        if ot is None:
            raise ImportError("OptLHS requires openturns. Install openturns or use StandardLHS.")
        if self.method not in {"MCS", "SA"}:
            raise ValueError("method must be 'MCS' or 'SA'")
        if self.metric not in {"C2", "Min", "PhiP"}:
            raise ValueError("metric must be 'C2', 'Min', or 'PhiP'")
        self.lower, self.upper = _validate_bounds(self.dimension, self.low_bound, self.upper_bound)
        self.distribution = ot.ComposedDistribution(
            [ot.Uniform(float(self.lower[i]), float(self.upper[i])) for i in range(self.dimension)]
        )
        self.metric_function = self._build_metric()

    def _build_metric(self):
        if self.metric == "C2":
            return ot.SpaceFillingC2()
        if self.metric == "Min":
            return ot.SpaceFillingMinDist()
        return ot.SpaceFillingPhiP()

    def sample_numpy(
        self,
        num_samples: int,
        seed: int = 42,
        *,
        n_candidates: int = 2000,
        temperature: float = 10.0,
        cooling: float = 0.95,
        max_iterations: int = 2000,
    ) -> np.ndarray:
        """Return optimized LHS samples as a NumPy array."""
        if int(num_samples) <= 0:
            raise ValueError("num_samples must be positive")
        ot.RandomGenerator.SetSeed(int(seed))
        experiment = ot.LHSExperiment(self.distribution, int(num_samples))
        experiment.setAlwaysShuffle(True)
        if self.method == "MCS":
            sampler = ot.MonteCarloLHS(experiment, int(n_candidates), self.metric_function)
        else:
            profile = ot.GeometricProfile(float(temperature), float(cooling), int(max_iterations))
            sampler = ot.SimulatedAnnealingLHS(experiment, self.metric_function, profile)
        return np.asarray(sampler.generate(), dtype=float)

    def __call__(self, num_samples: int, seed: int = 42, **kwargs) -> torch.Tensor:
        return torch.as_tensor(self.sample_numpy(num_samples, seed=seed, **kwargs), dtype=self.dtype)


def optimized_lhs(
    num_samples: int,
    lower: ArrayLikeBounds,
    upper: ArrayLikeBounds,
    *,
    seed: int = 42,
    prefer_openturns: bool = True,
    n_candidates: int = 2000,
) -> np.ndarray:
    """
    Convenience function returning an optimized LHS design as NumPy.

    OpenTURNS ``OptLHS`` is used when available; otherwise SciPy ``StandardLHS``
    provides a deterministic fallback using centered-discrepancy optimization.
    """
    lower_arr = _as_bounds(lower, name="lower")
    upper_arr = _as_bounds(upper, name="upper")
    dim = int(lower_arr.size)
    if prefer_openturns and ot is not None:
        sampler = OptLHS(dim, lower_arr, upper_arr, method="MCS", metric="PhiP")
        return sampler.sample_numpy(num_samples, seed=seed, n_candidates=n_candidates)
    sampler = StandardLHS(dim, lower_arr, upper_arr)
    return sampler.sample_numpy(num_samples, seed=seed)


def sobol_sample(
    num_samples: int,
    lower: ArrayLikeBounds,
    upper: ArrayLikeBounds,
    *,
    seed: int = 42,
    scramble: bool = True,
) -> np.ndarray:
    """Convenience function returning a scrambled Sobol design as NumPy."""
    lower_arr = _as_bounds(lower, name="lower")
    upper_arr = _as_bounds(upper, name="upper")
    dim = int(lower_arr.size)
    sampler = SobolSampler(dim, lower_arr, upper_arr, scramble=scramble)
    return sampler.sample_numpy(num_samples, seed=seed)
