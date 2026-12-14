"""Cartesian point-target BP with one SKF correction per association hypothesis."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from bayesian_filter import Gaussian, ScoreKalmanFilter, ScoreMoments
from bayesian_filter._polynomial import combine, expansion, powers
from bayesian_filter.association import gaussian_likelihood
from bayesian_filter.filters._moment_prediction import linear_moments
from bayesian_filter.measurement import Cartesian
from bayesian_filter.motion import ConstantVelocity

from ._bp.filters.point import Alternatives, PointBP


@dataclass
class Diagnostics:
    edges: int = 0
    higher_order: int = 0
    invalid: int = 0
    failed_solve: int = 0
    invalid_weight: float = 0.0
    hit_weight: float = 0.0


@lru_cache
def _translation(n, degree):
    """Compile the multivariate binomial formula for a change of center."""
    basis = powers(n, degree)
    index = {alpha: i for i, alpha in enumerate(basis)}
    row, col, factor, delta = [], [], [], []
    for i, alpha in enumerate(basis):
        for beta, coefficient in expansion(alpha, np.ones(n)):
            row.append(i)
            col.append(index[beta])
            factor.append(coefficient)
            delta.append(np.subtract(alpha, beta))
    return basis, np.array(row), np.array(col), np.array(factor), np.array(delta)


def _values(state, degree):
    if isinstance(state, Gaussian):
        return linear_moments(degree, state.covariance)
    return state.central_moments


def mix(states, weights, order):
    """Marginalize the BP alternatives conditional on existence, including the miss."""
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    origin = states[0].mean
    offsets = np.stack([s.mean - origin for s in states])
    shift = np.sum(weights[:, None] * offsets, axis=0)
    mean = origin + shift
    offsets -= shift
    if order == 2:
        covariance = sum(w * s.covariance for s, w in zip(states, weights, strict=True))
        covariance += (offsets.T * weights) @ offsets
        return Gaussian(mean, (covariance + covariance.T) / 2)

    degree = 2 * order - 2
    n = len(mean)
    basis, row, col, factor, delta = _translation(n, degree)
    values = np.zeros(len(basis))
    for state, weight, diff in zip(states, weights, offsets, strict=True):
        if not weight:
            continue
        m = _values(state, degree)
        v = np.array([m[a] for a in basis])
        # Each component is centered at its own mean. Translate before weighting.
        multiplier = factor * np.prod(diff**delta, axis=1)
        values += weight * np.bincount(row, v[col] * multiplier, minlength=len(basis))
    values[0] = 1.0
    values[1 : n + 1] = 0.0
    return ScoreMoments(mean, dict(zip(basis, values, strict=True)))


@lru_cache
def _moment_indices(n, order):
    index = {a: i for i, a in enumerate(powers(n, 2 * order - 2))}
    monomials = powers(n, order - 1)
    return np.array([[index[combine(a, b)] for b in monomials] for a in monomials])


def valid_moments(state, order):
    """Necessary condition: E[q(X)^2] >= 0 for every polynomial through order r-1."""
    n = len(state.mean)
    values = [state.central_moments[a] for a in powers(n, 2 * order - 2)]
    gram = np.array(values)[_moment_indices(n, order)]
    if not np.all(np.diag(gram) > 0):
        return False
    scale = np.sqrt(np.diag(gram))
    return np.linalg.eigvalsh(gram / np.outer(scale, scale))[0] >= -1e-10


class BPSKF(PointBP):
    """Score Kalman state updates with the same Gaussian association scores as BP-EKF.

    Order 2 is a linear-Gaussian control. Higher orders retain mixed central
    moments across competing assignments. A failed correction is counted and
    retried at order 2, or raises when safeguard=False.
    """

    def __init__(self, model=None, *, order=3, params=None, safeguard=True):
        super().__init__(model, params=params)
        if self.model.dimensions != 2 or self.model.measurement_std <= 0:
            raise ValueError(
                "This experiment expects 2D Cartesian positions with positive noise"
            )
        if type(order) is not int or order not in (2, 3, 4):
            raise ValueError("Choose order 2, 3 or 4")
        motion = ConstantVelocity(2, self.model.acceleration_std)
        sensor = Cartesian(2, self.model.measurement_std)
        self.order = order
        self.solver = ScoreKalmanFilter(motion, sensor, order=order)
        self.quadratic = ScoreKalmanFilter(motion, sensor, order=2)
        self.safeguard = safeguard
        self.diagnostics = Diagnostics()

    def birth(self, scan, index):
        return Gaussian(scan.detections[index].initial_state(), scan.prior_covariance(index))

    def predict(self, state, transition, noise):
        # PointBP supplies the CV transition. The SKF uses the identical
        # model and acceleration noise with dt = F[position, velocity].
        solver = self.quadratic if isinstance(state, Gaussian) else self.solver
        return solver.predict(state, dt=transition[0, 2])

    def _correct(self, state, z, weight):
        stats = self.diagnostics
        stats.edges += 1
        stats.hit_weight += weight
        if self.order == 2 or isinstance(state, Gaussian):
            return self.quadratic.update(state, z)
        stats.higher_order += 1
        try:
            posterior = self.solver.update(state, z)
            consistent = valid_moments(posterior, self.order)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
            if isinstance(error, ValueError) and not str(error).startswith(
                (
                    "Rank-deficient Stein",
                    "Singular score",
                    "Covariance must",
                    "Expected all finite central moments",
                    "Expected a finite mean",
                )
            ):
                raise
            if not self.safeguard:
                raise
            stats.failed_solve += 1
        else:
            if consistent:
                return posterior
            if not self.safeguard:
                raise ValueError("Inconsistent posterior moments")
        stats.invalid += 1
        stats.invalid_weight += weight
        return self.quadratic.update(state.moments(), z)

    def alternatives(self, state, scan, gate):
        # A score does not supply normalized measurement evidence. Keeping the
        # existing innovation density isolates the change in state update.
        likelihood = gaussian_likelihood(gate.distance_sq, gate.covariance)

        def combine_hypotheses(miss, hits):
            states, weights = [state], [miss]
            for j, w in zip(gate.indices, hits, strict=True):
                if w > 0:
                    states.append(self._correct(state, scan.values[j], w))
                    weights.append(w)
            return mix(states, weights, self.order)

        return Alternatives(likelihood, combine_hypotheses)
