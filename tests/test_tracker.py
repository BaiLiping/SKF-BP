"""Independent checks for the state update and its interaction with BP."""

import numpy as np
import pytest
from bayesian_filter import Gaussian, ScoreMoments
from numpy.testing import assert_allclose

from skf_bp import BPEKF, BPSKF, Detection, Model
from skf_bp._bp.util.kinematics import Observations
from skf_bp.scenario import passing
from skf_bp.tracker import mix, valid_moments


def test_quadratic_sanity_control_agrees_with_ekf_through_crossing():
    baseline, control = BPEKF(), BPSKF(order=2)
    for f in passing(111, speed=0.4, scans=41):
        expected = baseline.step(f.detections)
        actual = control.step(f.detections)
        assert [x.track_id for x in expected] == [x.track_id for x in actual]
        for a, b in zip(expected, actual, strict=True):
            assert_allclose(a.mean, b.mean, rtol=0, atol=2e-10)
            assert_allclose(a.covariance, b.covariance, rtol=0, atol=2e-10)
            assert abs(a.weight - b.weight) < 2e-10
        assert_allclose(baseline.association.hit, control.association.hit, atol=2e-10)
    assert control.diagnostics.invalid == 0


@pytest.mark.parametrize("order", [3, 4])
def test_mixed_moments_include_spread_of_assignment_means(order):
    # Mixture of independent unit-variance Gaussians at opposite positions.
    left = Gaussian([148, 149, 0, 0], np.eye(4))
    right = Gaussian([152, 151, 0, 0], np.eye(4))
    s = mix([left, right], [0.5, 0.5], order)
    assert isinstance(s, ScoreMoments)
    assert_allclose(s.mean, [150, 150, 0, 0])
    assert_allclose(s.covariance[:2, :2], [[5, 2], [2, 2]])
    m = s.central_moments
    assert_allclose(m[(3, 0, 0, 0)], 0, atol=1e-12)
    assert_allclose(m[(4, 0, 0, 0)], 2**4 + 6 * 2**2 + 3)
    assert_allclose(m[(2, 2, 0, 0)], (2**2 + 1) * (1**2 + 1))
    if order == 4:
        assert_allclose(m[(6, 0, 0, 0)], 2**6 + 15 * 2**4 + 45 * 2**2 + 15)
    assert valid_moments(s, order)
    assert_allclose(left.mean, [148, 149, 0, 0])


def test_non_gaussian_association_and_missing_scans():
    model = Model(clutter_rate=1.0)
    solver = BPSKF(model, order=3)
    solver.step([])
    prior = Gaussian([0, 0, 0, 0], np.eye(4))
    scan = Observations([Detection(-1, 0), Detection(1, 0)], model, None)
    gate = scan.gate(prior.mean, prior.covariance)
    choices = solver.alternatives(prior, scan, gate)
    assert_allclose(choices.likelihood, np.full(2, np.exp(-0.25) / (4 * np.pi)))
    s = choices.combine(0.2, np.array([0.4, 0.4]))
    assert_allclose(s.mean, 0, atol=1e-15)
    assert_allclose(s.covariance[0, 0], 0.2 + 0.8 * (0.5 + 0.25))
    assert_allclose(
        s.central_moments[(4, 0, 0, 0)],
        0.2 * 3 + 0.8 * (0.5**4 + 6 * 0.5**2 * 0.5 + 3 * 0.5**2),
    )
    solver.step([Detection(0, 0, vx=2)])
    solver.step([Detection(2, 0)])
    state = solver.tracks[0].state
    assert isinstance(state, ScoreMoments)
    predicted = solver.solver.predict(state, dt=0.5)
    solver.step([], dt=0.5)
    assert solver.tracks[0].state.central_moments == predicted.central_moments
    assert_allclose(solver.tracks[0].state.mean, predicted.mean)


def test_higher_moments_actually_affect_next_update():
    solver = BPSKF(order=3, safeguard=False)
    s = mix(
        [Gaussian([-0.3, 0, 0, 0], np.eye(4) * 0.1), Gaussian([0.2, 0, 0, 0], np.eye(4) * 0.1)],
        [0.4, 0.6],
        3,
    )
    z = np.array([0.3, 0.0])
    posterior = solver._correct(s, z, 1)
    control = solver.quadratic.update(s.moments(), z)
    assert abs(posterior.mean[0] - control.mean[0]) > 1e-5
    assert solver.diagnostics.higher_order == 1
    assert solver.diagnostics.invalid == 0


def test_invalid_higher_moments_are_counted_and_strict_mode_raises(monkeypatch):
    s = mix([Gaussian([0, 0, 0, 0], np.eye(4))], [1], 3)
    moments = dict(s.central_moments)
    # This implies negative variance for the squared first coordinate.
    moments[(4, 0, 0, 0)] = 0.5
    impossible = ScoreMoments(s.mean, moments)
    assert not valid_moments(impossible, 3)
    solver = BPSKF(order=3)
    monkeypatch.setattr(solver.solver, "update", lambda state, measurement: impossible)
    z = np.array([1.0, 0.0])
    result = solver._correct(s, z, 0.75)
    assert_allclose(result.mean, [0.5, 0, 0, 0])
    assert solver.diagnostics.invalid == 1
    assert solver.diagnostics.invalid_weight == 0.75
    solver.safeguard = False
    with pytest.raises(ValueError, match="Inconsistent"):
        solver._correct(s, z, 1.0)


def test_reject_unsupported_models_and_orders():
    with pytest.raises(ValueError):
        BPSKF(order=5)
    with pytest.raises(ValueError):
        BPSKF(Model(dimensions=3))
    with pytest.raises(ValueError):
        BPSKF(Model(measurement_std=0))
