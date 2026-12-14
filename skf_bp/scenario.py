"""Paired, shuffled measurements for the parallel walk and head-on pass."""

from dataclasses import dataclass

import numpy as np

from ._bp.model import Detection, Model

WALK_SPEED = 1.30
SPEED_DIFFERENCE = 0.02
SPACING = 1.0


@dataclass(frozen=True)
class Frame:
    truth: np.ndarray
    detections: tuple[Detection, ...]


def walk_geometry(model, speed, speed_difference, spacing, scans):
    """Check that the two lanes and the full walk fit inside the sensing area."""
    if model.dimensions != 2 or not isinstance(scans, (int, np.integer)) or scans < 2:
        raise ValueError("Expected 2D and at least two scans")
    if not all(0 < x < np.inf for x in (speed, speed_difference, spacing)):
        raise ValueError(
            "Speed, speed difference and lateral spacing must be positive and finite"
        )
    speeds = np.array([speed, speed + speed_difference])
    center = model.area**0.5 / 2
    # Keep both paths in the sensor square and align their initial x coordinates.
    x0 = center - speeds[1] * (scans - 1) / 2
    if x0 < 0 or spacing > 2 * center:
        raise ValueError("The walk must fit within the observation square")
    return x0, speeds, center


def parallel(
    seed,
    *,
    speed=WALK_SPEED,
    speed_difference=SPEED_DIFFERENCE,
    spacing=SPACING,
    scans=101,
    model=None,
):
    """B starts beside A and walks speed_difference metres per second faster."""
    model = Model() if model is None else model
    x0, speeds, center = walk_geometry(model, speed, speed_difference, spacing, scans)
    paths = np.zeros((scans, 2, 4))
    paths[:, :, 0] = x0 + np.arange(scans)[:, None] * speeds
    paths[:, :, 1] = center + np.array([-spacing, spacing]) / 2
    paths[:, :, 2] = speeds
    return _observe(paths, seed, model)


def passing(seed, *, speed=1.0, scans=101, model=None):
    """Anchor a head-on encounter at the middle scan, as in BP_Filters."""
    model = Model() if model is None else model
    if (
        not np.isfinite(speed)
        or speed <= 0
        or scans < 3
        or scans % 2 != 1
        or model.dimensions != 2
    ):
        raise ValueError("Expected positive speed, an odd scan count >= 3, and two dimensions")
    motion = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    center = model.area**0.5 / 2
    mid = scans // 2
    paths = np.empty((scans, 2, 4))
    paths[mid] = [[center, center, speed, 0], [center, center, -speed, 0]]
    for dt in (-1, 1):
        for k in range(1, mid + 1):
            t = mid + dt * k
            prev = paths[t - dt]
            velocity = prev[:, 2:] + dt * motion.normal(0, model.acceleration_std, (2, 2))
            paths[t, :, :2] = prev[:, :2] + dt * (prev[:, 2:] + velocity) / 2
            paths[t, :, 2:] = velocity
    return _observe(paths, seed, model)


def _observe(paths, seed, model):
    # Reserve stream 0 for motion. Both scenarios share the four sensing streams.
    detection, noise, clutter, shuffle = (
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(5)[1:]
    )
    center = model.area**0.5 / 2
    frames = []
    for truth in paths:
        detected = detection.random(2) < model.detection_probability
        observed = truth[:, :2] + noise.normal(0, model.measurement_std, (2, 2))
        false = clutter.uniform(0, 2 * center, (clutter.poisson(model.clutter_rate), 2))
        z = shuffle.permutation(np.vstack((observed[detected], false)))
        frames.append(Frame(truth, tuple(Detection(*v) for v in z)))
    return frames
