"""Paired, shuffled measurements for two targets passing in opposite directions."""

from dataclasses import dataclass

import numpy as np

from ._bp.model import Detection, Model


@dataclass(frozen=True)
class Frame:
    truth: np.ndarray
    detections: tuple[Detection, ...]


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
    motion, detection, noise, clutter, shuffle = (
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(5)
    )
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
    frames = []
    for truth in paths:
        detected = detection.random(2) < model.detection_probability
        observed = truth[:, :2] + noise.normal(0, model.measurement_std, (2, 2))
        false = clutter.uniform(0, 2 * center, (clutter.poisson(model.clutter_rate), 2))
        z = shuffle.permutation(np.vstack((observed[detected], false)))
        frames.append(Frame(truth, tuple(Detection(*v) for v in z)))
    return frames
