"""Paired localization of the same walkers from the saved frame assignments."""

import csv
import gzip

import numpy as np

from .experiment import FILTERS, WARMUP


def _read_errors(path):
    """Key each position residual by speed, seed, frame and true walker."""
    groups = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream):
            key = float(record["speed"]), int(record["seed"]), int(record["scan"])
            name = record["filter"]
            group = groups.setdefault(key, {})
            if name in group:
                raise ValueError(f"Duplicate localization record for {key} {name}")
            truth = tuple(float(record["true_" + col]) for col in ("xa", "ya", "xb", "yb"))
            if group.setdefault("truth", truth) != truth:
                raise ValueError(f"Truth differs between filters at {key}")
            error = []
            for i, walker in enumerate("ab"):
                dx = float(record["x" + walker]) - truth[2 * i]
                dy = float(record["y" + walker]) - truth[2 * i + 1]
                if int(record["id_" + walker]) == 0:
                    if not (np.isnan(dx) and np.isnan(dy)):
                        raise ValueError("An unmatched walker must have missing coordinates")
                elif not (np.isfinite(dx) and np.isfinite(dy)):
                    raise ValueError("A matched walker must have two finite coordinates")
                error.append((dx, dy))
            group[name] = error
    return groups


def _rmse(total, counts):
    """Divide summed squared distances by match counts, leaving empty frames undefined."""
    return np.sqrt(np.divide(total, counts, out=np.full_like(total, np.nan), where=counts > 0))


def compare_pair(errors, *, draws=10000):
    """Summarize [seed, frame, walker, method, xy] errors for one pair of filters."""
    errors = np.asarray(errors, dtype=float)
    matched = np.isfinite(errors).all(axis=(-1, -2))
    squared = np.where(matched[..., None, None], errors**2, 0.0)
    counts = matched.sum(axis=(0, 2))
    per_frame = _rmse(squared.sum(axis=(0, 2, 4)), counts[:, None])

    # Sum within a seed first. Resample entire paired sequences, including
    # their different numbers of matches, then recompute both pooled RMSEs.
    window = slice(WARMUP, None)
    by_seed = squared[:, window].sum(axis=(1, 2))
    n = matched[:, window].sum(axis=(1, 2))
    summary = dict(matches=int(n.sum()))
    if n.sum():
        rmse = _rmse(by_seed.sum(axis=(0, 2)), n.sum())
        axis_errors = np.sqrt(by_seed.sum(axis=0) / n.sum())
        idx = np.random.default_rng(20261214).integers(len(n), size=(draws, len(n)))
        boot = _rmse(by_seed.sum(axis=-1)[idx].sum(axis=1), n[idx].sum(axis=1)[:, None])
        low, high = np.nanquantile(1000 * (boot[:, 1] - boot[:, 0]), [0.025, 0.975])
        values = (*rmse, 1000 * (rmse[1] - rmse[0]), low, high, *axis_errors.ravel())
    else:
        values = (None,) * 9
    fields = (
        "ekf_rmse_m",
        "skf_rmse_m",
        "delta_mm",
        "low_mm",
        "high_mm",
        "ekf_x_m",
        "ekf_y_m",
        "skf_x_m",
        "skf_y_m",
    )
    summary.update(zip(fields, values, strict=True))
    return counts, per_frame, summary


def localization(path):
    """Compare each SKF order with BP-EKF using their pairwise common support."""
    groups = _read_errors(path)
    frames, summary = [], []
    for speed in sorted({s for s, _, _ in groups}):
        seeds = sorted({seed for s, seed, _ in groups if s == speed})
        length = 1 + max(t for s, _, t in groups if s == speed)
        grid = [groups[speed, seed, t] for seed in seeds for t in range(length)]
        for name in reversed(FILTERS[1:]):
            errors = (
                np.array([[g["bp-ekf"], g[name]] for g in grid])
                .reshape(len(seeds), length, 2, 2, 2)
                .swapaxes(2, 3)
            )
            counts, rmse, stats = compare_pair(errors)
            summary.append(dict(speed=speed, filter=name, trials=len(seeds), **stats))
            for t, (ekf, skf) in enumerate(rmse):
                frames.append(
                    dict(
                        speed=speed,
                        filter=name,
                        frame=t,
                        matches=int(counts[t]),
                        ekf_rmse_m=ekf if counts[t] else None,
                        skf_rmse_m=skf if counts[t] else None,
                        delta_mm=1000 * (skf - ekf) if counts[t] else None,
                    )
                )
    return frames, summary
