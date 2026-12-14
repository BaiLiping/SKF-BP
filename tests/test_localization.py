"""Paired localization uses one vote per matched true position."""

import csv
import gzip
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

from skf_bp.experiment import WARMUP
from skf_bp.localization import compare_pair


def test_common_matches_and_pooled_rmse():
    # Order is [trial, frame, walker, filter, coordinate].
    errors = np.full((2, 7, 2, 2, 2), np.nan)
    errors[0, 1, 0] = [[6, 8], [0, 2]]  # shown but excluded from the post-startup RMSE
    errors[0, 5, 0] = [[3, 4], [0, 2]]
    errors[0, 5, 1, 0] = [0, 7]  # EKF only
    errors[1, 5, 1, 1] = [6, 0]  # SKF only, different seed
    errors[1, 6, 0] = [[0, 0], [1, 1]]
    errors[1, 6, 1] = [[1, 0], [2, 1]]
    counts, rmse, stats = compare_pair(errors, draws=100)
    assert counts.tolist() == [0, 1, 0, 0, 0, 1, 2]
    assert np.isnan(rmse[0]).all()
    assert_allclose(rmse[1], [10, 2])
    assert_allclose(rmse[5], [5, 2])
    assert_allclose(rmse[6], np.sqrt([0.5, 3.5]))
    assert stats["matches"] == 3
    assert_allclose(stats["ekf_rmse_m"], np.sqrt(26 / 3))
    assert_allclose(stats["skf_rmse_m"], np.sqrt(11 / 3))
    assert_allclose(stats["ekf_x_m"], np.sqrt(10 / 3))
    assert_allclose(stats["skf_y_m"], np.sqrt(6 / 3))
    assert_allclose(stats["delta_mm"], 1000 * (np.sqrt(11 / 3) - np.sqrt(26 / 3)))
    assert stats["low_mm"] < 0 < stats["high_mm"]


def test_empty_overlap_does_not_count_as_zero_error():
    errors = np.full((2, 9, 2, 2, 2), np.nan)
    errors[:, :, 0, 0] = [0, 1]
    errors[:, :, 1, 1] = [0, 1]
    counts, rmse, stats = compare_pair(errors)
    assert not counts.any()
    assert np.isnan(rmse).all()
    assert stats["matches"] == 0
    assert stats["delta_mm"] is None


def test_localization_export_against_raw_residuals():
    # Recalculate the main result without the vectorized report implementation.
    root = Path(__file__).resolve().parents[1] / "experiment"
    estimates = {}
    with gzip.open(root / "scans.csv.gz", "rt") as stream:
        for record in csv.DictReader(stream):
            name = record["filter"]
            if name not in ("bp-ekf", "bp-skf4"):
                continue
            for walker in "ab":
                if int(record["id_" + walker]) == 0:
                    continue
                key = (record["seed"], int(record["scan"]), walker)
                squared = sum(
                    (float(record[k + walker]) - float(record["true_" + k + walker])) ** 2
                    for k in "xy"
                )
                estimates.setdefault(key, {})[name] = squared
    shared = [
        (t, e["bp-ekf"], e["bp-skf4"]) for (_, t, _), e in estimates.items() if len(e) == 2
    ]
    with (root / "localization.csv").open() as stream:
        exported = [r for r in csv.DictReader(stream) if r["filter"] == "bp-skf4"]
    assert len(exported) == 101
    for i, r in enumerate(exported):
        values = [(a, b) for t, a, b in shared if t == i]
        assert int(r["frame"]) == i
        assert int(r["matches"]) == len(values)
        if values:
            a, b = np.sqrt(np.mean(values, axis=0))
            assert_allclose([float(r["ekf_rmse_m"]), float(r["skf_rmse_m"])], [a, b])
            assert_allclose(float(r["delta_mm"]), 1000 * (b - a), atol=1e-10)
        else:
            assert r["ekf_rmse_m"] == r["skf_rmse_m"] == r["delta_mm"] == ""
    with (root / "localization_summary.csv").open() as stream:
        pooled = next(r for r in csv.DictReader(stream) if r["filter"] == "bp-skf4")
    after = [(a, b) for t, a, b in shared if t >= WARMUP]
    assert len(after) == int(pooled["matches"])
    assert_allclose(
        [float(pooled["ekf_rmse_m"]), float(pooled["skf_rmse_m"])],
        np.sqrt(np.mean(after, axis=0)),
    )


def test_all_method_comparison_matches_raw_positions():
    from skf_bp.experiment import FILTERS
    from skf_bp.localization import shared_localization

    folder = Path(__file__).resolve().parents[1] / "experiment"
    scans = folder / "scans.csv.gz"
    errors = {}
    with gzip.open(scans, "rt") as stream:
        for record in csv.DictReader(stream):
            for walker in "ab":
                if int(record["id_" + walker]) > 0:
                    key = record["seed"], int(record["scan"]), walker
                    errors.setdefault(key, {})[record["filter"]] = sum(
                        (float(record[a + walker]) - float(record["true_" + a + walker])) ** 2
                        for a in "xy"
                    )
    common = [(k, v) for (_, k, _), v in errors.items() if set(v) == set(FILTERS)]
    frames, summary = shared_localization(scans)
    assert len(frames) == 101
    for row in frames:
        samples = [v for t, v in common if t == row["frame"]]
        assert row["matches"] == len(samples)
        for name in FILTERS:
            if samples:
                assert_allclose(
                    row[name + "_rmse_m"], np.sqrt(np.mean([v[name] for v in samples]))
                )
            else:
                assert row[name + "_rmse_m"] is None
    after = [v for t, v in common if t >= WARMUP]
    assert len(after) > 0
    pf_rmse = np.sqrt(np.mean([v["bp-pf"] for v in after]))
    for r in summary:
        assert r["matches"] == len(after)
        rmse = np.sqrt(np.mean([v[r["filter"]] for v in after]))
        assert_allclose(r["rmse_m"], rmse)
        assert_allclose(r["pf_minus_method_mm"], 1000 * (pf_rmse - rmse), atol=1e-10)
