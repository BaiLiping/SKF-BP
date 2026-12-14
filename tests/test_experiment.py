import numpy as np
import pytest
from numpy.testing import assert_allclose

from skf_bp import Model
from skf_bp.experiment import FILTERS, identity, run_batch
from skf_bp.localization import localization
from skf_bp.report import profiles, read_trials, summarize
from skf_bp.scenario import parallel, passing


def test_centered_pass_and_paired_random_streams():
    a = passing(100, scans=41, speed=1)
    b = passing(100, scans=41, speed=0.4)
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        assert x.truth.shape == (2, 4)
        assert len(x.detections) == len(y.detections)
        if i:
            prev = a[i - 1].truth
            assert_allclose(x.truth[:, :2] - prev[:, :2], (prev[:, 2:] + x.truth[:, 2:]) / 2)
    assert_allclose(b[20].truth, [[150, 150, 0.4, 0], [150, 150, -0.4, 0]])
    assert a[20].detections == b[20].detections
    assert a[0].detections == passing(100, scans=41)[0].detections
    assert not passing(7, scans=3, model=Model(detection_probability=0, clutter_rate=1e-9))[
        0
    ].detections
    with pytest.raises(ValueError):
        passing(1, scans=10)


def test_identity_excludes_collocated_scans_and_counts_missing_evidence():
    rows = [dict(separation=12.0, id_a=1, id_b=2) for _ in range(31)]
    for i in range(10, 21):
        rows[i].update(id_a=2, id_b=1)
    assert identity(rows, "passing") == "kept"
    for r in rows[-10:]:
        r.update(id_a=2, id_b=1)
    assert identity(rows, "passing") == "swapped"
    for r in rows[-6:]:
        r.update(id_a=3, id_b=1)
    assert identity(rows, "passing") == "changed"
    rows[-1]["separation"] = 1.0
    assert identity(rows, "passing") == "unresolved"


def test_reproducible_paired_report(tmp_path):
    run_batch(tmp_path, [(100, 1.0, 31)], 1, scenario="passing")
    blocks = read_trials(tmp_path / "trials.csv")
    summary = summarize(blocks)
    curves = profiles(tmp_path / "scans.csv.gz", blocks)
    assert len(summary) == len(FILTERS)
    assert len(curves) == 31 * len(FILTERS)
    assert_allclose(summary[1]["crossing_delta"], 0.0, atol=1e-10)
    for row in summary:
        profile = [x["gospa"] for x in curves if x["filter"] == row["filter"]]
        assert_allclose(row["gospa"], np.mean(profile))
        assert_allclose(row["crossing"], np.mean(profile[10:21]))
    del blocks[1.0, "bp-skf3"][100]
    with pytest.raises(ValueError, match="Incomplete pairs"):
        summarize(blocks)


def test_parallel_truth_starts_alongside_and_stays_in_lane():
    frames = parallel(100)
    paths = np.array([f.truth for f in frames])
    assert_allclose(paths[0, :, :2], [[84, 149.5], [84, 150.5]])
    assert_allclose(paths[:, 1, 1] - paths[:, 0, 1], 1.0)
    assert_allclose(paths[:, 1, 0] - paths[:, 0, 0], 0.02 * np.arange(101), atol=1e-12)
    assert_allclose(np.diff(paths[:, :, :2], axis=0), paths[:-1, :, 2:])
    assert_allclose(paths[:, :, 3], 0)
    assert_allclose(paths[:, 0, 2], 1.3)
    assert_allclose(paths[:, 1, 2], 1.32)
    assert_allclose(np.linalg.norm(paths[-1, 1, :2] - paths[-1, 0, :2]), np.sqrt(5))
    assert frames[8].detections == parallel(100)[8].detections
    other = parallel(101)
    assert_allclose(paths, np.array([f.truth for f in other]))
    assert frames[8].detections != other[8].detections


def test_parallel_options_and_sensor_streams():
    a = parallel(7, scans=32, speed=1.1, speed_difference=0.08, spacing=1.4)
    b = passing(7, scans=33)
    assert_allclose(a[-1].truth[:, 2], [1.1, 1.18])
    assert_allclose(a[-1].truth[1, :2] - a[-1].truth[0, :2], [0.08 * 31, 1.4])
    assert [len(f.detections) for f in a] == [len(f.detections) for f in b[:-1]]
    for kwargs in (
        {"speed": 0},
        {"speed_difference": 0},
        {"spacing": -1},
        {"spacing": np.inf},
        {"scans": 1000},
        {"model": Model(dimensions=3)},
    ):
        with pytest.raises(ValueError):
            parallel(100, **kwargs)


def test_walk_id_voting_handles_close_proximity_and_missing_evidence():
    rows = [dict(separation=1.0, id_a=1, id_b=2) for _ in range(101)]
    assert identity(rows, "parallel") == "kept"
    for r in rows[-10:]:
        r.update(id_a=2, id_b=1)
    assert identity(rows, "parallel") == "swapped"
    for r in rows[5:10]:
        r["id_a"] = 0
    assert identity(rows, "parallel") == "unresolved"


def test_default_walk_report(tmp_path):
    run_batch(tmp_path, [(100, 1.3, 32)], 1)
    blocks = read_trials(tmp_path / "trials.csv")
    summary = summarize(blocks)
    curves = profiles(tmp_path / "scans.csv.gz", blocks)
    assert_allclose(summary[1]["walking_delta"], 0, atol=1e-10)
    frames, paired = localization(tmp_path / "scans.csv.gz")
    assert len(frames) == 32 * (len(FILTERS) - 1)
    assert_allclose(
        next(r["delta_mm"] for r in paired if r["filter"] == "bp-skf2"), 0, atol=1e-7
    )
    for result in paired:
        assert result["matches"] == sum(
            r["matches"] for r in frames if r["filter"] == result["filter"] and r["frame"] >= 5
        )

    for row in summary:
        assert row["scenario"] == "parallel" and "crossing" not in row
        path = [r for r in curves if r["filter"] == row["filter"]]
        assert_allclose(row["walking"], np.mean([r["gospa"] for r in path[5:]]))
        assert_allclose([r["separation"] for r in path], np.hypot(1.0, 0.02 * np.arange(32)))
        matched = [r for r in path[5:] if r["paired_scans"]]
        assert len(matched) == row["paired_scans"]
        assert_allclose(
            row["separation_mae"],
            np.mean([abs(r["mean_estimated_gap"] - r["separation"]) for r in matched]),
        )
