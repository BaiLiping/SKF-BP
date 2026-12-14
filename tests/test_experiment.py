import numpy as np
import pytest
from numpy.testing import assert_allclose

from skf_bp import Model
from skf_bp.experiment import FILTERS, identity, run_batch
from skf_bp.report import profiles, read_trials, summarize
from skf_bp.scenario import passing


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
    assert identity(rows) == "kept"
    for r in rows[-10:]:
        r.update(id_a=2, id_b=1)
    assert identity(rows) == "swapped"
    for r in rows[-6:]:
        r.update(id_a=3, id_b=1)
    assert identity(rows) == "changed"
    rows[-1]["separation"] = 1.0
    assert identity(rows) == "unresolved"


def test_reproducible_paired_report(tmp_path):
    run_batch(tmp_path, [(100, 1.0, 31)], 1)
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
