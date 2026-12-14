"""Paired Monte Carlo on the same unordered detections, including missed scans."""

import argparse
import csv
import gzip
import io
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import process_time

import numpy as np
from bayesian_filter.metrics import calculate_gospa

from ._bp.filters.bp_ekf import BPEKF
from .scenario import passing
from .tracker import BPSKF

FILTERS = ("bp-ekf", "bp-skf2", "bp-skf3", "bp-skf4")
HALF_WINDOW = 5


def consensus(rows):
    """Require the same ordered pair in at least 6 of 10 well-separated scans."""
    votes = Counter(
        (r["id_a"], r["id_b"])
        for r in rows
        if r["separation"] >= 3.0 and r["id_a"] and r["id_b"]
    )
    if votes:
        pair, count = votes.most_common(1)[0]
        if count >= 6:
            return pair
    return None


def identity(rows):
    """Test persistent swaps away from the geometrically ambiguous crossing."""
    mid = len(rows) // 2
    before = consensus(rows[mid - 15 : mid - 5])
    after = consensus(rows[mid + 6 : mid + 16])
    if before is None or after is None:
        return "unresolved"
    if before == after:
        return "kept"
    if before == after[::-1]:
        return "swapped"
    return "changed"


def run_filter(name, frames):
    if name not in FILTERS:
        raise ValueError(f"Unknown tracker {name}")
    tracker = BPEKF() if name == "bp-ekf" else BPSKF(order=int(name[-1]))
    rows = []
    elapsed = 0.0
    last_invalid = 0
    for scan, frame in enumerate(frames):
        start = process_time()
        out = tracker.step(frame.detections)
        elapsed += process_time() - start
        score = calculate_gospa(frame.truth, [o.mean for o in out])
        position = frame.truth[:, :2]
        matched = {i: out[k] for i, k in score.assignment.items()}
        current = tracker.diagnostics.invalid if isinstance(tracker, BPSKF) else 0
        row = dict(
            scan=scan,
            gospa=score.distance,
            loc_sq=score.localization,
            misses=2 - len(matched),
            false=len(out) - len(matched),
            separation=np.linalg.norm(position[0] - position[1]),
            capped=int(not tracker.converged),
            fallbacks=current - last_invalid,
        )
        last_invalid = current
        for i, k in enumerate(("a", "b")):
            row["id_" + k] = matched[i].track_id if i in matched else 0
            for j, axis in enumerate(("x", "y")):
                row["true_" + axis + k] = position[i, j]
                row[axis + k] = matched[i].mean[j] if i in matched else np.nan
        rows.append(row)
    mid = len(rows) // 2
    window = rows[mid - HALF_WINDOW : mid + HALF_WINDOW + 1]
    matches = sum(2 - r["misses"] for r in rows)
    stats = dict(
        gospa=np.mean([r["gospa"] for r in rows]),
        crossing=np.mean([r["gospa"] for r in window]),
        identity=identity(rows),
        matches=matches,
        loc_sq=sum(r["loc_sq"] for r in rows),
        misses=sum(r["misses"] for r in rows),
        false=sum(r["false"] for r in rows),
        capped=sum(r["capped"] for r in rows),
        cpu_ms=1000 * elapsed / len(rows),
    )
    return stats | (asdict(tracker.diagnostics) if isinstance(tracker, BPSKF) else {}), rows


def run_trial(task):
    seed, speed, scans = task
    frames = passing(seed, speed=speed, scans=scans)
    trials, full = [], []
    for name in FILTERS:
        case = dict(seed=seed, speed=speed, filter=name)
        stats, rows = run_filter(name, frames)
        trials.append(case | stats)
        full.extend(case | r for r in rows)
    return trials, full


def run_batch(output, tasks, workers):
    """Store all scores, including difficult seeds. Abort on unhandled errors."""
    output.mkdir(exist_ok=True, parents=True)
    with (
        ProcessPoolExecutor(max_workers=workers) as pool,
        (output / "trials.csv").open("w", newline="", encoding="utf-8") as trials,
        gzip.GzipFile(output / "scans.csv.gz", "wb", mtime=0) as compressed,
        io.TextIOWrapper(compressed, encoding="utf-8", newline="") as scans,
    ):
        for i, (summary, data) in enumerate(pool.map(run_trial, tasks), 1):
            if i == 1:
                a = csv.DictWriter(trials, fieldnames=summary[-1].keys(), lineterminator="\n")
                b = csv.DictWriter(scans, fieldnames=data[0].keys())
                a.writeheader()
                b.writeheader()
            a.writerows(summary)
            b.writerows(data)
            trials.flush()
            if i == 1 or i % 10 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} paired sequences complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--speed", nargs="+", type=float, default=[1.0, 0.4])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--scans", type=int, default=101)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if (
        args.trials < 1
        or args.workers < 1
        or args.scans < 31
        or args.scans % 2 != 1
        or args.seed < 0
    ):
        parser.error("Use positive counts, a nonnegative seed and an odd scan count >=31")
    if len(set(args.speed)) != len(args.speed) or not all(0 < s < np.inf for s in args.speed):
        parser.error("Use distinct, positive, finite encounter speeds")
    tasks = [
        (seed, speed, args.scans)
        for seed in range(args.seed, args.seed + args.trials)
        for speed in args.speed
    ]
    run_batch(args.output, tasks, args.workers)


if __name__ == "__main__":
    main()
