"""Paired Monte Carlo on the same unordered detections, including missed scans."""

import argparse
import csv
import gzip
import io
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import process_time

import numpy as np
from bayesian_filter.metrics import calculate_gospa

from ._bp.filters.bp_ekf import BPEKF
from ._bp.filters.bp_pf import BPPF
from ._bp.model import Model
from .scenario import SPACING, SPEED_DIFFERENCE, WALK_SPEED, parallel, passing, walk_geometry
from .tracker import BPSKF

SKF_FILTERS = ("bp-skf2", "bp-skf3", "bp-skf4")
FILTERS = ("bp-ekf", *SKF_FILTERS, "bp-pf")
DEFAULT_PARTICLES = 1024
HALF_WINDOW = 5
WARMUP = 5


def consensus(rows, *, min_separation=3.0):
    """Require the same ordered pair on at least 6 of 10 eligible scans."""
    votes = Counter(
        (r["id_a"], r["id_b"])
        for r in rows
        if r["separation"] >= min_separation and r["id_a"] and r["id_b"]
    )
    if votes:
        pair, count = votes.most_common(1)[0]
        if count >= 6:
            return pair
    return None


def identity(rows, scenario="parallel"):
    """Compare dominant ordered ID pairs in two disjoint ten-scan windows."""
    if scenario == "parallel":
        # At the default speeds the walkers never reach the pass's 3 m threshold.
        before = consensus(rows[WARMUP : WARMUP + 10], min_separation=0.0)
        after = consensus(rows[-10:], min_separation=0.0)
    elif scenario == "passing":
        mid = len(rows) // 2
        before = consensus(rows[mid - 15 : mid - 5])
        after = consensus(rows[mid + 6 : mid + 16])
    else:
        raise ValueError(f"Unknown scenario {scenario}")
    if before is None or after is None:
        return "unresolved"
    if before == after:
        return "kept"
    if before == after[::-1]:
        return "swapped"
    return "changed"


def run_filter(name, frames, *, scenario="parallel", seed=0, particles=DEFAULT_PARTICLES):
    if name not in FILTERS:
        raise ValueError(f"Unknown tracker {name}")
    if name == "bp-pf":
        tracker = BPPF(num_particles=particles, seed=seed)
    elif name == "bp-ekf":
        tracker = BPEKF()
    else:
        tracker = BPSKF(order=int(name[-1]))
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
        if scenario == "parallel":
            row["estimated_separation"] = (
                np.linalg.norm(matched[0].mean[:2] - matched[1].mean[:2])
                if len(matched) == 2
                else np.nan
            )
        rows.append(row)
    mid = len(rows) // 2
    window = (
        rows[mid - HALF_WINDOW : mid + HALF_WINDOW + 1]
        if scenario == "passing"
        else rows[WARMUP:]
    )
    matches = sum(2 - r["misses"] for r in rows)
    stats = dict(
        gospa=np.mean([r["gospa"] for r in rows]),
        identity=identity(rows, scenario),
        matches=matches,
        loc_sq=sum(r["loc_sq"] for r in rows),
        misses=sum(r["misses"] for r in rows),
        false=sum(r["false"] for r in rows),
        capped=sum(r["capped"] for r in rows),
        cpu_ms=1000 * elapsed / len(rows),
    )
    stats["crossing" if scenario == "passing" else "walking"] = np.mean(
        [r["gospa"] for r in window]
    )
    if scenario == "parallel":
        pairs = [r for r in window if np.isfinite(r["estimated_separation"])]
        stats["paired_scans"] = len(pairs)
        stats["separation_error_sum"] = sum(
            abs(r["estimated_separation"] - r["separation"]) for r in pairs
        )
        stats["estimated_sum"] = sum(r["estimated_separation"] for r in pairs)
        stats["true_sum"] = sum(r["separation"] for r in pairs)
    return stats | (asdict(tracker.diagnostics) if isinstance(tracker, BPSKF) else {}), rows


def run_trial(
    task,
    *,
    scenario="parallel",
    speed_difference=SPEED_DIFFERENCE,
    spacing=SPACING,
    particles=DEFAULT_PARTICLES,
):
    seed, speed, scans = task
    metadata = dict(scenario=scenario, seed=seed, speed=speed)
    if scenario == "parallel":
        frames = parallel(
            seed, speed=speed, scans=scans, speed_difference=speed_difference, spacing=spacing
        )
        metadata.update(speed_difference=speed_difference, spacing=spacing)
    elif scenario == "passing":
        frames = passing(seed, speed=speed, scans=scans)
    else:
        raise ValueError(f"Unknown scenario {scenario}")
    trials, full = [], []
    for name in FILTERS:
        case = dict(
            **metadata, filter=name, num_particles=particles if name == "bp-pf" else None
        )
        stats, rows = run_filter(
            name, frames, scenario=scenario, seed=seed, particles=particles
        )
        trials.append(case | stats)
        full.extend(case | r for r in rows)
    return trials, full


def run_batch(
    output,
    tasks,
    workers,
    *,
    scenario="parallel",
    speed_difference=SPEED_DIFFERENCE,
    spacing=SPACING,
    particles=DEFAULT_PARTICLES,
):
    """Store all scores, including difficult seeds. Abort on unhandled errors."""
    run = partial(
        run_trial,
        scenario=scenario,
        speed_difference=speed_difference,
        spacing=spacing,
        particles=particles,
    )
    output.mkdir(exist_ok=True, parents=True)
    with (
        ProcessPoolExecutor(max_workers=workers) as pool,
        (output / "trials.csv").open("w", newline="", encoding="utf-8") as trials,
        gzip.GzipFile(output / "scans.csv.gz", "wb", mtime=0) as compressed,
        io.TextIOWrapper(compressed, encoding="utf-8", newline="") as scans,
    ):
        for i, (summary, data) in enumerate(pool.map(run, tasks), 1):
            if i == 1:
                fields = dict.fromkeys(field for row in summary for field in row)
                a = csv.DictWriter(trials, fieldnames=fields, lineterminator="\n")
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
    parser.add_argument(
        "--particles",
        type=int,
        default=DEFAULT_PARTICLES,
        help="BP-PF particles per track (default 1024)",
    )
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--scenario", choices=["parallel", "passing"], default="parallel")
    parser.add_argument(
        "--speed",
        nargs="+",
        type=float,
        help="A's speed for parallel walks or each target's speed for head-on passes (m/s)",
    )
    parser.add_argument(
        "--speed-difference",
        type=float,
        default=SPEED_DIFFERENCE,
        help="B's speed advantage (m/s)",
    )
    parser.add_argument("--spacing", type=float, default=SPACING, help="Lateral separation (m)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--scans", type=int, default=101)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.particles < 2:
        parser.error("--particles must be at least 2")
    args.speed = args.speed or ([WALK_SPEED] if args.scenario == "parallel" else [1.0, 0.4])
    if (
        args.trials < 1
        or args.workers < 1
        or args.scans < 31
        or (args.scenario == "passing" and args.scans % 2 != 1)
        or args.seed < 0
    ):
        parser.error("Use positive counts, a nonnegative seed and >=31 scans (odd for passing)")
    if len(set(args.speed)) != len(args.speed) or not all(0 < s < np.inf for s in args.speed):
        parser.error("Use distinct, positive, finite encounter speeds")
    tasks = [
        (seed, speed, args.scans)
        for seed in range(args.seed, args.seed + args.trials)
        for speed in args.speed
    ]
    if args.scenario == "parallel":
        for speed in args.speed:
            try:
                walk_geometry(Model(), speed, args.speed_difference, args.spacing, args.scans)
            except ValueError as exc:
                parser.error(str(exc))
    run_batch(
        args.output,
        tasks,
        args.workers,
        scenario=args.scenario,
        speed_difference=args.speed_difference,
        spacing=args.spacing,
        particles=args.particles,
    )


if __name__ == "__main__":
    main()
