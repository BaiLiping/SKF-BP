"""Paired inference and export for the two-target experiment."""

import argparse
import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .experiment import FILTERS, HALF_WINDOW

LABELS = ("kept", "swapped", "changed", "unresolved")


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_trials(path):
    blocks = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream):
            key = float(record["speed"]), record["filter"]
            seed = int(record["seed"])
            if seed in blocks[key] or record["identity"] not in LABELS:
                raise ValueError(f"Duplicate or invalid trial {key} {seed}")
            blocks[key][seed] = record
    if not blocks:
        raise ValueError("No trials found")
    return blocks


def summarize(blocks):
    out = []
    for speed in sorted({s for s, _ in blocks}, reverse=True):
        seeds = sorted(blocks[speed, "bp-ekf"])
        # The independent units are trials. All methods use the same resampled
        # seeds within a speed. Never bootstrap correlated scans as iid.
        rng = np.random.default_rng(20261214)
        indices = rng.integers(len(seeds), size=(10000, len(seeds)))
        baseline = [blocks[speed, "bp-ekf"][seed] for seed in seeds]
        for name in FILTERS:
            if sorted(blocks[speed, name]) != seeds:
                raise ValueError(f"Incomplete pairs for {speed} m/s, {name}")
            data = [blocks[speed, name][s] for s in seeds]
            row = dict(speed=speed, filter=name, trials=len(seeds))

            def total(key, data=data):
                return sum(float(r[key] or 0) for r in data)

            for key in ["gospa", "crossing"]:
                base = np.array([float(r[key]) for r in baseline])
                scores = np.array([float(r[key]) for r in data])
                diff = scores - base
                if not np.all(np.isfinite(diff)):
                    raise ValueError("Nonfinite scores")
                row[key] = scores.mean()
                row[key + "_delta"] = diff.mean()
                low, high = np.quantile(diff[indices].mean(axis=1), [0.025, 0.975])
                row[key + "_low"] = low
                row[key + "_high"] = high
            counts = Counter(r["identity"] for r in data)
            row.update({key: counts[key] for key in LABELS})
            row["id_differences"] = sum(
                r["identity"] != b["identity"] for r, b in zip(data, baseline, strict=True)
            )
            row["matched_rmse"] = (
                np.sqrt(total("loc_sq") / total("matches")) if total("matches") else None
            )
            for key in [
                "misses",
                "false",
                "capped",
                "edges",
                "higher_order",
                "invalid",
                "failed_solve",
            ]:
                row[key] = int(total(key))
            row["trials_with_fallback"] = sum(int(r["invalid"] or 0) > 0 for r in data)
            row["fallback_fraction"] = (
                total("invalid") / total("higher_order") if total("higher_order") else None
            )
            row["fallback_mass_fraction"] = (
                total("invalid_weight") / total("hit_weight") if total("hit_weight") else None
            )
            row["cpu_ms"] = total("cpu_ms") / len(data)
            out.append(row)
    return out


def profiles(path, blocks):
    """Audit the scan records, and return mean GOSPA curves and paired differences."""
    curves = defaultdict(list)
    reference = {}
    max_control_error = 0.0
    seen = set()
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream):
            speed, name, seed, k = (
                float(record["speed"]),
                record["filter"],
                int(record["seed"]),
                int(record["scan"]),
            )
            if seed not in blocks[speed, name]:
                raise ValueError("Mismatched scan and trial files")
            tag = (speed, name, seed, k)
            if tag in seen:
                raise ValueError("Duplicate scan")
            seen.add(tag)
            score = float(record["gospa"])
            cost = float(record["loc_sq"]) + 50 * (int(record["misses"]) + int(record["false"]))
            if not np.isclose(score**2, cost):
                raise ValueError("GOSPA decomposition mismatch")
            key = (speed, seed, k)
            if name == "bp-ekf":
                reference[key] = score
            base = reference[key]
            if name == "bp-skf2":
                max_control_error = max(max_control_error, abs(score - base))
            curves[speed, name, k].append((score, score - base, int(record["fallbacks"])))
    if not curves:
        raise ValueError("No scan scores")
    out = []
    for (speed, name, k), values in sorted(curves.items()):
        if len(values) != len(blocks[speed, name]):
            raise ValueError("Incomplete scan results")
        y, d, f = np.array(values).T
        out.append(
            dict(
                speed=speed,
                filter=name,
                scan=k,
                gospa=y.mean(),
                delta=d.mean(),
                fallbacks=int(f.sum()),
                scans_with_fallback=int(np.count_nonzero(f)),
            )
        )
    for (speed, name), trials in blocks.items():
        by_time = [row for row in out if row["speed"] == speed and row["filter"] == name]
        mid = len(by_time) // 2
        if [r["scan"] for r in by_time] != list(range(len(by_time))):
            raise ValueError("Missing or unordered scans")
        for key, group in [
            ("gospa", by_time),
            ("crossing", by_time[mid - HALF_WINDOW : mid + HALF_WINDOW + 1]),
        ]:
            from_scans = np.mean([row["gospa"] for row in group])
            from_trials = np.mean([float(r[key]) for r in trials.values()])
            if not np.isclose(from_scans, from_trials, rtol=0, atol=1e-10):
                raise ValueError(f"Inconsistent {key} summary")
        if sum(r["fallbacks"] for r in by_time) != sum(
            int(r["invalid"] or 0) for r in trials.values()
        ):
            raise ValueError("Inconsistent fallback counts")
    print(f"Largest single-scan absolute order-2 GOSPA difference {max_control_error:.3g} m")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path("results"))
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    blocks = read_trials(args.folder / "trials.csv")
    summary = summarize(blocks)
    curves = profiles(args.folder / "scans.csv.gz", blocks)
    write_table(args.folder / "summary.csv", summary)
    write_table(args.folder / "profile.csv", curves)
    print(
        f"Speed  Method    Mean GOSPA   ±{HALF_WINDOW} scans    Paired crossing difference [95% CI]   IDs kept/swapped/changed/unclear"
    )
    for s in summary:
        counts = "/".join(str(s[k]) for k in LABELS)
        print(
            f"{s['speed']:4.1f}   {s['filter']:<9} {s['gospa']:8.4f} m   {s['crossing']:8.4f} m    "
            f"{s['crossing_delta']:+.4f} [{s['crossing_low']:+.4f}, {s['crossing_high']:+.4f}] m       {counts}"
        )
    if args.plot:
        from .plot import comparison, encounter

        comparison(summary, args.folder / "comparison.png")
        encounter(blocks, args.folder / "scans.csv.gz", args.folder / "encounter.png")


if __name__ == "__main__":
    main()
