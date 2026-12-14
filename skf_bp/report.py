"""Paired inference and export for the two-target experiment."""

import argparse
import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .experiment import FILTERS, HALF_WINDOW, SKF_FILTERS, WARMUP
from .localization import localization, shared_localization

LABELS = ("kept", "swapped", "changed", "unresolved")


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def scenario_info(record):
    # The original passing CSV predates the scenario column.
    kind = record.get("scenario", "passing")
    if kind == "passing":
        return {"scenario": kind}
    if kind != "parallel":
        raise ValueError(f"Unknown scenario {kind}")
    return dict(
        scenario=kind,
        speed_difference=float(record["speed_difference"]),
        spacing=float(record["spacing"]),
    )


def read_trials(path):
    blocks = defaultdict(dict)
    settings = None
    with path.open(encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream):
            info = scenario_info(record)
            if settings is not None and settings != info:
                raise ValueError("Mixed scenario settings in trial file")
            settings = info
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
        if not seeds:
            raise ValueError(f"Missing BP-EKF baseline for {speed} m/s")
        # The independent units are trials. All methods use the same resampled
        # seeds within a speed. Never bootstrap correlated scans as iid.
        rng = np.random.default_rng(20261214)
        indices = rng.integers(len(seeds), size=(10000, len(seeds)))
        baseline = [blocks[speed, "bp-ekf"][seed] for seed in seeds]
        # Archived trials predate the particle backend and its count column.
        has_pf = "num_particles" in baseline[0]
        names = FILTERS if has_pf else ("bp-ekf", *SKF_FILTERS)
        for name in names:
            if sorted(blocks[speed, name]) != seeds:
                raise ValueError(f"Incomplete pairs for {speed} m/s, {name}")
        if has_pf:
            pf = [blocks[speed, "bp-pf"][seed] for seed in seeds]
            budgets = {int(r["num_particles"]) for r in pf}
            if len(budgets) != 1 or min(budgets) < 2:
                raise ValueError("Inconsistent particle counts")
            pf_scores = (
                np.array([float(r["walking"]) for r in pf]) if "walking" in pf[0] else None
            )
        for name in names:
            data = [blocks[speed, name][s] for s in seeds]
            info = scenario_info(data[0])
            walking = info["scenario"] == "parallel"
            row = dict(**info, speed=speed, filter=name, trials=len(seeds))

            if has_pf:
                row["num_particles"] = data[0]["num_particles"] or None

            def total(key, data=data):
                return sum(float(r[key] or 0) for r in data)

            if walking:
                pairs = int(total("paired_scans"))
                row["paired_scans"] = pairs
                for field, column in [
                    ("separation_mae", "separation_error_sum"),
                    ("mean_estimated_gap", "estimated_sum"),
                    ("mean_true_gap", "true_sum"),
                ]:
                    row[field] = total(column) / pairs if pairs else None
            for key in ["gospa", "walking" if walking else "crossing"]:
                base = np.array([float(r[key]) for r in baseline])
                scores = np.array([float(r[key]) for r in data])
                diff = scores - base
                if not np.all(np.isfinite(diff)):
                    raise ValueError("Nonfinite scores")
                row[key] = scores.mean()
                row[key + "_delta"] = diff.mean()
                if walking and key == "walking":
                    row["walking_median_delta"] = float(np.median(diff))
                    row["walking_wins"] = int(np.sum(diff < -1e-10))
                    if has_pf:
                        versus_pf = pf_scores - scores
                        row["walking_pf_minus_method"] = versus_pf.mean()
                        (
                            row["walking_pf_minus_method_low"],
                            row["walking_pf_minus_method_high"],
                        ) = np.quantile(versus_pf[indices].mean(axis=1), [0.025, 0.975])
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
    first_group = next(iter(blocks.values()))
    info = scenario_info(next(iter(first_group.values())))
    walking = info["scenario"] == "parallel"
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
            if scenario_info(record) != info or seed not in blocks[speed, name]:
                raise ValueError("Mismatched scan and trial files")
            if record.get("num_particles") != blocks[speed, name][seed].get("num_particles"):
                raise ValueError("Particle count differs between scan and trial")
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
            entry = (
                score,
                score - base,
                int(record["fallbacks"]),
                int(record["misses"]),
                int(record["false"]),
            )
            if walking:
                gap = float(record["separation"])
                estimated = float(record["estimated_separation"])
                expected = np.hypot(info["spacing"], k * info["speed_difference"])
                if not np.isclose(gap, expected) or np.isfinite(estimated) != (
                    int(record["misses"]) == 0
                ):
                    raise ValueError("Inconsistent walker separation")
                entry += (gap, estimated)
            curves[speed, name, k].append(entry)
    if not curves:
        raise ValueError("No scan scores")
    out = []
    for (speed, name, k), values in sorted(curves.items()):
        if len(values) != len(blocks[speed, name]):
            raise ValueError("Incomplete scan results")
        y, d, f, misses, false, *gaps = np.array(values).T
        out.append(
            dict(
                **info,
                speed=speed,
                filter=name,
                scan=k,
                gospa=y.mean(),
                delta=d.mean(),
                misses=int(misses.sum()),
                false=int(false.sum()),
                fallbacks=int(f.sum()),
                scans_with_fallback=int(np.count_nonzero(f)),
            )
        )
        if walking:
            truth, est = gaps
            matched = est[np.isfinite(est)]
            out[-1].update(
                separation=truth[0],
                paired_scans=len(matched),
                mean_estimated_gap=matched.mean() if len(matched) else None,
            )
    for (speed, name), trials in blocks.items():
        by_time = [row for row in out if row["speed"] == speed and row["filter"] == name]
        mid = len(by_time) // 2
        if [r["scan"] for r in by_time] != list(range(len(by_time))):
            raise ValueError("Missing or unordered scans")
        if walking:
            window = ("walking", by_time[WARMUP:])
            if sum(r["paired_scans"] for r in window[1]) != sum(
                int(r["paired_scans"]) for r in trials.values()
            ):
                raise ValueError("Inconsistent paired scan counts")
        else:
            window = ("crossing", by_time[mid - HALF_WINDOW : mid + HALF_WINDOW + 1])
        for key, group in [("gospa", by_time), window]:
            from_scans = np.mean([row["gospa"] for row in group])
            from_trials = np.mean([float(r[key]) for r in trials.values()])
            if not np.isclose(from_scans, from_trials, rtol=0, atol=1e-10):
                raise ValueError(f"Inconsistent {key} summary")
        for scan_field, trial_field in (
            ("fallbacks", "invalid"),
            ("misses", "misses"),
            ("false", "false"),
        ):
            if sum(r[scan_field] for r in by_time) != sum(
                int(r[trial_field] or 0) for r in trials.values()
            ):
                raise ValueError(f"Inconsistent {scan_field} counts")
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
    walking = summary[0]["scenario"] == "parallel"
    if walking:
        for record in summary:
            window = [
                r
                for r in curves
                if r["speed"] == record["speed"]
                and r["filter"] == record["filter"]
                and r["scan"] >= WARMUP
            ]
            for field in ("misses", "false"):
                record["walking_" + field] = sum(r[field] for r in window)
    write_table(args.folder / "summary.csv", summary)
    write_table(args.folder / "profile.csv", curves)
    metric = "walking" if walking else "crossing"
    title = f"walk from scan {WARMUP}" if walking else f"pass ±{HALF_WINDOW} scans"
    print(
        f"Speed (m/s)   Method      All scans    {title}    Paired difference [95% CI]    IDs kept/reversed/changed/unclear"
    )
    for s in summary:
        counts = "/".join(str(s[k]) for k in LABELS)
        label = f"{s['speed']:.2f}"
        if walking:
            label += f" / {s['speed'] + s['speed_difference']:.2f}"
        print(
            f"{label:<13} {s['filter']:<9} {s['gospa']:8.4f} m   {s[metric]:8.4f} m    "
            f"{s[metric + '_delta']:+.4f} [{s[metric + '_low']:+.4f}, {s[metric + '_high']:+.4f}] m       {counts}"
        )
    particles = {s["speed"]: int(s["num_particles"]) for s in summary if s["filter"] == "bp-pf"}
    if walking:
        if particles:
            shared, pooled = shared_localization(args.folder / "scans.csv.gz")
            write_table(args.folder / "localization_common.csv", shared)
            write_table(args.folder / "localization_common_summary.csv", pooled)
            print(f"Position RMSE on matches shared by all methods from frame {WARMUP}")
            for r in pooled:
                if r["matches"]:
                    print(
                        f"{r['speed']:g} m/s   {r['filter']:<9} {r['rmse_m']:.4f} m   "
                        f"BP-PF minus method {r['pf_minus_method_mm']:+.2f} mm [{r['low_mm']:+.2f}, {r['high_mm']:+.2f}]"
                    )
        positions, pairs = localization(args.folder / "scans.csv.gz")
        write_table(args.folder / "localization.csv", positions)
        write_table(args.folder / "localization_summary.csv", pairs)
        print(f"Position RMSE on shared walker matches from frame {WARMUP}")
        for pair in pairs:
            if pair["matches"]:
                print(
                    f"{pair['speed']:g} m/s   BP-EKF {pair['ekf_rmse_m']:.4f} m   "
                    f"{pair['filter']} {pair['skf_rmse_m']:.4f} m   "
                    f"paired difference {pair['delta_mm']:+.2f} mm "
                    f"[{pair['low_mm']:+.2f}, {pair['high_mm']:+.2f}]"
                )
        print("Distance between walkers on scans with two matches after warm-up")
        for s in summary:
            if s["paired_scans"]:
                print(
                    f"{s['speed']:.2f} / {s['speed'] + s['speed_difference']:.2f}  {s['filter']:<9} "
                    f"estimated {s['mean_estimated_gap']:.3f} m   true {s['mean_true_gap']:.3f} m   MAE {s['separation_mae']:.3f} m"
                )
    if args.plot:
        from .plot import common_plot, comparison, encounter, localization_plot, walk_profile

        comparison(summary, args.folder / "comparison.png")
        if walking:
            walk_profile(curves, args.folder / "walk.png")
            if particles:
                speeds = sorted({r["speed"] for r in shared})
                for speed in speeds:
                    suffix = f"-{speed}" if len(speeds) > 1 else ""
                    rows = [r for r in shared if r["speed"] == speed]
                    common_plot(
                        rows,
                        next(r["trials"] for r in pooled if r["speed"] == speed),
                        particles[speed],
                        args.folder / f"localization-common{suffix}.png",
                    )
            for pair in pairs:
                name, speed = pair["filter"], pair["speed"]
                if name == "bp-skf2":
                    continue
                rows = [r for r in positions if r["speed"] == speed and r["filter"] == name]
                suffix = f"-{speed}" if len(pairs) > len(SKF_FILTERS) else ""
                localization_plot(rows, pair, args.folder / f"localization-{name}{suffix}.png")
        else:
            encounter(blocks, args.folder / "scans.csv.gz", args.folder / "encounter.png")


if __name__ == "__main__":
    main()
