"""Paper figures for paired outcomes and one labeled encounter."""

import csv
import gzip

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from .experiment import WARMUP, consensus

INK = "#142e41"
MUTED = "#4d6473"
GRID = "#dce6eb"
BLUE = "#14629f"
ORANGE = "#bc481b"
TEAL = "#00796b"
PURPLE = "#8051AD"
FACECOLOR = "#ffffff"
METHODS = {
    "bp-ekf": ("BP-EKF", INK),
    "bp-skf3": ("BP-SKF · 3", TEAL),
    "bp-skf4": ("BP-SKF · 4", ORANGE),
    "bp-pf": ("BP-PF", PURPLE),
}


def canvas(title, subtitle):
    fig = Figure(figsize=(13, 6), facecolor=FACECOLOR)
    fig.text(0.055, 0.907, title, size=21, weight="bold", color=INK)
    fig.text(0.055, 0.848, subtitle, size=11.6, color=MUTED)
    return fig


def axes_style(ax):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(which="major", color=GRID, axis="x", lw=0.8)
    ax.tick_params(length=0, pad=7, labelsize=10, colors=MUTED)


def comparison(rows, path):
    speeds = sorted({r["speed"] for r in rows}, reverse=True)
    data = {(r["speed"], r["filter"]): r for r in rows}
    methods = [key for key in METHODS if (speeds[0], key) in data]
    stride = len(methods) + 1
    n = rows[0]["trials"]
    walking = rows[0]["scenario"] == "parallel"
    metric = "walking" if walking else "crossing"
    reverse = "Reversed" if walking else "Swapped"
    fig = canvas(
        "Two walkers moving in parallel" if walking else "Two targets passing each other",
        (
            f"{n} paired trials per setting    /    {rows[0]['spacing']:g} m lateral spacing    /    Invalid higher moments trigger an order-2 retry"
            if walking
            else f"{n} paired trials per speed    /    Gaussian BP association scores    /    Invalid higher moments trigger an order-2 retry"
        ),
    )
    a = fig.add_axes((0.17, 0.23, 0.36, 0.46))
    b = fig.add_axes((0.59, 0.23, 0.31, 0.46))
    for ax in [a, b]:
        axes_style(ax)
        ax.set_ylim(-0.6, len(speeds) * stride - 1.4)
        ax.invert_yaxis()
    b.set_yticks([])
    b.set_xlim(0, n)
    b.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    a.axvline(0, color=INK, lw=1.2, zorder=1)
    ticks, labels = [], []
    colors = ["#9ecfc4", ORANGE, "#64549a", "#dadee2"]
    for i, speed in enumerate(speeds):
        for j, key in enumerate(methods):
            name, color = METHODS[key]
            row = data[speed, key]
            y = stride * i + j
            ticks.append(y)
            labels.append(name)
            if j:
                delta = 1000 * row[metric + "_delta"]
                low = 1000 * row[metric + "_low"]
                high = 1000 * row[metric + "_high"]
                a.plot([low, high], [y, y], color=color, lw=2.2, solid_capstyle="round")
                a.scatter(delta, y, s=56, c=color, zorder=3)
                a.annotate(
                    f"{delta:+.2f}",
                    (delta, y),
                    xytext=(0, 8),
                    ha="center",
                    textcoords="offset points",
                    size=9.4,
                    color=color,
                    weight="bold",
                )
            else:
                a.scatter(0, y, s=40, marker="D", c=INK, zorder=3)
                a.annotate(
                    f"BP-EKF  {row[metric]:.3f} m",
                    (0, y),
                    xytext=(10, -3),
                    textcoords="offset points",
                    size=9.2,
                    color=INK,
                )
            x = 0
            for field, c in zip(
                ("kept", "swapped", "changed", "unresolved"), colors, strict=True
            ):
                count = row[field]
                b.barh(y, count, left=x, color=c, height=0.56)
                x += count
            b.text(
                1.025,
                y,
                f"{row['swapped']} reversed"
                if walking
                else f"{row['swapped']} swap" + ("" if row["swapped"] == 1 else "s"),
                transform=b.get_yaxis_transform(),
                color=INK,
                va="center",
                fontsize=10,
            )
        a.text(
            -0.31,
            i * stride - 0.67,
            f"{speed:.2f} and {speed + row['speed_difference']:.2f} m/s"
            if walking
            else f"{speed:g} m/s per target",
            transform=a.get_yaxis_transform(),
            size=11,
            weight="bold",
            color=INK,
        )
    a.set_yticks(ticks, labels)
    a.margins(x=0.18)
    a.xaxis.set_major_locator(MaxNLocator(nbins=5))
    a.set_xlabel("Difference from BP-EKF (mm)", color=MUTED, labelpad=9)
    b.set_xlabel("Number of trials", color=MUTED, labelpad=9)
    fig.text(
        0.055,
        0.767,
        "Walking GOSPA" if walking else "Crossing GOSPA",
        size=14,
        weight="bold",
        color=INK,
    )
    fig.text(0.26, 0.768, "Lower is better  ·  paired 95% intervals", size=10, color=MUTED)
    fig.text(
        0.59,
        0.767,
        "Early vs. late ID assignments" if walking else "Identity after the pass",
        size=14,
        weight="bold",
        color=INK,
    )
    fig.legend(
        handles=[
            Patch(facecolor=c, label=label)
            for c, label in zip(
                colors, ["Kept", reverse, "Changed ID", "Unresolved"], strict=True
            )
        ],
        loc="lower left",
        bbox_to_anchor=(0.58, 0.69),
        ncols=4,
        frameon=False,
        fontsize=9.7,
        handlelength=1,
        handletextpad=0.45,
        columnspacing=1.2,
    )
    fig.text(
        0.055,
        0.044,
        (
            f"GOSPA starts at scan {WARMUP}. ID outcomes compare two ten-scan windows. The order-2 control matches BP-EKF to numerical precision."
            if walking
            else "GOSPA is averaged over 11 scans around the pass. The order-2 control matches BP-EKF to numerical precision."
        ),
        color=MUTED,
        size=10,
    )
    fig.savefig(path, dpi=160)


def encounter(blocks, scans_path, path):
    # Deterministic selection for illustration, independent of how SKF performs.
    speed = min(s for s, _ in blocks)
    table = blocks[speed, "bp-ekf"]
    candidates = [seed for seed, r in table.items() if r["identity"] == "swapped"]
    seed = min(candidates or table)
    methods = ["bp-ekf", "bp-skf4"]
    selected = {key: [] for key in methods}
    with gzip.open(scans_path, "rt", encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream):
            if (
                float(record["speed"]) == speed
                and int(record["seed"]) == seed
                and record["filter"] in selected
            ):
                selected[record["filter"]].append(
                    {k: float(v) for k, v in record.items() if k != "filter"}
                )
    mid = len(selected["bp-ekf"]) // 2
    scans = np.arange(mid - 15, mid + 16)
    reason = (
        "First BP-EKF swap at the lower speed"
        if candidates
        else "First seed at the lowest speed"
    )
    fig = canvas(
        "Which track follows each target?",
        f"{reason}    /    seed {seed}    /    {speed:g} m/s per target at scan {mid}    /    2D tracks projected onto the x-axis",
    )
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.97, top=0.712, bottom=0.22, wspace=0.10)
    for ax, key in zip(axes, methods, strict=True):
        data = selected[key]
        pair = consensus(data[mid - 15 : mid - 5])
        axes_style(ax)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.axvspan(mid - 5, mid + 5, color="#eef3f6")
        ax.axvline(mid, lw=1, color="#8196a3")
        ax.set_xlim(scans[0] - 0.35, scans[-1] + 0.35)
        ax.set_xticks(scans[::5])
        ax.set_xlabel("Scan", color=MUTED, labelpad=6)
        for k, c in zip(("a", "b"), (BLUE, ORANGE), strict=True):
            ax.plot(
                scans,
                [data[t]["true_x" + k] for t in scans],
                color=c,
                linestyle=(0, (4, 2)),
                lw=2.4,
            )
        if pair:
            for tag, color in zip(pair, (BLUE, ORANGE), strict=True):
                x = [
                    next(
                        (data[t]["x" + k] for k in ("a", "b") if data[t]["id_" + k] == tag),
                        np.nan,
                    )
                    for t in scans
                ]
                ax.plot(
                    scans, x, color=color, marker="o", ms=4.4, mec="white", mew=0.55, lw=1.4
                )
        label = METHODS[key][0]
        outcome = blocks[speed, key][seed]["identity"]
        ax.set_title(
            f"{label}    /    {outcome}", color=INK, weight="bold", size=13, pad=14, loc="left"
        )
    axes[0].set_ylabel("x position (m)", labelpad=9, color=MUTED)
    fig.legend(
        handles=[
            Line2D([], [], color=BLUE, lw=3, label="Target A"),
            Line2D([], [], color=ORANGE, lw=3, label="Target B"),
            Line2D([], [], color=INK, ls="--", lw=2, label="True path"),
            Line2D([], [], color=INK, marker="o", lw=1, label="Original track ID"),
            Patch(facecolor="#e6edf2", label="Crossing window"),
        ],
        loc="center",
        bbox_to_anchor=(0.5, 0.088),
        ncols=5,
        frameon=False,
        fontsize=10.4,
        columnspacing=2.2,
    )
    fig.text(
        0.5,
        0.018,
        "Color follows the pre-crossing identity. Gaps mean no match within the cutoff. The illustration uses one trial.",
        ha="center",
        size=9.8,
        color=MUTED,
    )
    fig.savefig(path, dpi=160)


def walk_profile(curves, path):
    """Show the geometry and the estimated separation while the walkers move together."""
    # Geometry and relative velocity are shared if multiple starting speeds are run.
    sample = curves[0]
    delta = sample["speed_difference"]
    spacing = sample["spacing"]
    scans = sorted({r["scan"] for r in curves if r["scan"] >= WARMUP})
    end = scans[-1]
    lead = delta * end
    fig = canvas(
        "How far apart are the walkers?",
        f"Parallel paths   /   {spacing:g} m sideways   /   B gains {delta:g} m every second   /   One scan per second",
    )
    a = fig.add_axes((0.08, 0.24, 0.34, 0.43))
    b = fig.add_axes((0.535, 0.24, 0.42, 0.43))
    for ax in [a, b]:
        axes_style(ax)
        ax.grid(axis="y", color=GRID, lw=0.8)
    a.set_title(
        "B’s position relative to A", loc="left", color=INK, weight="bold", size=14, pad=23
    )
    a.set_xlim(-0.18 * lead, 1.18 * lead)
    a.set_ylim(-0.3 * spacing, 1.36 * spacing)
    a.set_yticks([0, spacing])
    a.set_xticks([0, lead / 2, lead])
    a.set_ylabel("Lateral offset (m)", color=MUTED, labelpad=8)
    a.set_xlabel("B’s lead (m)", color=MUTED, labelpad=8)
    a.plot([0, lead], [0, spacing], ls="--", color=INK, lw=1.8)
    a.text(
        0.55 * lead,
        0.42 * spacing,
        f"{np.hypot(lead, spacing):.2f} m at the end",
        color=INK,
        fontsize=11,
        weight="bold",
    )
    a.scatter([0], [0], s=90, c=BLUE, zorder=3)
    a.annotate(
        "Walker A",
        (0, 0),
        xytext=(13, -5),
        textcoords="offset points",
        weight="bold",
        fontsize=11,
        color=BLUE,
    )
    a.plot([0, lead], [spacing, spacing], lw=2, color=ORANGE)
    for t in (0, end // 2, end):
        a.scatter(t * delta, spacing, c=ORANGE, s=85, ec="white", zorder=4)
        a.annotate(
            f"B at {t} s",
            (t * delta, spacing),
            xytext=(0, 12),
            ha="center",
            textcoords="offset points",
            color=ORANGE,
            fontsize=10,
            weight="bold",
        )
    b.set_title(
        "Mean estimated distance", loc="left", color=INK, weight="bold", size=14, pad=23
    )
    b.set_xlabel("Scan", color=MUTED, labelpad=8)
    b.set_ylabel("Distance (m)", color=MUTED, labelpad=8)
    b.plot(
        scans,
        np.hypot(spacing, np.array(scans) * delta),
        ls="--",
        lw=2.2,
        color=BLUE,
        label="True gap",
    )
    for (name, (label, c)), marker in zip(METHODS.items(), ["o", "s", "^", "D"], strict=True):
        # Weight by the number of matched pairs, including for different base speeds.
        series = [r for r in curves if r["filter"] == name]
        if not series:
            continue
        x, y = [], []
        for start in range(WARMUP, end + 1, 8):
            group = [r for r in series if start <= r["scan"] < start + 8 and r["paired_scans"]]
            x.append((start + min(end, start + 7)) / 2)
            y.append(
                np.average(
                    [r["mean_estimated_gap"] for r in group],
                    weights=[r["paired_scans"] for r in group],
                )
                if group
                else np.nan
            )
        b.plot(x, y, marker=marker, ms=5, color=c, lw=1.65, label=label)
    b.legend(
        ncols=5,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        fontsize=9,
        handlelength=1.6,
        columnspacing=1.25,
    )
    b.set_xlim(WARMUP, end)
    fig.text(
        0.055,
        0.045,
        "Eight-scan averages from scan 5 onward use only frames with two matches. The estimated curves can overlap.",
        color=MUTED,
        size=10,
    )
    fig.savefig(path, dpi=160)


def localization_plot(rows, stats, path):
    """The original BP-EKF versus single-order SKF comparison."""
    name = stats["filter"]
    series = [
        ("BP-EKF", "ekf_rmse_m", BLUE, "-", "o"),
        (f"BP-SKF order {name[-1]}", "skf_rmse_m", METHODS[name][1], "--", "o"),
    ]
    _plot_errors(rows, stats["trials"], series, "both", path)


def common_plot(rows, trials, particles, path):
    """Highlight the particle versus order-4 difference on identical matched positions."""
    series = [
        ("BP-EKF", "bp-ekf_rmse_m", BLUE, "-", "o"),
        ("BP-SKF order 4", "bp-skf4_rmse_m", ORANGE, "--", "o"),
        (f"BP-PF ({particles:,})", "bp-pf_rmse_m", PURPLE, "-", "^"),
    ]
    _plot_errors(rows, trials, series, "all", path)


def _plot_errors(rows, trials, series, coverage, path):
    """Plot all requested curves and subtract the last two in millimetres."""
    fig = Figure(figsize=(13, 7.3), facecolor=FACECOLOR)
    fig.text(0.064, 0.918, "Localization error by frame", fontsize=21, weight="bold", color=INK)
    fig.text(
        0.064,
        0.862,
        f"{trials} paired walks   /   Only walker positions matched by {coverage} trackers   /   Lower RMSE is better",
        fontsize=11.2,
        color=MUTED,
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=c,
                linewidth=2,
                ls=ls,
                marker=marker,
                ms=5,
                label=name,
                mfc="white" if ls == "--" else c,
            )
            for name, _, c, ls, marker in series
        ],
        ncols=len(series),
        loc="center right",
        bbox_to_anchor=(0.964, 0.935),
        fontsize=11.5,
        frameon=False,
        columnspacing=1.6,
    )
    time = np.array([r["frame"] for r in rows])
    values = np.array([[r[field] for r in rows] for _, field, *_ in series], float)
    delta = (values[-1] - values[-2]) * 1000
    base, _, first_color, _, _ = series[-2]
    other, _, second_color, _, _ = series[-1]
    other = other.split(" ")[0]
    for start, end, left, width, title in [
        (0, 9, 0.087, 0.208, "First 10 frames"),
        (10, time[-1], 0.377, 0.58, "From frame 10  ·  separate vertical scales"),
    ]:
        mask = (time >= start) & (time <= end)
        ax = fig.add_axes((left, 0.473, width, 0.274))
        diff = fig.add_axes((left, 0.202, width, 0.171), sharex=ax)
        ax.set_title(title, loc="left", pad=14, fontsize=12.8, color=INK, weight="bold")
        for panel in [ax, diff]:
            axes_style(panel)
            panel.grid(axis="x", visible=False)
            panel.grid(axis="y", color=GRID, linewidth=0.9)
            panel.yaxis.set_major_locator(MaxNLocator(nbins=4))
            if start == 0:
                panel.axvspan(-0.5, WARMUP - 0.5, color="#eef1f4", zorder=-1)
        ax.set_xlim(start - 0.55, end + 0.55)
        if start == 0:
            diff.set_xticks(np.arange(10))
            ax.set_ylabel("2D position RMSE (m)", labelpad=9, fontsize=10.6, color=INK)
            diff.set_ylabel("Difference (mm)", labelpad=8, fontsize=10.6, color=INK)
        else:
            diff.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
        ax.tick_params(labelbottom=False)
        size = 5 if start == 0 else 3.3
        for y, (_, _, c, ls, marker) in zip(values, series, strict=True):
            ax.plot(
                time[mask],
                y[mask],
                color=c,
                marker=marker,
                mfc="white" if ls == "--" else c,
                ls=ls,
                lw=1.45 if c != BLUE else 1.9,
                ms=size,
            )
        ax.margins(y=0.16)
        diff.axhline(0, color=INK, lw=0.95)
        diff.bar(
            time[mask],
            delta[mask],
            width=0.72,
            color=np.where(delta[mask] > 0, first_color, second_color),
        )
        diff.margins(y=0.17)
        if not np.any(np.isfinite(values[0, mask])):
            ax.text(
                0.5, 0.5, "No shared matches", transform=ax.transAxes, ha="center", color=MUTED
            )
    fig.text(0.087, 0.404, f"{other} minus {base}", size=11, weight="bold", color=INK)
    fig.text(
        0.377, 0.404, f"Above zero favors {base}", size=10.8, color=first_color, weight="bold"
    )
    fig.text(
        0.648, 0.404, f"Below zero favors {other}", size=10.8, color=second_color, weight="bold"
    )
    fig.text(0.52, 0.118, "Frame (1 second per frame)", size=10.8, ha="center", color=MUTED)
    fig.text(
        0.064,
        0.045,
        "Shading marks the first five frames. Gaps indicate no common matches. Each point uses one frame, with no smoothing.",
        size=10.4,
        color=MUTED,
    )
    fig.savefig(path, dpi=160)
