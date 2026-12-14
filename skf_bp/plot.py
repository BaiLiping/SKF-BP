"""Paper figures for paired outcomes and one labeled encounter."""

import csv
import gzip

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from .experiment import consensus

INK = "#142e41"
MUTED = "#4d6473"
GRID = "#dce6eb"
BLUE = "#14629f"
ORANGE = "#bc481b"
TEAL = "#00796b"
FACECOLOR = "#ffffff"
METHODS = {
    "bp-ekf": ("BP-EKF", INK),
    "bp-skf3": ("BP-SKF · 3", TEAL),
    "bp-skf4": ("BP-SKF · 4", ORANGE),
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
    n = rows[0]["trials"]
    fig = canvas(
        "Two targets passing each other",
        f"{n} paired trials per speed    /    Gaussian BP association scores    /    Invalid higher moments trigger an order-2 retry",
    )
    a = fig.add_axes((0.17, 0.23, 0.36, 0.46))
    b = fig.add_axes((0.59, 0.23, 0.31, 0.46))
    for ax in [a, b]:
        axes_style(ax)
        ax.set_ylim(-0.6, len(speeds) * 4 - 1.4)
        ax.invert_yaxis()
    b.set_yticks([])
    b.set_xlim(0, n)
    b.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    a.axvline(0, color=INK, lw=1.2, zorder=1)
    ticks, labels = [], []
    colors = ["#9ecfc4", ORANGE, "#64549a", "#dadee2"]
    for i, speed in enumerate(speeds):
        for j, (key, (name, color)) in enumerate(METHODS.items()):
            row = data[speed, key]
            y = 4 * i + j
            ticks.append(y)
            labels.append(name)
            if j:
                delta = 1000 * row["crossing_delta"]
                low = 1000 * row["crossing_low"]
                high = 1000 * row["crossing_high"]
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
                    f"BP-EKF  {row['crossing']:.3f} m",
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
                f"{row['swapped']} swap" + ("" if row["swapped"] == 1 else "s"),
                transform=b.get_yaxis_transform(),
                color=INK,
                va="center",
                fontsize=10,
            )
        a.text(
            -0.31,
            i * 4 - 0.67,
            f"{speed:g} m/s per target",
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
    fig.text(0.055, 0.767, "Crossing GOSPA", size=14, weight="bold", color=INK)
    fig.text(0.26, 0.768, "Lower is better  ·  paired 95% intervals", size=10, color=MUTED)
    fig.text(0.59, 0.767, "Identity after the pass", size=14, weight="bold", color=INK)
    fig.legend(
        handles=[
            Patch(facecolor=c, label=label)
            for c, label in zip(
                colors, ["Kept", "Swapped", "Changed ID", "Unresolved"], strict=True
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
        "GOSPA is averaged over 11 scans around the pass. The order-2 control matches BP-EKF to numerical precision.",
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
