"""Scrub a paired two-dimensional pass with a Matplotlib slider."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.widgets import Slider

from . import BPEKF, BPSKF
from .plot import BLUE, GRID, INK, MUTED, ORANGE, axes_style
from .scenario import passing

COLORS = (BLUE, ORANGE, "#726195", "#009279", "#994066")


def replay(seed=111, speed=0.4, order=4, scan=50):
    frames = passing(seed, speed=speed)
    solvers = [BPEKF(), BPSKF(order=order)]
    # Only the observations are visible to the trackers.
    results = [[solver.step(f.detections) for f in frames] for solver in solvers]
    truth = np.array([f.truth[:, :2] for f in frames])
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.97, top=0.805, bottom=0.245, wspace=0.13)
    fig.text(
        0.06, 0.918, "Follow each track ID through the pass", weight="bold", size=19, color=INK
    )
    fig.text(
        0.06,
        0.864,
        f"Seed {seed}    /    {speed:g} m/s per target at scan 50    /    Last 12 seconds of each reported track",
        size=11,
        color=MUTED,
    )
    slider = Slider(
        fig.add_axes([0.16, 0.058, 0.69, 0.026]),
        "Scan",
        0,
        len(frames) - 1,
        valinit=scan,
        valstep=1,
        valfmt="%d",
        color=BLUE,
    )
    legend = [
        Line2D([], [], c=INK, ls="--", marker="x", label="True paths and current positions"),
        Line2D([], [], c=BLUE, marker="o", label="Estimates colored by track ID"),
        Line2D(
            [], [], c="#788a99", marker="o", ls="none", mfc="none", label="Current detections"
        ),
    ]
    fig.legend(
        handles=legend,
        loc="center",
        bbox_to_anchor=(0.5, 0.132),
        ncols=3,
        frameon=False,
        fontsize=10,
    )

    def update(value):
        t = int(value)
        start = max(0, t - 12)
        z = np.array([hit.position for hit in frames[t].detections]).reshape(-1, 2)
        points = truth[start : t + 1].reshape(-1, 2)
        middle = (points.max(axis=0) + points.min(axis=0)) / 2
        radius = max(6, np.ptp(points, axis=0).max() * 0.63 + 2)
        for ax, method, reports in zip(
            axes, ["BP-EKF", f"BP-SKF · order {order}"], results, strict=True
        ):
            ax.clear()
            axes_style(ax)
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim(middle[0] - radius, middle[0] + radius)
            ax.set_ylim(middle[1] - radius, middle[1] + radius)
            ax.set_title(method, loc="left", weight="bold", color=INK, size=12)
            ax.set_xlabel("x (m)", color=MUTED, labelpad=5)
            ax.scatter(*z.T, s=60, ec="#788a99", fc="none", zorder=2)
            for i, label in enumerate(("A", "B")):
                ax.plot(*truth[start : t + 1, i].T, ls="--", color=INK, lw=1.6)
                ax.scatter(*truth[t, i], marker="x", c=INK, s=80, zorder=6)
                if i == 0 or t != 50:
                    ax.annotate(
                        "A + B" if t == 50 else label,
                        truth[t, i],
                        xytext=(0 if t == 50 else (-12 if i == 0 else 12), 22),
                        textcoords="offset points",
                        ha="center",
                        arrowprops=dict(arrowstyle="-", color=INK, lw=0.85),
                        bbox=dict(boxstyle="round,pad=.2", fc="white", ec="none", alpha=0.85),
                        color=INK,
                        weight="bold",
                        zorder=8,
                    )
            for j, report in enumerate(reports[t]):
                track = report.track_id
                history = np.array(
                    [
                        next(
                            (r.mean[:2] for r in past if r.track_id == track), [np.nan, np.nan]
                        )
                        for past in reports[start : t + 1]
                    ]
                )
                color = COLORS[track % len(COLORS)]
                ax.plot(*history.T, c=color, lw=2, marker="o", ms=4)
                ax.scatter(*history[-1], c=color, s=50, zorder=5)
                ax.annotate(
                    f"ID {track}",
                    history[-1],
                    xytext=(20 if j % 2 else -20, -23),
                    arrowprops=dict(arrowstyle="-", color=color, lw=1),
                    bbox=dict(boxstyle="round,pad=.2", fc="white", ec="none", alpha=0.90),
                    zorder=9,
                    ha="left" if j % 2 else "right",
                    textcoords="offset points",
                    weight="bold",
                    color=color,
                )
        axes[0].set_ylabel("y (m)", color=MUTED)
        fig.canvas.draw_idle()

    slider.on_changed(update)
    update(scan)
    return fig, slider


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--speed", type=float, default=0.4)
    parser.add_argument("--order", type=int, choices=[2, 3, 4], default=4)
    parser.add_argument("--scan", type=int, default=50)
    parser.add_argument(
        "--output", type=Path, help="Save a single frame instead of opening the slider"
    )
    args = parser.parse_args()
    if not 0 <= args.scan <= 100:
        parser.error("Choose a scan from 0 to 100")
    fig, slider = replay(args.seed, args.speed, args.order, args.scan)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        fig.savefig(args.output, dpi=160)
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
