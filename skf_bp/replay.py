"""Scrub the paired 2D experiment with a Matplotlib slider."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.widgets import Slider

from . import BPEKF, BPPF, BPSKF
from .experiment import DEFAULT_PARTICLES
from .plot import BLUE, GRID, INK, MUTED, ORANGE, TEAL, axes_style
from .scenario import SPACING, SPEED_DIFFERENCE, WALK_SPEED, parallel, passing

COLORS = (BLUE, ORANGE, "#726195", "#009279", "#994066")


def replay(
    seed=100,
    speed=None,
    order=4,
    scan=50,
    *,
    scenario="parallel",
    speed_difference=SPEED_DIFFERENCE,
    spacing=SPACING,
    particles=DEFAULT_PARTICLES,
):
    if scenario == "parallel":
        speed = WALK_SPEED if speed is None else speed
        frames = parallel(seed, speed=speed, speed_difference=speed_difference, spacing=spacing)
        history_length = 6
        title = "Two walkers moving in parallel"
        description = f"A at {speed:g} m/s   ·   B at {speed + speed_difference:g} m/s   ·   {spacing:g} m lateral spacing"
    elif scenario == "passing":
        speed = 0.4 if speed is None else speed
        frames = passing(seed, speed=speed)
        history_length = 12
        title = "Follow each track ID through the pass"
        description = f"{speed:g} m/s per target at scan 50"
    else:
        raise ValueError(f"Unknown scenario {scenario}")
    solvers = [BPEKF(), BPSKF(order=order), BPPF(seed=seed, num_particles=particles)]
    labels = ["BP-EKF", f"BP-SKF · order {order}", f"BP-PF · {particles:,} particles"]
    # Only the observations are visible to the trackers.
    results = [[solver.step(f.detections) for f in frames] for solver in solvers]
    truth = np.array([f.truth[:, :2] for f in frames])
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.063, right=0.97, top=0.805, bottom=0.245, wspace=0.13)
    fig.text(0.06, 0.918, title, weight="bold", size=19, color=INK)
    fig.text(
        0.06,
        0.864,
        f"Seed {seed}    /    {description}    /    Last {history_length} seconds",
        size=11,
        color=MUTED,
    )
    gap_label = fig.text(0.94, 0.918, "", ha="right", color=TEAL, weight="bold", size=13)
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
        start = max(0, t - history_length)
        gap = np.linalg.norm(truth[t, 0] - truth[t, 1])
        gap_label.set_text(f"True gap  {gap:.2f} m")
        z = np.array([hit.position for hit in frames[t].detections]).reshape(-1, 2)
        points = truth[start : t + 1].reshape(-1, 2)
        middle = (points.max(axis=0) + points.min(axis=0)) / 2
        radius = max(6, np.ptp(points, axis=0).max() * 0.63 + 2)
        for ax, method, reports in zip(axes, labels, results, strict=True):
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
                if i == 0 or gap > 0:
                    ax.annotate(
                        "A + B" if gap == 0 else label,
                        truth[t, i],
                        xytext=(0 if gap == 0 else (-12 if i == 0 else 12), 22),
                        textcoords="offset points",
                        ha="center",
                        arrowprops=dict(arrowstyle="-", color=INK, lw=0.85),
                        bbox=dict(boxstyle="round,pad=.2", fc="white", ec="none", alpha=0.85),
                        color=INK,
                        weight="bold",
                        zorder=8,
                    )
            # Put left and right labels on the corresponding sides, even after an ID reversal.
            ordered = sorted(reports[t], key=lambda r: r.mean[0])
            for j, report in enumerate(ordered):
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
                right = j >= len(ordered) / 2
                ax.annotate(
                    f"ID {track}",
                    history[-1],
                    xytext=(14 if right else -14, -32),
                    arrowprops=dict(arrowstyle="-", color=color, lw=1),
                    bbox=dict(boxstyle="round,pad=.2", fc="white", ec="none", alpha=0.90),
                    zorder=9,
                    ha="left" if right else "right",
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
    parser.add_argument("--scenario", choices=["parallel", "passing"], default="parallel")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument(
        "--speed", type=float, help="A's speed in a walk, or the speed of each passer (m/s)"
    )
    parser.add_argument("--speed-difference", type=float, default=SPEED_DIFFERENCE)
    parser.add_argument("--spacing", type=float, default=SPACING)
    parser.add_argument("--order", type=int, choices=[2, 3, 4], default=4)
    parser.add_argument(
        "--particles", type=int, default=DEFAULT_PARTICLES, help="BP-PF particles per track"
    )
    parser.add_argument("--scan", type=int, default=50)
    parser.add_argument(
        "--output", type=Path, help="Save a single frame instead of opening the slider"
    )
    args = parser.parse_args()
    if not 0 <= args.scan <= 100:
        parser.error("Choose a scan from 0 to 100")
    try:
        fig, slider = replay(
            args.seed,
            args.speed,
            args.order,
            args.scan,
            scenario=args.scenario,
            speed_difference=args.speed_difference,
            spacing=args.spacing,
            particles=args.particles,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        fig.savefig(args.output, dpi=160)
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
