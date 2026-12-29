"""Compare physical misses by arm, lamp and posture and replay individual reaches."""

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from aim_study import matched_errors
from human_aim import AIM_LEVELS_DEG, AimVariation
from placement import load_camera_settings
from pose_view import POSE_NAMES, Selection, create_pose_viewer
from reconstruction_errors import dresser_pairs
from visualize import INK, MUTED, PAPER


COLORS = LinearSegmentedColormap.from_list(
    "miss_distance", ["#E1F3F0", "#A2D6CA", "#F9E3BD", "#EFAD75", "#A33D1C"]
)


def matched_groups(attempts):
    """Keep the same gestures for every angle, including the ideal reference."""
    matched = [trial for trial in attempts if trial.matched]
    groups = {"All gestures": matched}
    for side in ("left", "right"):
        groups[f"{side.title()} arm"] = [t for t in matched if t.side == side]
    for lamp in ("dresser", "bedside", "standing"):
        groups[f"{lamp.title()} lamp"] = [t for t in matched if t.lamp == lamp]
    for scenario, label in POSE_NAMES.items():
        groups[label] = [t for t in matched if t.scenario == scenario]
    return groups


def draw_results(attempts, generator, aim_seed, pair=None):
    """Show miss distance separately from the number of feasible movements."""
    figure = plt.figure(figsize=(13, 8.3), facecolor=PAPER)
    figure.canvas.manager.set_window_title("Gesture Lighting · Human aim")
    groups = matched_groups(attempts)
    rows = list(groups.values())
    legal = np.isfinite([trial.misses for trial in attempts]).sum(axis=0)
    percentile = 50
    axis = figure.add_axes([0.24, 0.23, 0.712, 0.477])
    axis.set_navigate(False)

    def label(x, y, text, size=11, *, color=INK, bold=False, align="left"):
        return figure.text(
            x,
            y,
            text,
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            ha=align,
            va="center",
        )

    label(
        0.045, 0.94, "GESTURE LIGHTING     /     HUMAN AIM", 12, color=MUTED, bold=True
    )
    label(
        0.952,
        0.94,
        f"{len(attempts):,} arm attempts    /    {legal[0]:,} ideal reaches    /    Aim seed {aim_seed}",
        color=MUTED,
        align="right",
    )
    title = label(0.045, 0.866, "", 23, bold=True)
    label(
        0.045,
        0.805,
        "Distance from the pointing ray to the lamp center, before camera errors. Each row compares gestures possible at every angle.",
        color=MUTED,
        size=12,
    )
    label(0.045, 0.744, "Gesture", bold=True)
    label(0.22, 0.744, "Matched", color=MUTED, bold=True, align="right")
    for row, (name, group) in enumerate(groups.items()):
        y = 0.707 - (row + 0.5) * 0.477 / len(groups)
        label(0.045, y, name, bold=row == 0)
        label(0.22, y, f"{len(group):,}", 10, color=MUTED, align="right")

    label(0.045, 0.192, "Possible at this angle", bold=True)
    label(0.045, 0.153, "Blocked by offset", color=MUTED)
    for i, angle in enumerate(AIM_LEVELS_DEG):
        x = 0.24 + 0.712 * (i + 0.5) / len(AIM_LEVELS_DEG)
        label(x, 0.744, f"{angle}°", 13, bold=True, align="center")
        label(x, 0.192, f"{legal[i]:,}", align="center", bold=True)
        label(x, 0.153, f"{legal[0] - legal[i]:,}", color=MUTED, align="center")

    label(
        0.045,
        0.096,
        "Straight arms pivot at the shoulder. Bent arms pivot at the elbow. Each trial keeps the same direction of drift.",
        color=MUTED,
    )
    if pair:
        label(
            0.045,
            0.052,
            "E   Median / 95th percentile     •     Click a value to replay a gesture. Press J in the replay to change the offset.",
            color=MUTED,
        )
    else:
        label(
            0.045,
            0.052,
            "The angles are simulated. A dash means no matched gestures.",
            color=MUTED,
        )

    def redraw():
        nonlocal values
        statistic = "Median" if percentile == 50 else "95th percentile"
        title.set_text(f"{statistic} miss distance in inches")
        values = np.array([matched_errors(group, percentile) for group in rows])
        axis.clear()
        axis.set_axis_off()
        axis.imshow(
            values, cmap=COLORS, vmin=0, vmax=50, aspect="auto", interpolation="nearest"
        )
        for row in range(1, len(rows)):
            axis.axhline(row - 0.5, color=PAPER, lw=4 if row in (1, 3, 6) else 1)
        for column in range(1, len(AIM_LEVELS_DEG)):
            axis.axvline(column - 0.5, color=PAPER, lw=2)
        for (row, col), value in np.ndenumerate(values):
            text = f"{value:.2f}" if np.isfinite(value) else "—"
            axis.text(
                col,
                row,
                text,
                ha="center",
                va="center",
                fontsize=11,
                color="white" if value > 41 else INK,
                weight="bold" if row == 0 else "normal",
            )
        figure.canvas.draw_idle()

    def switch(event):
        nonlocal percentile
        if event.key == "e":
            percentile = 95 if percentile == 50 else 50
            redraw()

    def replay(event):
        if event.button != 1 or event.inaxes is not axis:
            return
        row, col = round(event.ydata), round(event.xdata)
        if (
            not (0 <= row < len(rows) and 0 <= col < len(AIM_LEVELS_DEG))
            or not rows[row]
        ):
            return
        trial = min(rows[row], key=lambda t: abs(t.misses[col] - values[row, col]))
        selection = Selection(trial.scenario, trial.side, trial.lamp, trial.sample)
        aim = AimVariation(AIM_LEVELS_DEG[col], aim_seed)
        viewer = create_pose_viewer(generator, pair, selection, aim=aim)
        viewer.show()

    values = None
    redraw()
    if pair:
        figure.canvas.mpl_connect("key_press_event", switch)
        figure.canvas.mpl_connect("button_press_event", replay)
    return figure


def show_results(attempts, generator, aim_seed, path=None, *, example=False):
    # Camera placement affects the optional replay only. The chart measures
    # the physical ray even when a camera cannot see the arm.
    pair = None
    if path is None:
        pair = dresser_pairs(generator.room, load_camera_settings(example))[1]
    figure = draw_results(attempts, generator, aim_seed, pair)
    if path is None:
        plt.show()
    else:
        figure.savefig(path, dpi=120)
        plt.close(figure)
