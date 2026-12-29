"""Compare one calibration error at a time and replay the underlying gesture."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from calibration import OFFSETS, metrics, statistics
from pose_view import Selection, create_pose_viewer
from visibility import LANDMARKS
from visualize import INK, MUTED, PAPER


COLORS = LinearSegmentedColormap.from_list(
    "calibration", ["#E3F2EF", "#94D0C5", "#F7E2BC", "#F2B27B", "#A6411F"]
)
COLUMNS = ("3D position", "Depth", "Direction")


def replay_sample(run, samples, column, value):
    """Find an actual gesture closest to the displayed percentile."""
    errors, keep = metrics(run, samples)[column]
    nearest = np.argmin(np.abs(errors[keep] - value))
    index = tuple(np.argwhere(keep)[nearest])
    trial = run.trials[index[0]]
    label = "Forearm" if column == 2 else LANDMARKS[index[1]]
    return trial, label, errors[index]


def draw_results(studies, samples, noise, generator, interactive=True):
    """Give both spacings the same scale for each type of measurement."""
    figure = plt.figure(figsize=(13, 8.3), facecolor=PAPER)
    figure.canvas.manager.set_window_title("Gesture Lighting · Stereo calibration")
    panels = {}
    percentile = 50

    def label(x, y, text, size=11, *, color=INK, bold=False, align="left"):
        figure.text(
            x,
            y,
            text,
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            ha=align,
            va="center",
        )

    def redraw():
        figure.clear()
        panels.clear()
        first = studies[0][0]
        joints, rays = samples
        label(
            0.045,
            0.94,
            "GESTURE LIGHTING     /     DRESSER CORNER",
            12,
            color=MUTED,
            bold=True,
        )
        label(
            0.955,
            0.94,
            f"{first.pair.left.position[2]:g} in high    /    {len(first.trials):,} arm attempts    /    {noise.sigma_px:g} px noise per axis",
            color=MUTED,
            align="right",
        )
        statistic = "Median" if percentile == 50 else "95th percentile"
        label(0.045, 0.865, f"{statistic} error by calibration offset", 23, bold=True)
        label(
            0.045,
            0.805,
            f"Each row changes one setting in the solver. Both setups share {joints.sum():,} matched joints and {rays.sum():,} matched pointing gestures.",
            12,
            color=MUTED,
        )

        values = np.array(
            [[statistics(run, samples, percentile) for run in runs] for runs in studies]
        )
        # Use a shared distance scale for 3D and depth, and a separate one
        # for angles. A small floor keeps numerical roundoff near zero.
        distance = np.nanmax(values[:, :, :2], initial=0.01)
        angle = np.nanmax(values[:, :, 2], initial=0.01)
        tones = np.sqrt(values / [distance, distance, angle])
        bottom, top = 0.175, 0.656
        label(0.045, 0.688, "Assumed offset", bold=True, color=MUTED)
        for row, offset in enumerate(OFFSETS):
            y = top - (row + 0.5) * (top - bottom) / len(OFFSETS)
            label(0.045, y, offset.label, bold=row == 0)

        for i, left in enumerate((0.267, 0.626)):
            width = 0.329
            runs = studies[i]
            spacing = runs[0].pair.baseline
            label(
                left + width / 2,
                0.743,
                f"{spacing:.0f} inches between lenses",
                14,
                bold=True,
                align="center",
            )
            axis = figure.add_axes([left, bottom, width, top - bottom])
            panels[axis] = (runs, values[i])
            axis.set_axis_off()
            axis.set_navigate(False)
            axis.imshow(
                tones[i],
                cmap=COLORS,
                vmin=0,
                vmax=1,
                interpolation="nearest",
                aspect="auto",
            )
            for row in range(1, len(OFFSETS)):
                axis.axhline(row - 0.5, color=PAPER, lw=4 if row % 2 else 1)
            for column, name in enumerate(COLUMNS):
                if column:
                    axis.axvline(column - 0.5, color=PAPER, lw=2)
                x = left + width * (column + 0.5) / len(COLUMNS)
                label(x, 0.688, name, color=MUTED, bold=True, align="center")
                unit = "°" if column == 2 else " in"
                for row, value in enumerate(values[i, :, column]):
                    text = f"{value:.2f}{unit}" if np.isfinite(value) else "—"
                    axis.text(
                        column,
                        row,
                        text,
                        ha="center",
                        va="center",
                        fontsize=11,
                        color="white" if tones[i, row, column] > 0.82 else INK,
                        weight="bold" if row == 0 else "normal",
                    )
        label(
            0.045,
            0.115,
            "Positive yaw turns the right lens to the right. Positive pitch tips it down. Warmer colors indicate larger errors within each unit.",
            color=MUTED,
        )
        hint = "E   Median / 95th percentile     •     Click a value to replay a gesture. Press C in the replay to toggle the offset."
        if not interactive:
            hint = "These offsets are simulated. The physical cameras and image measurements stay fixed within each setup."
        label(0.045, 0.059, hint, color=MUTED)
        figure.canvas.draw_idle()

    def switch(event):
        nonlocal percentile
        if event.key == "e":
            percentile = 95 if percentile == 50 else 50
            redraw()

    def replay(event):
        if event.button != 1 or event.inaxes not in panels:
            return
        runs, values = panels[event.inaxes]
        row, column = round(event.ydata), round(event.xdata)
        if not (0 <= row < len(runs) and 0 <= column < len(COLUMNS)):
            return
        value = values[row, column]
        if not np.isfinite(value):
            return
        run = runs[row]
        trial, label, actual = replay_sample(run, samples, column, value)
        selection = Selection(trial.scenario, trial.side, trial.lamp, trial.seed)
        viewer = create_pose_viewer(
            generator,
            run.pair,
            selection,
            noise=noise,
            calibration=OFFSETS[row],
            cameras=column != 2,
        )
        unit = "°" if column == 2 else " in"
        viewer.canvas.manager.set_window_title(
            f"Replay · {run.pair.baseline:.0f} in spacing · Initial {label} {COLUMNS[column].lower()} error {actual:.2f}{unit}"
        )
        viewer.show()

    redraw()
    if interactive:
        figure.canvas.mpl_connect("key_press_event", switch)
        figure.canvas.mpl_connect("button_press_event", replay)
    return figure


def show_results(studies, samples, noise, generator, path=None):
    figure = draw_results(studies, samples, noise, generator, interactive=path is None)
    if path is None:
        plt.show()
    else:
        figure.savefig(path, dpi=120)
        plt.close(figure)
