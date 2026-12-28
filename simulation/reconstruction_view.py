"""Explore reconstruction errors and replay a gesture close to each statistic."""

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from landmark_noise import LandmarkNoise, NOISE_LEVELS_PX
from pose_view import POSE_NAMES, Selection, create_pose_viewer
from visibility import LANDMARKS
from visualize import INK, MUTED, PAPER


COLORS = LinearSegmentedColormap.from_list(
    "error_inches", ["#E1F3F0", "#A2D6CA", "#F9E3BD", "#EFAD75", "#A33D1C"]
)
ROWS = ("All landmarks", "Depth only", *LANDMARKS, *POSE_NAMES.values())


def summarize(run, matched, percentile):
    """Find the nearest real trial to each percentile for click-to-replay."""
    values = np.full((len(ROWS), len(NOISE_LEVELS_PX)), np.nan)
    examples = {}
    scenarios = np.array([trial.scenario for trial in run.trials])
    # Select individual joints by column and postures by row. A posture
    # pools all its matched joints, including partially visible arms.
    groups = [matched, matched]
    for joint in range(len(LANDMARKS)):
        groups.append(matched & (np.arange(len(LANDMARKS)) == joint))
    for scenario in POSE_NAMES:
        groups.append(matched & (scenarios == scenario)[:, None])

    for row, mask in enumerate(groups):
        errors = run.depth_error_in if row == 1 else run.error_in
        for column, keep in enumerate(mask):
            if not keep.any():
                continue
            samples = errors[column][keep]
            value = np.percentile(samples, percentile)
            values[row, column] = value
            nearest = np.argmin(np.abs(samples - value))
            attempt, joint = np.argwhere(keep)[nearest]
            examples[row, column] = (run.trials[attempt], joint, samples[nearest])
    return values, examples


def draw_results(results, matched, generator, interactive=True):
    """Use one color scale across both baselines and percentile views."""
    figure = plt.figure(figsize=(13, 8.3), facecolor=PAPER)
    figure.canvas.manager.set_window_title("Gesture Lighting · Reconstruction error")
    percentile = 50
    panels = {}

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
        first = results[0]
        height = first.pair.left.position[2]
        label(
            0.045,
            0.942,
            "GESTURE LIGHTING     /     DRESSER CORNER",
            12,
            color=MUTED,
            bold=True,
        )
        label(
            0.955,
            0.942,
            f"{height:g} in high    /    {len(first.trials):,} arm attempts per spacing    /    Noise seed {first.noise_seed}",
            color=MUTED,
            align="right",
        )
        statistic = "Median" if percentile == 50 else "95th percentile"
        label(
            0.045, 0.868, f"{statistic} reconstruction error in inches", 23, bold=True
        )
        label(
            0.045,
            0.808,
            "Only joints recovered at both spacings are compared. Depth follows the camera direction. All other rows measure 3D distance.",
            11,
            color=MUTED,
        )

        bottom, top = 0.203, 0.673
        for row, name in enumerate(ROWS):
            y = top - (row + 0.5) * (top - bottom) / len(ROWS)
            label(0.045, y, name, bold=row < 2)
        label(0.045, 0.708, "Noise per axis", color=MUTED, bold=True)
        label(0.045, 0.166, "Recovered", color=MUTED)
        label(0.045, 0.13, "Matched", bold=True)

        for left, run in zip((0.202, 0.592), results):
            width = 0.363
            values, examples = summarize(run, matched, percentile)
            axis = figure.add_axes([left, bottom, width, top - bottom])
            panels[axis] = (run, examples)
            axis.set_axis_off()
            axis.set_navigate(False)
            # Compress the long tail of depth errors while keeping zero
            # distinct. Only the color saturates above 100 inches.
            tones = np.log1p(values) / np.log1p(100)
            axis.imshow(
                tones,
                cmap=COLORS,
                vmin=0,
                vmax=1,
                aspect="auto",
                interpolation="nearest",
            )
            for i in range(1, len(ROWS)):
                axis.axhline(i - 0.5, color=PAPER, lw=4 if i in (2, 6) else 1)
            for column, sigma in enumerate(NOISE_LEVELS_PX):
                if column:
                    axis.axvline(column - 0.5, color=PAPER, lw=2)
                x = left + width * (column + 0.5) / len(NOISE_LEVELS_PX)
                label(x, 0.708, f"{sigma} px", bold=True, align="center")
                label(
                    x,
                    0.166,
                    f"{run.valid[column].sum():,}",
                    10,
                    align="center",
                    color=MUTED,
                )
                label(
                    x, 0.13, f"{matched[column].sum():,}", 10, bold=True, align="center"
                )
                for row, value in enumerate(values[:, column]):
                    text = f"{value:.2f}" if np.isfinite(value) else "—"
                    axis.text(
                        column,
                        row,
                        text,
                        ha="center",
                        va="center",
                        fontsize=11,
                        color="white" if tones[row, column] > 0.81 else INK,
                        weight="bold" if row < 2 else "normal",
                    )
            label(
                left + width / 2,
                0.756,
                f"{run.pair.baseline:.0f} inches between lenses",
                14,
                bold=True,
                align="center",
            )

        hint = "E   Median / 95th percentile      •      Click a value to replay a nearby example."
        if not interactive:
            hint = "Noise is simulated independently on each pixel axis. A dash means no matched joints."
        label(0.045, 0.055, hint, color=MUTED)
        label(0.955, 0.055, "Lower error is better", color=MUTED, align="right")
        figure.canvas.draw_idle()

    def switch(event):
        nonlocal percentile
        if event.key == "e":
            percentile = 95 if percentile == 50 else 50
            redraw()

    def replay(event):
        if event.button != 1 or event.inaxes not in panels:
            return
        run, examples = panels[event.inaxes]
        row, column = round(event.ydata), round(event.xdata)
        if (row, column) not in examples:
            return
        trial, joint, error = examples[row, column]
        selection = Selection(trial.scenario, trial.side, trial.lamp, trial.seed)
        noise = LandmarkNoise(NOISE_LEVELS_PX[column], run.noise_seed)
        viewer = create_pose_viewer(
            generator, run.pair, selection, cameras=True, noise=noise
        )
        metric = "depth" if row == 1 else "3D"
        viewer.canvas.manager.set_window_title(
            f"Replay · {run.pair.baseline:.0f} in spacing · Initial {LANDMARKS[joint]} {metric} error {error:.2f} in"
        )
        viewer.show()

    redraw()
    if interactive:
        figure.canvas.mpl_connect("key_press_event", switch)
        figure.canvas.mpl_connect("button_press_event", replay)
    return figure


def show_results(results, matched, generator, path=None):
    figure = draw_results(results, matched, generator, interactive=path is None)
    if path is None:
        plt.show()
    else:
        figure.savefig(path, dpi=120)
        plt.close(figure)
