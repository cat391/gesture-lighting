"""Explore paired error and threshold sweeps, then inspect the underlying picks."""

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np

from accuracy_view import draw_results as draw_accuracy
from human_aim import AIM_LEVELS_DEG
from lamp_selection import SelectionRules
from landmark_noise import NOISE_LEVELS_PX
from monte_carlo import CUTOFFS, LEADS
from selection_view import CORRECT, SKIPPED, WRONG, draw_results as draw_selections
from visualize import INK, MUTED, PAPER


METRICS = ("Correct picks", "Wrong picks", "No selection")
COLORS = (CORRECT, WRONG, SKIPPED)


def draw_results(results, generator, pair, interactive=True):
    """A click changes one sweep and holds the other at its selected values."""
    figure = plt.figure(figsize=(13.4, 8.3), facecolor=PAPER)
    figure.canvas.manager.set_window_title("Gesture Lighting · Monte Carlo")
    exp = results.experiment
    condition = (3, 2)
    rules = SelectionRules()
    metric = 0
    panels = {}

    def label(x, y, text, size=11, color=INK, *, bold=False, align="left"):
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

    def grid(left, title, description, rows, columns, keys):
        """Use a common percentage scale for the two panels of each metric."""
        label(left, 0.705, title, 14, bold=True)
        label(left, 0.66, description, 10.5, MUTED)
        axis = figure.add_axes([left + 0.051, 0.268, 0.377, 0.325])
        axis.set_navigate(False)
        panels[axis] = keys
        percentages = np.zeros((len(rows), len(columns)))
        for row, choices in enumerate(keys):
            for col, key in enumerate(choices):
                counts = results.totals(*key)
                percentages[row, col] = counts[metric] / counts.sum()

        # Small wrong-pick rates matter. Use a square-root color scale
        # for that view only, and print the actual percentages in every cell.
        tones = np.sqrt(percentages) if metric == 1 else percentages
        palette = LinearSegmentedColormap.from_list(
            "outcome", ["#E7EEF2", COLORS[metric]]
        )
        axis.imshow(
            tones, vmin=0, vmax=1, cmap=palette, aspect="auto", interpolation="nearest"
        )
        axis.set_xticks(range(len(columns)), columns)
        axis.set_yticks(range(len(rows)), rows)
        axis.xaxis.tick_top()
        axis.tick_params(length=0, labelsize=10, colors=MUTED, pad=7)
        for spine in axis.spines.values():
            spine.set_visible(False)
        for (row, col), rate in np.ndenumerate(percentages):
            chosen = keys[row][col] == (condition, rules)
            axis.add_patch(
                Rectangle(
                    (col - 0.5, row - 0.5),
                    1,
                    1,
                    fill=False,
                    edgecolor=INK if chosen else PAPER,
                    lw=3 if chosen else 1.5,
                    zorder=4 if chosen else 2,
                )
            )
            text = f"{rate:.2%}" if metric == 1 else f"{rate:.1%}"
            axis.text(
                col,
                row,
                text,
                ha="center",
                va="center",
                fontsize=10.5,
                color="white" if tones[row, col] > 0.56 else INK,
                weight="bold" if chosen else "normal",
            )

    def redraw():
        panels.clear()
        figure.clear()
        angle, sigma = condition
        totals = results.totals(condition, rules)
        label(
            0.045, 0.943, "GESTURE LIGHTING     /     MONTE CARLO", 12, MUTED, bold=True
        )
        label(
            0.955,
            0.943,
            f"{pair.baseline:.0f} in spacing    /    {pair.left.position[2]:g} in high    /    {exp.runs} runs    /    {totals.sum():,} attempts per setting",
            11,
            MUTED,
            align="right",
        )
        label(0.045, 0.868, f"{METRICS[metric]} across matched gestures", 22, bold=True)
        label(
            0.045,
            0.803,
            f"Selected    {angle}° aim offset    /    {sigma} px noise per axis    /    {rules.max_angle_deg:g}° cutoff    /    {rules.min_gap_deg:g}° minimum lead",
            12,
            MUTED,
        )
        grid(
            0.045,
            "Human aim and detection noise",
            "Rows show aim offset. Columns show pixel noise.",
            [f"{a}°" for a in AIM_LEVELS_DEG],
            [f"{p} px" for p in NOISE_LEVELS_PX],
            [[((a, p), rules) for p in NOISE_LEVELS_PX] for a in AIM_LEVELS_DEG],
        )
        grid(
            0.525,
            "Lamp selection rules",
            "Rows show the cutoff. Columns show the required lead.",
            [f"{c}°" for c in CUTOFFS],
            [f"{g}°" for g in LEADS],
            [[(condition, SelectionRules(c, g)) for g in LEADS] for c in CUTOFFS],
        )

        for i, count in enumerate(totals):
            x = 0.045 + i * 0.312
            label(x, 0.202, f"{count / totals.sum():.2%}", 20, COLORS[i], bold=True)
            label(
                x + 0.121,
                0.202,
                f"{METRICS[i]}  ·  {count:,}",
                11,
                COLORS[i],
                bold=True,
            )
        runs = results.counts[condition, rules]
        rates = runs[:, metric] / runs.sum(axis=1)
        label(
            0.045,
            0.13,
            f"{METRICS[metric]} ranged from {rates.min():.2%} to {rates.max():.2%} across runs. Every rate includes blocked reaches and missing views.",
            11,
            MUTED,
        )
        hint = "Click a cell to compare     /     M   Metric     /     H   Accuracy by arm and posture     /     Enter   Lamp choices"
        if not interactive:
            last = exp.seed + exp.runs * exp.count - 1
            hint = f"Pose samples {exp.seed}–{last} per posture. Both arms and all three lamps are tested for each pose. Calibration is ideal."
        label(0.045, 0.059, hint, 10.5, MUTED)
        figure.canvas.draw_idle()

    def select(event):
        nonlocal condition, rules
        if event.button != 1 or event.inaxes not in panels:
            return
        choices = panels[event.inaxes]
        row, col = round(event.ydata), round(event.xdata)
        if 0 <= row < len(choices) and 0 <= col < len(choices[row]):
            condition, rules = choices[row][col]
            redraw()

    def on_key(event):
        nonlocal metric
        if event.key == "m":
            metric = (metric + 1) % len(METRICS)
            redraw()
        elif event.key in ("enter", "h"):
            settings = exp.settings(condition, rules)
            trials = results.replay(condition, rules)
            draw = draw_accuracy if event.key == "h" else draw_selections
            chart = draw(trials, generator, pair, settings)
            chart.show()

    redraw()
    if interactive:
        figure.canvas.mpl_connect("button_press_event", select)
        figure.canvas.mpl_connect("key_press_event", on_key)
    return figure


def show_results(results, generator, pair, path=None):
    figure = draw_results(results, generator, pair, interactive=path is None)
    if path is None:
        plt.show()
    else:
        figure.savefig(path, dpi=120)
        plt.close(figure)
