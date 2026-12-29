"""Inspect lamp choices, trace missed attempts and replay individual gestures."""

from collections import Counter

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from pose_view import POSE_NAMES, Selection, create_pose_viewer
from visualize import INK, MUTED, PAPER


CORRECT = "#076A60"
WRONG = "#AE3F1B"
SKIPPED = "#506A7C"
REASONS = (
    "Unreachable",
    "Blocked offset",
    "Missing view",
    "No direction",
    "No lamp ahead",
    "Outside angle",
    "Ambiguous",
)


def replay_attempt(trial, generator, pair, settings):
    """Recreate the original intent, including the error draws and camera view."""
    selection = Selection(trial.scenario, trial.side, trial.intended, trial.sample)
    viewer = create_pose_viewer(
        generator,
        pair,
        selection,
        aim=settings.aim,
        noise=settings.noise,
        rules=settings.rules,
        cameras=trial.decision.reason in ("Missing view", "No direction"),
    )
    viewer.canvas.manager.set_window_title(
        f"Replay · Initial result · {trial.outcome} · {trial.detail or trial.decision.reason}"
    )
    viewer.show()


def draw_results(attempts, generator, pair, settings, interactive=True):
    """Use all requested gestures as the denominator, even if stereo failed."""
    figure = plt.figure(figsize=(13, 8.3), facecolor=PAPER)
    figure.canvas.manager.set_window_title("Gesture Lighting · Lamp selection")
    panel = figure.add_axes([0, 0, 1, 1])
    lamps = tuple(generator.room.lamps)
    sides = ("Both arms", "Left arm", "Right arm")
    side_index = 0
    cells = []

    def label(x, y, text, size=11, color=INK, *, bold=False, align="left"):
        panel.text(
            x,
            y,
            text,
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            ha=align,
            va="center",
        )

    def box(x, y, width, height, color, group):
        patch = Rectangle((x, y), width, height, facecolor=color, edgecolor="none")
        panel.add_patch(patch)
        if group:
            cells.append((patch, group))

    def redraw():
        panel.clear()
        panel.set_axis_off()
        panel.set_navigate(False)
        panel.set(xlim=(0, 1), ylim=(0, 1))
        cells.clear()
        trials = attempts
        if side_index:
            side = ("left", "right")[side_index - 1]
            trials = [t for t in attempts if t.side == side]

        label(
            0.045,
            0.94,
            "GESTURE LIGHTING     /     LAMP SELECTION",
            12,
            MUTED,
            bold=True,
        )
        label(
            0.955,
            0.94,
            f"{pair.baseline:.0f} in spacing    /    {pair.left.position[2]:g} in high    /    {settings.noise.sigma_px:g} px noise    /    {settings.aim.angle_deg:g}° aim offset",
            11,
            MUTED,
            align="right",
        )
        label(0.045, 0.865, "Which lamp did the cameras pick?", 23, bold=True)
        label(
            0.955,
            0.86,
            f"{sides[side_index]}    /    {len(trials):,} attempts",
            13,
            align="right",
            bold=True,
        )

        totals = Counter(t.outcome for t in trials)
        for i, (name, color) in enumerate(
            (("Correct", CORRECT), ("Wrong", WRONG), ("No selection", SKIPPED))
        ):
            x = 0.045 + i * 0.312
            label(x, 0.78, f"{totals[name] / len(trials):.2%}", 21, color, bold=True)
            label(x + 0.117, 0.78, f"{name}  ·  {totals[name]:,}", 11, color, bold=True)
        panel.axhline(0.725, xmin=0.045, xmax=0.955, color="#D4DFE7", lw=1)

        label(0.045, 0.675, "Intended lamp → selected lamp", 14, bold=True)
        for col, lamp in enumerate((*lamps, None)):
            label(
                0.22 + col * 0.111,
                0.62,
                lamp.title() if lamp else "None",
                11,
                MUTED,
                bold=True,
                align="center",
            )
        for row, target in enumerate(lamps):
            y = 0.551 - row * 0.089
            group = [t for t in trials if t.intended == target]
            label(0.045, y, target.title(), 12, bold=True)
            for col, lamp in enumerate((*lamps, None)):
                x = 0.22 + col * 0.111
                matches = [t for t in group if t.decision.lamp == lamp]
                background, color = "#EDF1F4", MUTED
                if matches:
                    if lamp == target:
                        background, color = "#BCE4D9", CORRECT
                    elif lamp is None:
                        background = "#DDE7EF"
                    else:
                        background, color = "#FAD7C3", WRONG
                box(x - 0.053, y - 0.041, 0.106, 0.082, background, matches)
                label(x, y, f"{len(matches):,}", 15, color, bold=True, align="center")

        label(0.67, 0.675, "Why no selection?", 14, bold=True)
        for row, reason in enumerate(REASONS):
            group = [t for t in trials if t.decision.reason == reason]
            y = 0.617 - row * 0.044
            box(
                0.664,
                y - 0.021,
                0.297,
                0.042,
                "#EBF0F3" if row % 2 == 0 else PAPER,
                group,
            )
            label(0.675, y, reason, 11, MUTED)
            label(0.949, y, f"{len(group):,}", 11, bold=True, align="right")

        label(0.045, 0.267, "Correct picks by posture", 13, bold=True)
        for i, (scenario, title) in enumerate(POSE_NAMES.items()):
            group = [t for t in trials if t.scenario == scenario]
            x = 0.045 + i * 0.185
            rate = (
                sum(t.outcome == "Correct" for t in group) / len(group)
                if group
                else None
            )
            label(x, 0.217, title, 11, MUTED)
            label(x, 0.166, f"{rate:.1%}" if rate is not None else "—", 16, bold=True)

        rules = settings.rules
        label(
            0.045,
            0.092,
            f"Select within {rules.max_angle_deg:g}° of the ray with a lead of at least {rules.min_gap_deg:g}°. All attempts count, including blocked reaches and missing views.",
            11,
            MUTED,
        )
        if interactive:
            label(
                0.045,
                0.047,
                "A   Filter by arm     •     Click a nonzero count in the table or rejection list to replay an example.",
                11,
                MUTED,
            )
        figure.canvas.draw_idle()

    def switch(event):
        nonlocal side_index
        if event.key == "a":
            side_index = (side_index + 1) % len(sides)
            redraw()

    def replay(event):
        if event.inaxes is not panel or event.button != 1:
            return
        for patch, group in cells:
            if not patch.contains(event)[0]:
                continue
            replay_attempt(group[0], generator, pair, settings)
            break

    redraw()
    if interactive:
        figure.canvas.mpl_connect("key_press_event", switch)
        figure.canvas.mpl_connect("button_press_event", replay)
    return figure


def show_results(attempts, generator, pair, settings, path=None):
    figure = draw_results(attempts, generator, pair, settings, interactive=path is None)
    if path is None:
        plt.show()
    else:
        figure.savefig(path, dpi=120)
        plt.close(figure)
