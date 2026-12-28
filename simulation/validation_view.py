"""Explore paired validation trials and replay individual poses in the viewer."""

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from pointing import SIDES
from pose_view import POSE_NAMES, Selection, create_pose_viewer
from visualize import INK, LAMP_LABELS, MUTED, PAPER


CELL_COLORS = LinearSegmentedColormap.from_list(
    "stereo_visibility", ["#F5CEB8", "#FAE9D9", "#E7F0EF", "#8DCDC1", "#006D68"]
)


def replay_sample(trials):
    """Prefer a missed sightline, then a blocked reach, then a visible example."""
    return min(trials, key=lambda trial: (trial.visible, not trial.reachable))


def draw_results(groups, generator, pair, limits, *, interactive=True, mount=None):
    """Compare visible and reachable percentages using the same denominator."""
    figure = plt.figure(figsize=(13, 8), facecolor=PAPER)
    figure.canvas.manager.set_window_title("Gesture Lighting · Pose validation")
    panel = figure.add_axes([0, 0, 1, 1])
    panel.set_axis_off()

    def label(x, y, text, size=11, color=INK, *, bold=False, align="left"):
        panel.text(
            x,
            y,
            text,
            fontsize=size,
            color=color,
            ha=align,
            va="center",
            weight="bold" if bold else "normal",
        )

    samples = next(iter(groups.values()))
    first, last = samples[0].left.seed, samples[-1].left.seed
    label(
        0.044,
        0.94,
        "GESTURE LIGHTING     /     "
        + {"dresser": "DRESSER CORNER", "corner": "CLOSET CORNER"}.get(
            mount, "CORNER CAMERAS"
        ),
        12,
        MUTED,
        bold=True,
    )
    label(
        0.956,
        0.94,
        f"Samples {first}–{last}   /   Chair ±{limits.chair_swivel:g}°   /   Elbow up to {limits.elbow_flexion:g}°",
        11,
        MUTED,
        align="right",
    )
    label(0.044, 0.865, "Which pointing gestures can both cameras see?", 23, bold=True)
    label(
        0.044,
        0.80,
        "Bold shows the share of all samples with both elbow and wrist visible. "
        "The smaller number shows the share within reach.",
        12,
        MUTED,
    )

    # Each lamp has its own group of three columns. Keep a gap between lamps
    # so the 'Either' column is visually paired with the two arms it combines.
    cells = []
    for row, (scenario, name) in enumerate(POSE_NAMES.items()):
        y = 0.61 - row * 0.096
        label(0.044, y, name, 12, bold=True)
        for column, (lamp, letter) in enumerate(LAMP_LABELS.items()):
            center = 0.308 + column * 0.263
            if row == 0:
                label(
                    center,
                    0.734,
                    f"{letter}   {lamp.capitalize()} lamp",
                    13,
                    bold=True,
                    align="center",
                )
            group = groups.get((scenario, lamp), [])
            for offset, side in enumerate((*SIDES, "either"), start=-1):
                x = center + offset * 0.081
                if row == 0:
                    label(x, 0.68, side.capitalize(), 11, MUTED, align="center")
                if not group:
                    label(x, y, "—", 13, MUTED, align="center")
                    continue

                trials = [arms.select(side) for arms in group]
                visible = sum(t.visible for t in trials) / len(trials)
                reachable = sum(t.reachable for t in trials) / len(trials)
                color = "white" if visible > 0.86 else INK
                box = Rectangle(
                    (x - 0.039, y - 0.045), 0.078, 0.09, facecolor=CELL_COLORS(visible)
                )
                panel.add_patch(box)
                label(
                    x, y + 0.013, f"{visible:.1%}", 13, color, bold=True, align="center"
                )
                label(x, y - 0.019, f"{reachable:.1%}", 10, color, align="center")
                cells.append((box, replay_sample(trials)))

    total = sum(map(len, groups.values()))
    visible_pairs = sum(
        arms.select("either").visible for group in groups.values() for arms in group
    )
    label(
        0.044,
        0.125,
        f"At least one arm worked in {visible_pairs:,} of {total:,} pose and lamp combinations "
        f"({visible_pairs / total:.1%}).",
        14,
        bold=True,
    )
    label(
        0.044,
        0.082,
        "Either counts each sample once, even if both arms work. "
        "A dash means there were no sample positions.",
        11,
        MUTED,
    )
    footer = (
        "Click a cell to replay a sample. Missed views appear first. Press V in the viewer to switch views."
        if interactive
        else "These results use ideal camera geometry and the simulated limits on movement."
    )
    label(0.044, 0.042, footer, 11, MUTED)

    def inspect(event):
        if event.inaxes != panel or event.button != 1:
            return
        for box, trial in cells:
            if box.contains(event)[0]:
                selection = Selection(
                    trial.scenario, trial.side, trial.lamp, trial.seed
                )
                viewer = create_pose_viewer(
                    generator, pair, selection, limits=limits, cameras=trial.reachable
                )
                viewer.show()
                break

    if interactive:
        figure.canvas.mpl_connect("button_press_event", inspect)
    return figure


def show_results(groups, generator, pair, limits, path=None, *, mount=None):
    """Keep exported charts free of interactive instructions."""
    figure = draw_results(
        groups, generator, pair, limits, interactive=path is None, mount=mount
    )
    if path is None:
        plt.show()
    else:
        figure.savefig(path, dpi=120)
        plt.close(figure)
