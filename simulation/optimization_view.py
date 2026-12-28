"""Compare mounts on fresh poses, then replay a matched example from any row."""

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from pointing import SIDES
from pose_view import POSE_NAMES, Selection, create_pose_viewer
from visualize import INK, MUTED, PAPER


BOTH = "#006D68"
ONE = "#9BC8DF"
NEITHER = "#E0E6EB"


def comparison_sample(scores):
    """Use one shared example so switching mounts changes only the camera pair."""
    current = scores[0]
    alternative = scores[1]
    # Prefer a recovered sightline. If neither setup gains a view, show a
    # blocked attempt or, for a perfect run, the first reachable arm.
    choices = (
        alternative.visible & ~current.visible,
        current.visible & ~alternative.visible,
        current.reachable & ~current.visible,
        current.reachable,
    )
    for mask in choices:
        if mask.any():
            row, arm = np.argwhere(mask)[0]
            scenario, seed, lamp = current.samples[row]
            return Selection(scenario, SIDES[arm], lamp, seed)
    return None


def draw_comparison(generator, scores, *, interactive=True):
    """Each color represents a disjoint outcome for one starting pose and lamp."""
    figure = plt.figure(figsize=(13.5, 8), facecolor=PAPER)
    figure.canvas.manager.set_window_title("Gesture Lighting · Camera placement")
    panel = figure.add_axes([0, 0, 1, 1])
    panel.set_axis_off()
    panel.set(xlim=(0, 1), ylim=(0, 1))

    def text(x, y, value, size=11, color=INK, bold=False, align="left"):
        panel.text(
            x,
            y,
            value,
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            va="center",
            ha=align,
        )

    original = scores[0]
    samples = original.samples
    text(0.04, 0.946, "GESTURE LIGHTING    /    CAMERA PLACEMENT", 11, MUTED, True)
    text(
        0.96,
        0.946,
        f"Samples {samples[0][1]}–{samples[-1][1]}    /    {len(samples):,} pose and lamp combinations",
        11,
        MUTED,
        align="right",
    )
    text(0.04, 0.87, "How often can you choose either arm?", 23, INK, True)
    text(
        0.04,
        0.806,
        "Each arm points separately from the same starting pose. Both cameras must see the elbow and wrist.",
        12,
        MUTED,
    )

    for x, color, caption in (
        (0.04, BOTH, "Both arms work"),
        (0.214, ONE, "One arm works"),
        (0.392, NEITHER, "Neither works"),
    ):
        panel.add_patch(Rectangle((x, 0.731), 0.014, 0.021, fc=color))
        text(x + 0.022, 0.741, caption, 10)
    for x, label in (
        (0.655, "Left"),
        (0.74, "Right"),
        (0.83, "Both"),
        (0.934, "At least one"),
    ):
        text(x, 0.741, label, 10, MUTED, True, "center")

    bands = []
    for index, score in enumerate(
        sorted(scores, key=lambda row: row.rank, reverse=True)
    ):
        y = 0.68 - index * 0.074
        band = Rectangle(
            (0.03, y - 0.034), 0.94, 0.068, fc="white" if index % 2 == 0 else PAPER
        )
        panel.add_patch(band)
        bands.append((band, score))
        text(0.042, y + 0.011, score.mount.name, 11, INK, True)
        height, spacing, _, tilt = score.mount.dimensions
        text(
            0.042,
            y - 0.014,
            f"{height:g} in high  ·  {spacing:g} in apart  ·  {tilt:g}° down",
            9,
            MUTED,
        )
        left, right, both, either = score.rates()
        start = 0.281
        for fraction, color in (
            (both, BOTH),
            (either - both, ONE),
            (1 - either, NEITHER),
        ):
            width = fraction * 0.31
            panel.add_patch(Rectangle((start, y - 0.012), width, 0.024, fc=color))
            start += width
        for x, rate, primary in (
            (0.655, left, False),
            (0.74, right, False),
            (0.83, both, True),
            (0.934, either, False),
        ):
            text(x, y, f"{rate:.1%}", 12, BOTH if primary else INK, primary, "center")

    # Reach is fixed across cameras. This upper bound separates placement
    # problems from targets the person can't point at with both arms.
    ceiling = original.reachable.all(axis=1).mean()
    text(
        0.04,
        0.098,
        f"Both arms can reach in {ceiling:.1%} of these samples, setting the upper limit for any camera placement.",
        11,
        INK,
        True,
    )
    selection = comparison_sample(scores)
    if interactive and selection:
        text(
            0.04,
            0.05,
            f"Click a row to replay sample {selection.seed}     /     {POSE_NAMES[selection.scenario]}     /     {selection.side.title()} arm → {selection.lamp} lamp",
            11,
            MUTED,
        )
    else:
        text(
            0.04,
            0.05,
            "The comparison uses separate samples from the settings search. Visibility is simulated with ideal cameras.",
            11,
            MUTED,
        )

    def replay(event):
        if event.inaxes is not panel or event.button != 1:
            return
        for band, score in bands:
            if band.contains(event)[0]:
                viewer = create_pose_viewer(
                    generator, score.mount.pair, selection, cameras=True
                )
                viewer.canvas.manager.set_window_title(
                    f"Gesture Lighting · {score.mount.name}"
                )
                viewer.show()
                break

    if interactive and selection:
        figure.canvas.mpl_connect("button_press_event", replay)
    return figure


def show_comparison(generator, scores, path=None):
    """Save a static comparison or open the clickable replay chart."""
    figure = draw_comparison(generator, scores, interactive=path is None)
    if path is None:
        plt.show()
    else:
        figure.savefig(path, dpi=110)
        plt.close(figure)
