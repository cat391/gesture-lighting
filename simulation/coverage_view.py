"""Interactive comparison of stereo coverage by room area and camera setting."""

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.patches import Polygon, Rectangle
import numpy as np

from placement import place_cameras


INK = "#18334A"
MUTED = "#506A7C"
PAPER = "#F6F8F9"
HIGHLIGHT = "#2462B9"
MAP_COLORS = ["#BC4051", "#E69B29", "#168575"]
SCALE = LinearSegmentedColormap.from_list("shared", ["#F9D5D3", "#FAEBC1", "#146F64"])
MODES = {
    "1": ("default", "Mounts"),
    "2": ("horizontal_fov_deg", "Field of view"),
    "3": ("baseline_in", "Spacing"),
    "4": ("height_in", "Height"),
}


def draw_map(ax, room, zone, counts, step, pair):
    """Place every sample at its measured XY position with the desk wall on top."""
    ax.clear()
    width, depth = room.floor[:, :2].max(axis=0)
    ax.set(xlim=(-2, width + 2), ylim=(-2, depth + 2), aspect="equal")
    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set_axis_off()

    boundary = Polygon(room.floor[:, :2], facecolor="white", edgecolor=INK, lw=1.4)
    ax.add_patch(boundary)

    # Empty cells are transparent so the selected sampling region stands out.
    # Plot one image instead of thousands of separate square markers.
    if counts is not None and len(counts):
        columns, rows = np.ceil([width / step, depth / step]).astype(int)
        image = np.full((rows, columns), np.nan)
        x, y = np.floor(zone.points[:, :2] / step).astype(int).T
        image[y, x] = counts

        raster = ax.imshow(
            image,
            extent=(0, columns * step, 0, rows * step),
            origin="lower",
            interpolation="nearest",
            cmap=ListedColormap(MAP_COLORS),
            vmin=0,
            vmax=2,
            zorder=1.1,
        )
        raster.set_clip_path(boundary)

    if pair:
        # Draw the bar in plan coordinates so the direction of the blind
        # region is easy to compare with the physical installation.
        lenses = np.array([pair.left.position, pair.right.position])
        ax.plot(*lenses[:, :2].T, color=INK, marker="o", lw=3, mec="white", zorder=4)

    for name, box in room.furniture.items():
        ax.add_patch(
            Rectangle(
                box.origin[:2],
                *box.size[:2],
                facecolor="none",
                edgecolor=INK,
                lw=0.9,
                zorder=2,
            )
        )
        if name in ("bed", "desk"):
            center = box.origin[:2] + np.array(box.size[:2]) / 2
            ax.text(
                *center,
                name.upper(),
                ha="center",
                va="center",
                fontsize=8,
                color=INK,
                weight="bold",
                bbox=dict(fc=PAPER, ec="none", alpha=0.85, pad=2),
            )


def create_comparison(
    room,
    zones,
    trials,
    step,
    mode="1",
    wall=None,
    selected_zone="Whole room",
    interactive=True,
):
    """Select a cell to inspect its map. Keys 2–4 follow the selected mount."""
    defaults = [trial for trial in trials if trial.variable == "default"]
    selected = next((trial for trial in defaults if trial.wall == wall), defaults[0])
    zone = next(zone for zone in zones if zone.name == selected_zone)

    fig = plt.figure(figsize=(13.6, 7.2), facecolor=PAPER)
    fig.canvas.manager.set_window_title("Gesture Lighting · Coverage comparison")
    fig.text(
        0.046,
        0.922,
        "GESTURE LIGHTING    /    CAMERA ANALYSIS",
        weight="bold",
        fontsize=9,
        color=MUTED,
    )
    title = fig.text(0.045, 0.84, "", weight="bold", fontsize=21, color=INK)
    subtitle = fig.text(0.046, 0.78, "", fontsize=10, color=MUTED)

    table = fig.add_axes([0.136, 0.292, 0.454, 0.377])
    plan = fig.add_axes([0.64, 0.29, 0.32, 0.45])
    map_title = fig.text(
        0.80, 0.785, "", ha="center", color=INK, fontsize=14, weight="bold"
    )
    result = fig.text(0.80, 0.213, "", ha="center", color=INK, fontsize=10)
    note = fig.text(0.046, 0.215, "", color=MUTED, fontsize=9.5)

    for index, label in enumerate(["Neither", "One", "Both"]):
        fig.text(
            0.682 + index * 0.092, 0.267, "■", color=MAP_COLORS[index], fontsize=12
        )
        fig.text(0.698 + index * 0.092, 0.267, label, color=INK, fontsize=9)

    fig.text(
        0.046,
        0.133,
        "Each cell shows the share of sample points in both frames. "
        "The model ignores obstructions and arm movement.",
        color=MUTED,
        fontsize=10,
    )
    hint = "Click a cell for its map     /     1   Mounts     2   Field of view     3   Spacing     4   Height"
    if not interactive:
        hint = f"Grid spacing   {step:g} in     /     Bed positions use the half of the mattress nearest the headboard."
    fig.text(0.046, 0.055, hint, color=INK, weight="bold", fontsize=10)

    def rows():
        """Keep the comparison order stable when a mounting option is invalid."""
        if mode == "1":
            return defaults
        variable = MODES[mode][0]
        return [
            row
            for row in trials
            if row.wall == selected.wall and row.variable == variable
        ]

    def redraw():
        """Update the table, outlined selection and floor map together."""
        candidates = rows()
        table.clear()
        title.set_text(
            "Shared camera coverage"
            if mode == "1"
            else f"{selected.wall.capitalize()} mount · {MODES[mode][1].lower()}"
        )
        subtitle.set_text(
            "Column heights are measured from the floor. The whole-room column includes furniture."
        )

        values = np.array([[row.shared(item) for item in zones] for row in candidates])
        table.imshow(values, cmap=SCALE, norm=Normalize(0, 1), aspect="auto")
        table.set_facecolor("#E0E7EC")
        table.set_xticks(
            range(len(zones)), [f"{item.name}\n{item.height:g} in" for item in zones]
        )
        labels = [
            row.wall.capitalize()
            if mode == "1"
            else f"{row.value:g}" + ("°" if mode == "2" else " in")
            for row in candidates
        ]
        table.set_yticks(range(len(candidates)), labels)
        table.xaxis.tick_top()
        table.tick_params(length=0, pad=8, colors=INK, labelsize=9)
        table.spines[:].set_visible(False)

        for (row, column), value in np.ndenumerate(values):
            label = "—" if np.isnan(value) else f"{value:.1%}"
            table.text(
                column,
                row,
                label,
                ha="center",
                va="center",
                fontsize=10,
                color="white" if value >= 0.82 else INK,
                weight="bold",
            )
            active = candidates[row] is selected and zones[column] is zone
            table.add_patch(
                Rectangle(
                    (column - 0.5, row - 0.5), 1, 1, fill=False, edgecolor=PAPER, lw=2
                )
            )
            if active:
                table.add_patch(
                    Rectangle(
                        (column - 0.47, row - 0.45),
                        0.94,
                        0.9,
                        fill=False,
                        edgecolor=HIGHLIGHT,
                        lw=2.6,
                        zorder=4,
                    )
                )

        row_index = next(i for i, row in enumerate(candidates) if row is selected)
        map_title.set_text(f"{labels[row_index]}  /  {zone.name}")
        counts = selected.counts.get(zone.name)
        pair = (
            None
            if selected.error
            else place_cameras(room, selected.wall, selected.settings)
        )
        draw_map(plan, room, zone, counts, step, pair)

        if selected.error:
            result.set_text("Mount does not fit")
            note.set_text(selected.error)
        elif not len(counts):
            result.set_text("No sample points")
            note.set_text("This configuration has no samples in the selected zone.")
        else:
            both = np.count_nonzero(counts == 2)
            result.set_text(f"{both:,} of {len(counts):,} points in both frames")
            notes = {
                "1": "Each mount uses its configured height, spacing and aim.",
                "2": "Resolution stays fixed as the field of view changes.",
                "3": "Keeping door overhang fixed also changes camera direction."
                if selected.wall == "corner"
                else "Both lenses move equally far from the center of the bar.",
                "4": "The corner mount keeps a fixed tilt."
                if selected.wall == "corner"
                else "Tilt changes to preserve the configured aim height.",
            }
            message = notes[mode]
            if np.isnan(values).any():
                message += "   — = unavailable"
            note.set_text(message)
        fig.canvas.draw_idle()

    def select_cell(event):
        """Show the zone and placement under the clicked cell."""
        nonlocal zone, selected
        if (
            event.inaxes is table
            and event.button == 1
            and not table.get_navigate_mode()
        ):
            row = int(event.ydata + 0.5)
            column = int(event.xdata + 0.5)
            if row < len(rows()) and column < len(zones):
                selected = rows()[row]
                zone = zones[column]
                redraw()

    def switch_mode(new_mode):
        """Start a parameter comparison at the setting nearest the current mount default."""
        nonlocal selected, mode
        mode = new_mode
        if mode == "1":
            selected = next(row for row in defaults if row.wall == selected.wall)
        else:
            default = next(row for row in defaults if row.wall == selected.wall)
            options = default.settings
            if mode == "2":
                value = options["horizontal_fov_deg"]
            elif mode == "3":
                value = (options["corner"] if selected.wall == "corner" else options)[
                    "baseline_in"
                ]
            elif selected.wall == "corner":
                value = room.closet.height + options["corner"]["height_above_doors_in"]
            else:
                value = options["height_in"]
            selected = min(rows(), key=lambda row: abs(row.value - value))
        redraw()

    def on_key(event):
        """Ignore unrelated Matplotlib toolbar shortcuts."""
        if event.key in MODES:
            switch_mode(event.key)

    fig.canvas.mpl_connect("button_press_event", select_cell)
    fig.canvas.mpl_connect("key_press_event", on_key)
    switch_mode(mode)
    return fig
