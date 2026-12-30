"""Produces 3D/2D visualizations of room geometry and furniture placement, including lamp targets. Used to validate configurations."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import MultipleLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from field_view import COLORS as FIELD_COLORS, CoverageOverlay
from closet_view import draw_cable, draw_closet, draw_detail
from placement import DEFAULT_MOUNT, WALLS, load_camera_settings, place_cameras
from room import CONFIG, build_room, load_config


INK = "#18334A"
MUTED = "#506A7C"
PAPER = "#F6F8F9"
LAMP = "#C54B16"
LAMP_LABELS = {"dresser": "A", "bedside": "B", "standing": "C"}

# Group furniture by use. The numbers identify individual pieces in both views.
COLORS = {
    "desk": "#98C2EA",
    "desk_chair": "#98C2EA",
    "keyboard": "#BDB4E0",
    "bed": "#80CFBC",
    "nightstand": "#80CFBC",
    "box_storage": "#E7C89F",
    "dresser": "#E7C89F",
    "small_dresser": "#E7C89F",
}


def draw_plan(ax, room):
    """Project the floor and furniture onto the XY plane at a uniform scale."""
    width, depth, _ = room.floor.max(axis=0)

    # Matplotlib normally increases X to the right and Y upward. Reverse both
    # so the origin stays at the top right, just like the hand-drawn plan.
    ax.set_xlim(width + 3, -3)
    ax.set_ylim(depth + 3, -3)
    ax.set_aspect("equal")
    ax.xaxis.tick_top()
    ax.yaxis.tick_right()
    ax.set_xlabel("X  ·  inches")
    ax.set_ylabel("Y  ·  inches")
    ax.set_frame_on(False)

    # Clip the one-foot grid to the floor, including the diagonal entrance.
    floor = Polygon(room.floor[:, :2], facecolor="white", edgecolor=INK, linewidth=2)
    ax.add_patch(floor)

    ax.set_axisbelow("line")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(24))
        axis.set_minor_locator(MultipleLocator(12))
        axis.grid(which="both", color="#DDE5E9", linewidth=0.7)
        for tick in axis.get_major_ticks() + axis.get_minor_ticks():
            tick.gridline.set_clip_path(floor)

    for name, box in room.furniture.items():
        box_width, box_depth, _ = box.size
        footprint = Rectangle(
            box.origin[:2],
            box_width,
            box_depth,
            facecolor=COLORS[name],
            edgecolor=INK,
            zorder=3,
        )
        ax.add_patch(footprint)


def draw_room(ax, room, wall=None):
    """Draw the room shell and shaded furniture boxes without perspective distortion."""
    width, depth, _ = room.floor.max(axis=0)
    ax.set(xlim=(0, width), ylim=(0, depth), zlim=(0, room.height))
    ax.set_proj_type("ortho")

    # Match the physical lengths of the axes. Otherwise Matplotlib stretches
    # the room to fit its default plot shape, making the ceiling look too low.
    ax.set_box_aspect((width, depth, room.height), zoom=0.96)

    # Start with the selected wall at the back so the bar is easy to see.
    # Only the observer moves here. The floor plan always matches the sketch.
    azimuth = {
        "desk": 65,
        "left": 155,
        "bed": 245,
        "right": -25,
        "corner": 130,
        "dresser": 65,
    }
    ax.view_init(
        elev=28 if wall in ("corner", "dresser") else 41, azim=azimuth.get(wall, 65)
    )

    for axis, label in zip((ax.xaxis, ax.yaxis, ax.zaxis), "XYZ"):
        axis.set_label_text(f"{label}  ·  inches")
        axis.set_major_locator(MultipleLocator(24))
        axis.pane.set_visible(False)
    ax.grid(False)

    # Keep the transparent shell behind the furniture as the view rotates.
    floor = Poly3DCollection([room.floor], facecolors="white", edgecolors=INK, zorder=0)
    walls = Poly3DCollection(
        room.walls,
        facecolors="#6E9DB21A",
        edgecolors="#6E94A67A",
        linewidths=0.8,
        zorder=1,
    )
    ax.add_collection3d(floor)
    ax.add_collection3d(walls)

    # Box.vertices lists the bottom corners first, then the matching top four.
    # Connect each bottom edge to its top edge to form a side of the box.
    face_indices = [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ]
    brightness = [0.62, 1.0, 0.84, 0.72, 0.84, 0.72]
    faces = []
    colors = []

    # One collection lets Matplotlib sort faces across neighboring boxes.
    for name, box in room.furniture.items():
        faces.extend(box.vertices[face_indices])
        base_color = np.array(to_rgb(COLORS[name]))
        colors.extend(base_color * shade for shade in brightness)

    furniture = Poly3DCollection(
        faces, facecolors=colors, edgecolors=INK, linewidths=0.7, zorder=2
    )
    ax.add_collection3d(furniture)


def draw_markers(ax, room, furniture_ids, is_3d, corner=False):
    """Place furniture numbers and lamp letters at their model coordinates."""
    for name, box in room.furniture.items():
        if name not in furniture_ids:
            continue
        # Start in the middle of the top face. On a lamp stand, move the
        # number toward the free end so the two markers stay distinguishable.
        center = box.vertices[4:].mean(axis=0)
        if name == "desk" and is_3d:
            # The chair back hides the middle of the desk at the starting angle.
            center[0] += box.size[0] * (-0.25 if corner else 0.24)

        if name in ("dresser", "nightstand"):
            target = room.lamps["dresser" if name == "dresser" else "bedside"]
            direction = 1 if target[0] < center[0] else -1
            center[0] += direction * box.size[0] * 0.26

        if corner and name == "box_storage" and not is_3d:
            center[0] -= box.size[0] * 0.24

        position = center if is_3d else center[:2]
        ax.text(
            *position,
            str(furniture_ids[name]),
            ha="center",
            va="center",
            color=INK,
            weight="bold",
            fontsize=10,
            zorder=4,
        )

    for name, target in room.lamps.items():
        letter = LAMP_LABELS[name]
        x, y, height = target

        if is_3d:
            # Draw the height guide from the supporting surface. The standing
            # lamp starts at floor level, while the other two sit on furniture.
            support = {"dresser": "dresser", "bedside": "nightstand"}.get(name)
            base = room.furniture[support].upper[2] if support else 0
            ax.plot([x, x], [y, y], [base, height], color=LAMP, ls="--", lw=1, zorder=3)

        position = target if is_3d else target[:2]
        ax.text(
            *position,
            letter,
            ha="center",
            va="center",
            color="white",
            weight="bold",
            fontsize=9,
            zorder=5,
            bbox=dict(boxstyle="circle,pad=0.4", fc=LAMP, ec="white", lw=1.5),
        )


def draw_cameras(ax, pair, is_3d, bar_color="#006D68"):
    """Mark each lens center and show the direction it faces."""
    artists = []
    cameras = (pair.left, pair.right)
    positions = np.array([camera.position for camera in cameras])

    # The two independently aimed webcams sit on separate brackets.
    # Only the parallel mounts share a physical bar between the lenses.
    dimensions = 3 if is_3d else 2
    separate = not np.allclose(pair.left.rotation, pair.right.rotation)
    if not separate:
        artists.extend(
            ax.plot(*positions[:, :dimensions].T, color=bar_color, lw=3, zorder=6)
        )

    for label, camera in zip(("L", "R"), cameras):
        # Give the two independent mounts the same colors as their fields
        # of view. The longer arrows make their different aims easy to see.
        if separate:
            bar_color = FIELD_COLORS["left" if label == "L" else "right"]
        direction = (52 if separate else 12) * camera.rotation[2]
        tip = camera.position + direction

        if is_3d:
            arrow = ax.quiver(
                *camera.position,
                *direction,
                color=bar_color,
                lw=2,
                zorder=7,
                arrow_length_ratio=0.18 if separate else 0.3,
            )
        else:
            arrow = ax.annotate(
                "",
                xy=tip[:2],
                xytext=camera.position[:2],
                zorder=7,
                arrowprops=dict(arrowstyle="-|>", color=bar_color, lw=2),
            )

        marker = ax.text(
            *camera.position[:dimensions],
            label,
            ha="center",
            va="center",
            color="white",
            weight="bold",
            fontsize=12 if separate else 8,
            bbox=dict(boxstyle="round,pad=0.35", fc=bar_color, ec="white"),
            clip_on=False,
            zorder=8,
        )
        artists.extend((arrow, marker))
    return artists


def draw_split_key(fig, room, pair):
    """Report the actual optical centers and aim of the two simulated C270s."""
    panel = fig.add_axes([0.68, 0.095, 0.30, 0.755])
    panel.set_axis_off()
    panel.set_navigate(False)
    panel.set(xlim=(0, 1), ylim=(0, 1))

    def label(x, y, text, size=10, color=INK, bold=False):
        panel.text(
            x,
            y,
            text,
            fontsize=size,
            color=color,
            va="center",
            weight="bold" if bold else "normal",
        )

    label(0, 0.94, "Proposed lens positions", 14, bold=True)
    label(0, 0.88, "X, Y, Z in inches from the dresser corner", 10, MUTED)
    for side, name, y in (
        ("right", "Closet corner", 0.775),
        ("left", "Entrance recess", 0.465),
    ):
        camera = getattr(pair, side)
        x, depth, height = camera.position
        forward = camera.rotation[2]
        tilt = -np.degrees(np.arcsin(forward[2]))
        # Use the inward wall normal as the horizontal reference so a
        # person at each bracket can aim toward the desk or the bed.
        turn = np.degrees(np.arctan2(forward[1], -forward[0]))
        toward = "bed" if turn > 0 else "desk"
        color = FIELD_COLORS[side]
        panel.text(
            0.05,
            y,
            side[0].upper(),
            color="white",
            weight="bold",
            fontsize=12,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.35", fc=color, ec="none"),
        )
        label(0.13, y, name, 13, bold=True)
        label(0.13, y - 0.069, f"({x:g}, {depth:g}, {height:g})", 11, MUTED)
        label(
            0.13,
            y - 0.136,
            f"{abs(turn):.0f}° toward {toward}   /   {tilt:.0f}° down",
            11,
        )
        # Use the back wall as the datum for the entrance, since the
        # angled cut at that corner is still an estimate.
        offset = depth if side == "right" else room.floor[:, 1].max() - depth
        wall = "desk" if side == "right" else "back"
        label(0.13, y - 0.192, f"{offset:g} in from the {wall} wall", 10, MUTED)
        panel.axhline(y - 0.245, color="#D3DFE5")
    label(0, 0.161, "Aim from straight out of each wall.", 10, bold=True)
    label(0, 0.096, "Lens centers sit 3 in off the left walls.", 10, MUTED)
    label(0, 0.035, "The entrance outline is approximate.", 10, MUTED)
    return panel


def draw_key(fig, room, furniture_ids):
    """Keep labels and measurements readable even when the room rotates."""
    panel = fig.add_axes([0.69, 0.08, 0.29, 0.81])
    panel.set_axis_off()
    panel.set_navigate(False)

    def row(y, label, name, values, color):
        """Align each marker with its name and measurements in the side panel."""
        panel.text(
            0.05,
            y,
            label,
            ha="center",
            va="center",
            weight="bold",
            color="white" if color == LAMP else INK,
            fontsize=9,
            bbox=dict(boxstyle="circle,pad=0.36", fc=color, ec="none"),
        )
        panel.text(0.11, y, name.replace("_", " ").capitalize(), color=INK, va="center")
        panel.text(0.96, y, values, color=MUTED, va="center", ha="right", fontsize=9)

    panel.text(0.01, 0.94, "Furniture", color=INK, weight="bold", fontsize=13)
    panel.text(0.96, 0.94, "W × D × H   (in)", color=MUTED, ha="right", fontsize=9)

    for index, name in enumerate(sorted(furniture_ids, key=furniture_ids.get)):
        dimensions = " × ".join(f"{length:g}" for length in room.furniture[name].size)
        row(
            0.87 - index * 0.066,
            str(furniture_ids[name]),
            name,
            dimensions,
            COLORS[name],
        )

    panel.axhline(0.35, color="#D3DFE5")
    panel.text(0.01, 0.29, "Lamp targets", color=INK, weight="bold", fontsize=13)
    panel.text(0.96, 0.29, "X, Y, Z   (in)", color=MUTED, ha="right", fontsize=9)

    for index, name in enumerate(room.lamps):
        letter = LAMP_LABELS[name]
        coordinates = ", ".join(f"{value:g}" for value in room.lamps[name])
        row(0.21 - index * 0.072, letter, name, coordinates, LAMP)

    return panel


def create_viewer(
    config,
    initial_view="3d",
    interactive=True,
    wall=None,
    settings=None,
    show_fov=False,
    slice_height=40,
):
    """Build both views once so switching to the plan preserves the 3D rotation."""
    if initial_view == "detail":
        wall = "corner"

    if show_fov and (not wall or initial_view == "detail"):
        raise ValueError("Field of view needs a camera pair in the room or plan view")

    room = build_room(config)
    furniture_ids = {name: item["id"] for name, item in config["furniture"].items()}

    pair = None
    split = wall == "split"
    if split:
        # Share the camera model with the accuracy study, including the
        # conversion from the advertised diagonal field of view.
        from c270_study import make_pair

        pair = make_pair(room, "split")
    elif wall:
        if settings is None:
            settings = load_camera_settings()
        pair = place_cameras(room, wall, settings)

    fig = plt.figure(figsize=(12, 7.6), facecolor=PAPER)
    fig.canvas.manager.set_window_title("Gesture Lighting")
    fig.text(
        0.05,
        0.93,
        "GESTURE LIGHTING    /    ROOM GEOMETRY",
        color=MUTED,
        fontsize=9,
        weight="bold",
    )
    title = fig.text(0.05, 0.866, "", color=INK, fontsize=21, weight="bold")

    summary = ""
    if split:
        summary = (
            f"Logitech C270    /    {pair.left.width_px} × {pair.left.height_px}    /    "
            f"{pair.left.horizontal_fov_deg:.1f}° horizontal    /    {pair.left.vertical_fov_deg:.1f}° vertical"
        )
        fig.canvas.manager.set_window_title("Gesture Lighting · C270 placement")
    elif pair:
        location = {"corner": "Desk / closet corner", "dresser": "Dresser corner"}.get(
            wall, f"{wall.capitalize()} wall"
        )
        summary = (
            f"{location}    /    {pair.baseline:g} in apart    /    "
            f"{pair.left.position[2]:g} in high    /    {pair.tilt_deg:.1f}° down"
        )

        print(
            f"{summary}    /    {room.height - pair.left.position[2]:g} in to ceiling"
        )
        print(f"Lens centers (in)    L {pair.left.position}    R {pair.right.position}")

    status = fig.text(
        0.97, 0.93, summary, ha="right", fontsize=9, weight="bold", color="#006D68"
    )
    if interactive:
        footer = "1   3D view    /    2   Floor plan    /    3   All walls    /    Drag to rotate"
    elif initial_view == "plan":
        footer = "Grid spacing   12 in     /     Origin   upper right"
    else:
        footer = "Orthographic projection     /     Measurements in inches"

    if wall == "corner":
        if interactive:
            footer = "1   Room    /    2   Plan    /    3   Compare    /    4   Corner detail    /    Pink   Cable"
        else:
            footer = "Teal   Camera bar     /     Pink   Proposed cable route     /     Lens centers in inches"

    if not interactive and initial_view == "detail":
        footer = "Teal   Stereo bar     /     Pink   Cable on solid wall     /     Camera housings and bracket illustrative"

    if split:
        footer = (
            "1   3D view    /    2   Floor plan    /    Drag to rotate"
            if interactive
            else "Arrows show where each camera points"
        )
    if config.get("estimates"):
        footer += "    /    Estimated dimensions"

    if interactive and pair:
        footer += "    /    5   Field of view"

    instructions = fig.text(0.05, 0.035, footer, color=MUTED, fontsize=10)
    coverage_hint = "Blue and orange   Image boundaries     /     Green   Shared slice"
    if initial_view == "plan":
        coverage_hint = (
            "Grid spacing   12 in    /    Furniture outlines show location only"
        )
    if interactive:
        coverage_hint = "1   3D    /    2   Plan    /    5   Hide coverage    /    [  ]   Lower or raise slice by 1 in"

    scene = fig.add_axes(
        [0.01, 0.075, 0.66, 0.80], projection="3d", computed_zorder=False
    )
    plan = fig.add_axes([0.06, 0.12, 0.56, 0.675])
    draw_room(scene, room, wall)
    draw_plan(plan, room)
    if split:
        scene.view_init(elev=25, azim=210)
        scene.set_box_aspect([*room.floor[:, :2].max(axis=0), room.height], zoom=1.07)
        legend = draw_split_key(fig, room, pair)
    else:
        legend = draw_key(fig, room, furniture_ids)

    draw_closet(scene, room, True)
    draw_closet(plan, room, False)

    # Cache the artists so switching layouts preserves the current viewing angle.
    mount_artists = []
    comparison_artists = []
    if wall == "corner":
        mount_artists.extend(draw_cable(scene, room, pair))
        detail = fig.add_axes(
            [0.01, 0.075, 0.66, 0.80], projection="3d", computed_zorder=False
        )
        detail.set_facecolor(PAPER)
        detail_key = fig.add_axes([0.69, 0.08, 0.29, 0.81])
        draw_detail(detail, detail_key, room, pair)

    for ax in (scene, plan):
        ax.set_facecolor(PAPER)
        ax.tick_params(labelsize=8, colors=MUTED)
        draw_markers(
            ax,
            room,
            {} if split else furniture_ids,
            is_3d=ax is scene,
            corner=wall == "corner",
        )
        if pair:
            mount_artists.extend(draw_cameras(ax, pair, is_3d=ax is scene))

    # Initialize on demand so room-only views incur no clipping work.
    coverage = None

    def coverage_visible():
        """The summary and both overlays always share the same visibility."""
        return coverage is not None and coverage.panel.get_visible()

    def toggle_coverage():
        """Compare one pair at a time, returning from the detail view if necessary."""
        nonlocal coverage
        if not status.get_visible():
            toggle_walls()
        if wall == "corner" and detail.get_visible():
            show_view("3d")

        enabled = not coverage_visible()
        if coverage is None:
            coverage = CoverageOverlay(scene, plan, room, pair, slice_height)

        coverage.set_visible(enabled)
        instructions.set_text(coverage_hint if enabled else footer)
        show_view("3d" if scene.get_visible() else "plan")

    def toggle_walls():
        """Keep both views in sync without resetting the viewing angle."""
        if not comparison_artists:
            colors = {
                "desk": "#006D68",
                "left": "#3655A4",
                "bed": "#A53761",
                "right": "#7543A4",
            }
            options = settings if settings is not None else load_camera_settings()
            try:
                pairs = {}
                for name in WALLS:
                    if (name, wall) in (("left", "corner"), ("right", "dresser")):
                        pairs[wall] = pair
                        colors[wall] = colors[name]
                    else:
                        pairs[name] = place_cameras(room, name, options)
            except ValueError as error:
                status.set_text(str(error))
                return

            for index, (name, candidate) in enumerate(pairs.items()):
                color = colors[name]
                for ax in (scene, plan):
                    comparison_artists.extend(
                        draw_cameras(ax, candidate, ax is scene, color)
                    )
                label = fig.text(
                    0.61 + index * 0.1,
                    0.93,
                    name.capitalize(),
                    color=color,
                    fontsize=10,
                    weight="bold",
                    ha="center",
                )
                comparison_artists.append(label)

        show_all = status.get_visible()
        status.set_visible(not show_all)
        for artist in mount_artists:
            artist.set_visible(not show_all)
        for artist in comparison_artists:
            artist.set_visible(show_all)

    def show_view(view):
        """Only the visible axes should respond to mouse navigation."""
        scene.set_visible(view == "3d")
        plan.set_visible(view == "plan")
        legend.set_visible(view != "detail" and not coverage_visible())
        if wall == "corner":
            detail.set_visible(view == "detail")
            detail_key.set_visible(view == "detail")

        titles = {"3d": "Room in 3D", "plan": "Floor plan", "detail": "Corner mount"}
        if split:
            titles.update(
                {"3d": "C270 placement in 3D", "plan": "C270 placement from above"}
            )
        if coverage_visible():
            titles.update({"3d": "Camera fields of view", "plan": "Stereo coverage"})
        title.set_text(titles[view])

    def on_key(event):
        """Switch views without changing the underlying geometry."""
        # The all-walls comparison assumes a single parallel stereo bar.
        if split and event.key == "3":
            return
        # Comparing mounts or inspecting the bracket hides the current slice.
        if coverage_visible() and (
            event.key == "3" or (event.key == "4" and wall == "corner")
        ):
            toggle_coverage()

        if event.key == "5" and pair:
            toggle_coverage()
        elif event.key in ("[", "]") and coverage_visible():
            step = 1 if event.key == "]" else -1
            coverage.set_height(np.clip(coverage.height + step, 0, room.height))
        elif event.key in ("1", "2"):
            show_view("3d" if event.key == "1" else "plan")
        elif event.key == "3":
            if wall == "corner" and detail.get_visible():
                show_view("3d")
            toggle_walls()
        elif event.key == "4" and wall == "corner":
            if not status.get_visible():
                toggle_walls()
            show_view("detail")
        else:
            return
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("key_press_event", on_key)
    show_view(initial_view)
    if show_fov:
        toggle_coverage()
    return fig


def main():
    """Open the interactive viewer or export the selected view as an image."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", action="store_true", help="Use the synthetic room")
    parser.add_argument("--view", choices=["3d", "plan", "detail"], default="3d")
    parser.add_argument(
        "--save", type=Path, help="Write an image instead of opening a window"
    )
    parser.add_argument(
        "--wall",
        choices=(*WALLS, "corner", "dresser", "split"),
        help="Choose a stereo bar location or split for the two C270 brackets",
    )
    parser.add_argument(
        "--corner-spacing",
        type=float,
        metavar="INCHES",
        help="Compare a different lens spacing at the same door overhang",
    )
    parser.add_argument("--fov", action="store_true", help="Show camera fields of view")
    parser.add_argument(
        "--slice-height",
        type=float,
        metavar="INCHES",
        help="Show coverage at this height above the floor",
    )
    args = parser.parse_args()

    if args.corner_spacing is not None or args.view == "detail":
        if args.wall not in (None, "corner"):
            parser.error("Corner settings require --wall corner")
        args.wall = "corner"

    show_fov = args.fov or args.slice_height is not None
    if show_fov and args.view == "detail":
        parser.error("Choose the 3D room or plan for field of view")

    path, config = load_config(args.example)
    if show_fov and not args.wall:
        args.wall = DEFAULT_MOUNT

    if args.slice_height is not None:
        ceiling = config["room"]["approximate_ceiling_height"]
        if not 0 <= args.slice_height <= ceiling:
            parser.error(f"Slice height must be between 0 and {ceiling:g} inches")
    print(f"Viewing {path.relative_to(CONFIG.parent)}")
    settings = None
    if args.wall != "split" and (args.wall or args.example):
        settings = load_camera_settings(args.example)
    if args.corner_spacing is not None:
        settings["corner"]["baseline_in"] = args.corner_spacing

    figure = create_viewer(
        config,
        args.view,
        interactive=args.save is None,
        wall=args.wall,
        settings=settings,
        show_fov=show_fov,
        slice_height=40 if args.slice_height is None else args.slice_height,
    )

    if args.save:
        figure.savefig(args.save, dpi=160)
        plt.close(figure)
    else:
        plt.show()


if __name__ == "__main__":
    main()
