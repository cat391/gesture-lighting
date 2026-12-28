"""Click a room point and inspect where it projects in the two camera images.

Run from the repository root with .venv/bin/python simulation/project.py.
Use --point X Y Z for a specific position in inches or --example for sample
data. Left-click the plan to move the point, and press [ or ] to change its
height by one inch. Use --save PATH to export a still instead of a window.

The drawings give geometric context only. A point in frame can still be
hidden by a person or furniture. Exports can contain private room dimensions.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from closet_view import draw_closet
from frustum import clip_polygon, inside_frame
from placement import WALLS, load_camera_settings, place_cameras
from room import build_room, load_config
from visualize import COLORS, INK, MUTED, PAPER, draw_cameras, draw_plan


POINT_COLOR = "#BF2858"


def draw_camera_image(ax, camera, room):
    """Project the room shell and furniture once, leaving the probe free to move."""
    width, height = camera.width_px, camera.height_px
    ax.set(xlim=(0, width), ylim=(height, 0), aspect="equal", facecolor="#E7EDF2")
    ax.set_xticks(np.linspace(0, width, 5))
    ax.set_yticks(np.linspace(0, height, 5))
    ax.tick_params(labelsize=8, colors=MUTED)

    # Clip faces before dividing by depth. Otherwise a corner behind the
    # camera could flip across the image and draw a line through the room.
    forward = camera.rotation[2]
    near_plane = camera.position + 0.01 * forward
    faces = []

    def add_face(vertices, color):
        clipped = clip_polygon(vertices, near_plane, forward)
        clipped = inside_frame(clipped, camera)
        if len(clipped) >= 3:
            projection = camera.project(clipped)
            faces.append((projection.depth_in.mean(), projection.pixels, color))

    for wall in room.walls:
        add_face(wall, "#FAFBFC")

    # Keep the room shell behind the furniture. A nearby wall can span
    # the entire image even when its average depth is less than a distant bed.
    walls = faces
    faces = []

    for name, box in room.furniture.items():
        # Join matching edges of the lower and upper faces. Only exterior
        # faces facing the camera are needed for the diagram.
        bottom, top = np.split(box.vertices, 2)
        center = np.mean(box.vertices, axis=0)
        sides = [[bottom[i - 1], bottom[i], top[i], top[i - 1]] for i in range(4)]
        for face in (bottom, top, *sides):
            face_center = np.mean(face, axis=0)
            outward = face_center - center
            if np.dot(outward, camera.position - face_center) > 0:
                add_face(np.asarray(face), COLORS[name])

    # Draw distant shapes first. This is a schematic, not an occlusion test.
    for _, pixels, color in walls + sorted(
        faces, key=lambda face: face[0], reverse=True
    ):
        ax.add_patch(Polygon(pixels, facecolor=color, edgecolor=MUTED, lw=0.8))

    ax.axvline(width / 2, color=MUTED, alpha=0.35, ls="--", lw=0.8)
    ax.axhline(height / 2, color=MUTED, alpha=0.35, ls="--", lw=0.8)


def create_projection_view(room, pair, point, interactive=True):
    """Link the room plan and two image planes to one movable 3D point."""
    position = np.array(point, dtype=float, copy=True)
    if not room.contains(position):
        raise ValueError("Choose a point inside the room")

    figure = plt.figure(figsize=(12, 7.8), facecolor=PAPER)
    figure.canvas.manager.set_window_title("Gesture Lighting · Point projection")
    figure.text(
        0.05,
        0.94,
        "GESTURE LIGHTING    /    STEREO PROJECTION",
        color=MUTED,
        fontsize=9,
        weight="bold",
    )
    figure.text(
        0.05, 0.87, "One point, two views", color=INK, fontsize=20, weight="bold"
    )
    coordinates = figure.text(0.05, 0.81, "", color=MUTED, fontsize=11)

    plan = figure.add_axes([0.05, 0.24, 0.415, 0.50])
    draw_plan(plan, room)
    draw_closet(plan, room, False)
    draw_cameras(plan, pair, False)
    plan.tick_params(labelsize=8, colors=MUTED)

    def marker(ax):
        """Use the same point symbol in room space and pixel space."""
        return ax.plot(
            [], [], "o", ms=11, color=POINT_COLOR, mec="white", mew=1.8, zorder=10
        )[0]

    plan_marker = marker(plan)
    report = figure.text(0.05, 0.135, "", fontsize=12, weight="bold", color=INK)
    caption = figure.text(0.05, 0.09, "", fontsize=10, color=MUTED)

    images = []
    for label, camera, bottom in [
        ("Left", pair.left, 0.55),
        ("Right", pair.right, 0.085),
    ]:
        ax = figure.add_axes([0.555, bottom, 0.415, 0.36])
        draw_camera_image(ax, camera, room)
        ax.set_title(label + " camera", loc="left", weight="bold", color=INK, pad=10)
        readout = ax.set_title("", loc="right", fontsize=10, pad=10)
        images.append((camera, marker(ax), readout))

    def update():
        """Move the probe and recompute its two continuous image coordinates."""
        x, y, z = position
        coordinates.set_text(f"Room point    ({x:g}, {y:g}, {z:g}) in")
        plan_marker.set_data([x], [y])
        projected = []

        for camera, dot, readout in images:
            result = camera.project(position)
            projected.append(result)
            dot.set_visible(bool(result.in_frame))
            readout.set_color(INK if result.in_frame else POINT_COLOR)

            if not np.isfinite(result.pixels).all():
                readout.set_text("On or behind camera plane")
                continue

            u, v = result.pixels
            dot.set_data([u], [v])
            status = "" if result.in_frame else "Outside   "
            readout.set_text(f"{status}({u:.1f}, {v:.1f}) px")

        left, right = projected
        if left.in_frame and right.in_frame:
            # In a parallel pair the image rows match. The horizontal
            # difference, or disparity, gets smaller as the point moves away.
            disparity = left.pixels[0] - right.pixels[0]
            report.set_text(f"Horizontal disparity    {disparity:.1f} px")
            caption.set_text(f"Forward depth    {left.depth_in:.1f} in")
        else:
            report.set_text("No stereo match")
            caption.set_text("The point must be inside both images.")

        figure.canvas.draw_idle()

    def move_point(event):
        """Ignore clicks outside the floor and during toolbar navigation."""
        if event.inaxes is not plan or event.button != 1 or plan.get_navigate_mode():
            return
        candidate = [round(event.xdata, 1), round(event.ydata, 1), position[2]]
        if room.contains(candidate):
            position[:] = candidate
            update()

    def change_height(event):
        """Keep the point between the floor and ceiling as its height changes."""
        if event.key in ("[", "]"):
            step = 1 if event.key == "]" else -1
            position[2] = np.clip(position[2] + step, 0, room.height)
            update()

    if interactive:
        figure.canvas.mpl_connect("button_press_event", move_point)
        figure.canvas.mpl_connect("key_press_event", change_height)
        hint = "Click the plan to move    /    [  ]   Adjust height"
    else:
        hint = "Image coordinates start at the upper left."

    figure.text(0.05, 0.035, hint, color=MUTED, fontsize=9)
    figure.text(
        0.97,
        0.018,
        "Simulated frames    /    No occlusion test",
        ha="right",
        color=MUTED,
        fontsize=9,
    )
    update()
    return figure


def main():
    """Use the corner mount when the room has a closet, otherwise use the desk."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point", nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument("--wall", choices=(*WALLS, "corner"))
    parser.add_argument("--example", action="store_true")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()

    _, config = load_config(args.example)
    room = build_room(config)
    wall = args.wall or ("corner" if room.closet else "desk")
    settings = load_camera_settings(args.example)

    # Begin above the open floor, using the main rectangle rather than the
    # entrance recess to locate its center.
    point = args.point or [room.floor[1, 0] / 2, room.floor[-1, 1] / 2, room.height / 2]

    try:
        pair = place_cameras(room, wall, settings)
        figure = create_projection_view(
            room, pair, point, interactive=args.save is None
        )
    except ValueError as error:
        parser.error(str(error))

    if args.save:
        figure.savefig(args.save, dpi=160)
        plt.close(figure)
    else:
        plt.show()


if __name__ == "__main__":
    main()
