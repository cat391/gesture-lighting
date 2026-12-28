"""Side-by-side projected crops and per-joint results for the pose viewer."""

import numpy as np
from matplotlib.collections import PolyCollection

from anatomy import head_geometry
from triangulation import triangulate_landmarks
from visibility import END_ON_DEG, LANDMARKS, VISIBLE
from visualize import INK, MUTED


CLEAR = "#006D68"
HIDDEN = "#AD3826"
ARM = "#3056CC"


def _crop(camera, gesture):
    """Find a common scale for the pointing arm and shoulders in both crops."""
    shoulders = gesture.skeleton.arm_points[:, 0]
    head, radius = head_geometry(gesture.pose)
    crown = head + radius * gesture.pose.axes[2]
    image = camera.project(np.vstack([gesture.arm.points, shoulders, crown]))
    points = image.pixels[image.in_frame]
    size = np.array([camera.width_px, camera.height_px])
    if not len(points):
        return size / 2, size[0]

    center = (points.min(axis=0) + points.max(axis=0)) / 2
    width, height = np.ptp(points, axis=0)
    return center, max(width * 1.3, height * 2.1, 140)


def _draw_crop(ax, camera, center, width, mesh, view):
    """Draw a schematic backdrop, then overlay even the hidden landmarks."""
    size = np.array([camera.width_px, camera.height_px])
    half = np.minimum(size, [width, width / 1.6]) / 2
    x, y = np.clip(center, half, size - half)
    ax.set(
        xlim=(x - half[0], x + half[0]),
        ylim=(y + half[1], y - half[1]),
        aspect="equal",
        xticks=[],
        yticks=[],
        facecolor="#FDFEFE",
    )
    ax.set_navigate(False)
    for spine in ax.spines.values():
        spine.set_color("#CFDDE4")

    # Depth sorting gives context only. The ray tests decide which markers
    # are hidden, independent of the order in which triangles are drawn.
    image = camera.project(mesh.triangles)
    keep = (image.depth_in > 0).all(axis=1) & (mesh.names != "Wall")
    order = np.argsort(-image.depth_in.mean(axis=1))
    faces = order[keep[order]]
    colors = {
        "Torso": "#829EB5",
        "Head": "#526D83",
        "Neck": "#526D83",
        "Upper arm": "#98ADE1",
        "Forearm": "#98ADE1",
        "Hand": "#98ADE1",
        "Other arm": "#698699",
        "Chair back": "#B7D0E4",
        "Chair seat": "#B7D0E4",
        "Bed": "#C9E8E0",
        "Desk": "#DDEAF6",
    }
    ax.add_collection(
        PolyCollection(
            image.pixels[faces],
            facecolors=[colors.get(mesh.names[i], "#E3EAF0") for i in faces],
            edgecolors="none",
            antialiaseds=False,
        )
    )
    ax.plot(*view.pixels.T, color=ARM, lw=1.8, zorder=3)
    for point, status in zip(view.pixels, view.status):
        if status == VISIBLE:
            ax.plot(*point, "o", color=ARM, mec="white", mew=1.3, ms=8, zorder=4)
        elif status not in ("Out of frame", "Behind camera"):
            ax.plot(*point, "X", color=HIDDEN, mec="white", mew=1, ms=10, zorder=5)


def draw_visibility(panel, pair, gesture, report, mesh, blocked):
    """Present the selected arm in two sensor crops and a shared status table."""
    panel.clear()
    panel.set_axis_off()
    panel.set_navigate(False)
    panel.set(xlim=(0, 1), ylim=(0, 1))
    if report is None:
        panel.text(
            0.5,
            0.55,
            "No pointing gesture",
            color=INK,
            weight="bold",
            ha="center",
            fontsize=17,
        )
        panel.text(
            0.5,
            0.47,
            blocked or "Select an arm or a lamp to inspect visibility.",
            color=MUTED,
            ha="center",
            fontsize=11,
        )
        return

    cameras = (pair.left, pair.right)
    crops = [_crop(camera, gesture) for camera in cameras]
    width = max(span for _, span in crops)
    views = (report.left, report.right)
    for i, (camera, view) in enumerate(zip(cameras, views)):
        start = i * 0.52
        panel.text(
            start,
            0.956,
            ("Left camera", "Right camera")[i],
            fontsize=13,
            color=INK,
            weight="bold",
        )
        crop = panel.inset_axes([start, 0.53, 0.48, 0.4])
        _draw_crop(crop, camera, crops[i][0], width, mesh, view)

        span = "Forearm outside frame"
        if view.forearm_px is not None:
            span = f"Forearm   {view.forearm_px:.1f} px    /    {view.angle_deg:.1f}°"
            if view.foreshortened:
                span += "    /    End-on"
        panel.text(
            start,
            0.482,
            span,
            fontsize=10,
            weight="bold",
            color=HIDDEN if view.foreshortened else MUTED,
        )

    result = triangulate_landmarks(pair, report)
    columns = (0, 0.215, 0.445, 0.675)
    for x, label in zip(
        columns, ("LANDMARK", "LEFT LENS", "RIGHT LENS", "ROOM XYZ  (in)")
    ):
        panel.text(x, 0.39, label, color=MUTED, fontsize=9, weight="bold")

    for i, landmark in enumerate(LANDMARKS):
        y = 0.326 - i * 0.069
        panel.axhline(y + 0.04, color="#D4DFE7", lw=0.8)
        panel.text(0, y, landmark, color=INK, fontsize=11, va="center")
        for x, view in zip(columns[1:3], views):
            label = view.status[i]
            panel.text(
                x,
                y,
                label,
                color=CLEAR if label == VISIBLE else HIDDEN,
                fontsize=10.5,
                va="center",
            )
        # Format after triangulation so rounding the display has no effect
        # on the recovered depth. Never fill a hidden joint from the model.
        coordinates = result.status[i]
        if result.valid[i]:
            coordinates = ",  ".join(f"{value:.2f}" for value in result.points_in[i])
        panel.text(
            columns[3],
            y,
            coordinates,
            fontsize=10,
            color=CLEAR if result.valid[i] else HIDDEN,
            va="center",
            weight="bold",
        )

    panel.text(
        0,
        0.018,
        f"XYZ uses both views. Red crosses mark hidden points. End-on means under {END_ON_DEG}° to the sightline.",
        fontsize=9.5,
        color=MUTED,
    )
