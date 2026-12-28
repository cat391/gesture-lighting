"""Compare the tested stereo bar locations without changing the saved room."""
import argparse
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from closet_view import draw_closet
from frustum import frustum_faces
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from placement import load_camera_settings, parallel_pair, place_cameras
from visualize import draw_room, draw_plan, PAPER, INK, MUTED
from zones import load_environment

teal = "#006F68"
gray = "#657C90"
orange = "#BA491B"


def bar(center, direction, original, settings):
    """Reproduce the horizontal baseline and pitch used in the comparison."""
    forward = np.array(direction, dtype=float)
    forward /= np.linalg.norm(forward)
    half = np.array([forward[1], -forward[0], 0]) * original.baseline / 2
    midpoint = np.array([*center, original.left.position[2]])
    aim = 12 * np.array([*forward, -np.tan(np.radians(original.tilt_deg))])
    return parallel_pair(midpoint - half, midpoint + half, aim, settings)


def comparison_mounts(room, settings):
    """Match the height and spacing of the closet bar for the wall comparisons."""
    original = place_cameras(room, "corner", settings)
    proposed = place_cameras(room, "dresser", settings)

    def wall_pair(wall):
        pair = place_cameras(room, wall, settings)
        center = np.mean([pair.left.position, pair.right.position], axis=0)
        return bar(center[:2], pair.left.rotation[2, :2], original, settings)

    # Use the main rectangle for the rear corners so the door recess stays clear.
    inset = original.baseline / 2
    back = room.floor[-1, 1] - inset
    left = room.floor[1, 0] - inset
    return [
        ("Dresser corner", proposed),
        ("Closet corner", original),
        ("Desk wall", wall_pair("desk")),
        ("Bed wall", wall_pair("bed")),
        ("Right wall", wall_pair("right")),
        ("Headboard corner", bar((inset, back), (1, -1), original, settings)),
        ("Door side", bar((left, back), (-1, -1), original, settings)),
    ]


def create_mount_view(room, settings):
    """Keep the room and overhead view in sync as the selected bar changes."""
    mounts = comparison_mounts(room, settings)
    proposed, original = mounts[0][1], mounts[1][1]
    fig = plt.figure(figsize=(13.4, 8.1), facecolor=PAPER)
    fig.canvas.manager.set_window_title(
        "Gesture Lighting · Stereo placement comparison"
    )
    scene = fig.add_axes(
        [0.0, 0.06, 0.675, 0.82], projection="3d", computed_zorder=False
    )
    plan = fig.add_axes([0.695, 0.50, 0.28, 0.38])
    panel = fig.add_axes([0.69, 0.065, 0.29, 0.395])
    panel.set_axis_off()
    fig.text(
        0.041,
        0.936,
        "GESTURE LIGHTING     /     STEREO PLACEMENT",
        size=11,
        weight="bold",
        color=MUTED,
    )
    title = fig.text(0.041, 0.867, "", size=23, weight="bold", color=INK)
    fig.text(
        0.835,
        0.935,
        "FLOOR PLAN    /    DESK WALL AT TOP",
        ha="center",
        size=10,
        weight="bold",
        color=MUTED,
    )
    fig.text(
        0.04,
        0.035,
        "Drag to rotate     /     1–7   Change mount     /     F   Field of view     /     C   Compare     /     R   Reset view",
        color=MUTED,
        size=10,
    )
    selected = 0
    compare = True
    field = False
    buttons = []

    def draw_bar(pair, active):
        """The muted bar is a reference position for the same two lenses."""
        color = teal if active else gray
        points = np.array([pair.left.position, pair.right.position])
        mid = points.mean(axis=0)
        scene.plot(*points.T, color=color, lw=5 if active else 3, zorder=6)
        plan.plot(*points[:, :2].T, color=color, lw=4, zorder=7)
        for label, lens in zip("LR", (pair.left, pair.right)):
            p = np.array(lens.position)
            if active:
                scene.text(
                    *p,
                    label,
                    weight="bold",
                    color="white",
                    size=10,
                    ha="center",
                    va="center",
                    zorder=10,
                    bbox=dict(boxstyle="round,pad=.33", fc=color, ec="white", lw=1.6),
                )
                scene.quiver(
                    *p,
                    *(lens.rotation[2] * 32),
                    color=color,
                    lw=2,
                    arrow_length_ratio=0.22,
                    zorder=7,
                )
                if field:
                    scene.add_collection3d(
                        Poly3DCollection(
                            frustum_faces(room, lens),
                            facecolors=color + "0B",
                            edgecolors=color + "80",
                            linewidths=0.75,
                            zorder=4,
                        )
                    )
            else:
                scene.plot(*p, "o", color=color, ms=8, mec="white", zorder=8)
            plan.plot(*p[:2], "o", color=color, ms=8, mec="white", zorder=9)
        if active:
            direction = pair.left.rotation[2, :2]
            plan.annotate(
                "",
                xy=mid[:2] + direction * 64,
                xytext=mid[:2],
                zorder=8,
                arrowprops=dict(
                    arrowstyle="-|>", mutation_scale=17, color=color, lw=2.5
                ),
            )
        caption = (
            mounts[selected][0]
            if active
            else ("Closet corner" if selected != 1 else "Dresser corner")
        )
        scene.text(
            *mid[:2],
            mid[2] + 10,
            caption,
            ha="center",
            va="bottom",
            color=color,
            weight="bold",
            size=11,
            zorder=9,
            clip_on=False,
            bbox=dict(fc=PAPER, ec="none", pad=2),
        )

    def refresh(reset=False):
        name, pair = mounts[selected]
        height = pair.left.position[2]
        elev, azim = (29, 71) if reset else (scene.elev, scene.azim)
        title.set_text(
            f"{name}   ·   {height:g} in high   /   {pair.tilt_deg:.0f}° down"
        )
        scene.clear()
        plan.clear()
        panel.clear()
        buttons.clear()
        draw_room(scene, room)
        scene.set_facecolor(PAPER)
        scene.set_axis_off()
        scene.view_init(elev=elev, azim=azim)
        scene.set_box_aspect(room.floor.max(axis=0) + [0, 0, room.height], zoom=1.00)
        draw_plan(plan, room)
        plan.set_axis_off()
        draw_closet(scene, room, True)
        draw_closet(plan, room, False)
        for item, text in [("desk", "Desk"), ("bed", "Bed"), ("dresser", "Dresser")]:
            box = room.furniture[item]
            center = box.vertices[4:].mean(axis=0)
            if item != "dresser":
                plan.text(
                    *center[:2],
                    text,
                    ha="center",
                    va="center",
                    color=INK,
                    size=9,
                    weight="bold",
                    zorder=6,
                )
            if item == "desk":
                center[0] += 14
            if item == "dresser":
                center[0] -= 4
            scene.text(
                *center,
                text,
                color=INK,
                weight="bold",
                ha="center",
                va="center",
                size=10,
                bbox=dict(fc="white", ec="none", alpha=0.88, pad=2),
                zorder=5,
            )
        for lamp, target in room.lamps.items():
            support = {"dresser": "dresser", "bedside": "nightstand"}.get(lamp)
            bottom = room.furniture[support].upper[2] if support else 0
            x, y, z = target
            scene.plot([x, x], [y, y], [bottom, z], color=orange, lw=1.5, zorder=4)
            scene.plot(x, y, z, "o", color=orange, ms=9, mec="white", zorder=5)
        if compare:
            draw_bar(original if selected != 1 else proposed, False)
        draw_bar(pair, True)
        if selected == 0:
            x, y, _ = np.mean([pair.left.position, pair.right.position], axis=0)
            scene.plot(
                [x, x],
                [y, y],
                [room.furniture["dresser"].upper[2], height],
                color=teal,
                ls=(0, (3, 3)),
                lw=1.4,
                zorder=4,
            )
        panel.set_axis_off()
        panel.set(xlim=(0, 1), ylim=(0, 1))
        panel.text(
            0.02, 0.96, "Teal   Selected pair", color=teal, weight="bold", size=10
        )
        if compare:
            panel.text(
                0.53, 0.96, "Gray   Reference", color=gray, weight="bold", size=10
            )
        panel.text(
            0.02,
            0.85,
            f"One stereo bar   /   {pair.baseline:g} in between lenses",
            color=INK,
            size=11,
        )
        for i, (label, _) in enumerate(mounts):
            x = 0.02 + 0.49 * (i % 2)
            y = 0.655 - 0.155 * (i // 2)
            button = Rectangle(
                (x, y),
                0.466,
                0.13,
                ec=teal if selected == i else "#D3DFE5",
                fc=teal if selected == i else "white",
            )
            panel.add_patch(button)
            panel.text(
                x + 0.024,
                y + 0.065,
                f"{i+1}   {label}",
                size=9.3,
                weight="bold" if selected == i else "normal",
                color="white" if selected == i else INK,
                va="center",
            )
            buttons.append(button)
        panel.text(
            0.02, 0.05, "Orange dots mark the three lamps.", size=10, color=orange
        )
        fig.canvas.draw_idle()

    def key(event):
        nonlocal selected, field, compare
        if event.key in list("1234567"):
            selected = int(event.key) - 1
        elif event.key == "f":
            field = not field
        elif event.key == "c":
            compare = not compare
        elif event.key != "r":
            return
        refresh(reset=event.key == "r")

    def click(event):
        nonlocal selected
        if event.inaxes == panel:
            for i, button in enumerate(buttons):
                if button.contains(event)[0]:
                    selected = i
                    refresh()
                    break

    fig.canvas.mpl_connect("key_press_event", key)
    fig.canvas.mpl_connect("button_press_event", click)
    refresh(True)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--example", action="store_true", help="Use synthetic room dimensions"
    )
    args = parser.parse_args()
    room, _, _ = load_environment(args.example)
    create_mount_view(room, load_camera_settings(args.example))
    plt.show()
