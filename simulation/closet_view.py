"""Draw the closed closet and the proposed cable run in room coordinates."""

import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from placement import cable_route


DOOR = "#60778E"
CABLE = "#B33C85"
BAR = "#006D68"
INK = "#18334A"


def draw_closet(ax, room, is_3d, bottom=0, end_y=None):
    """Show each leaf on the left wall, or a short section for the close-up."""
    closet = room.closet
    if closet is None:
        return

    wall_x = room.floor[1, 0]
    top = closet.height
    edges = closet.edges

    def draw_panel(y0, y1, z0, z1, color, order):
        """Clip a panel to the visible wall section in the close-up."""
        if end_y is not None:
            y1 = min(y1, end_y)
        z0 = max(z0, bottom)
        if y1 <= y0 or z1 <= z0:
            return

        corners = [
            (wall_x, y0, z0),
            (wall_x, y1, z0),
            (wall_x, y1, z1),
            (wall_x, y0, z1),
        ]
        ax.add_collection3d(
            Poly3DCollection(
                [corners],
                facecolors=color,
                edgecolors=DOOR,
                linewidths=0.9,
                zorder=order,
            )
        )

    for start, end in zip(edges, edges[1:]):
        if not is_3d:
            # A thick line marks the opening without adding floor area.
            ax.plot(
                [wall_x, wall_x],
                [start + 0.5, end - 0.5],
                color=DOOR,
                lw=5,
                solid_capstyle="butt",
                zorder=4,
            )
            continue

        draw_panel(start, end, 0, top, "#C9D6E3", 1.2)
        draw_panel(start + 3, end - 3, 4, top * 0.42, "#DFE7EF", 1.3)
        draw_panel(start + 3, end - 3, top * 0.49, top - 4, "#DFE7EF", 1.3)

        if bottom == 0:
            handle_y = end - 3 if start == edges[0] else start + 3
            ax.plot(
                [wall_x],
                [handle_y],
                [top * 0.46],
                marker="o",
                markersize=4,
                color=INK,
                zorder=1.5,
            )


def draw_cable(ax, room, pair, bottom=0):
    """Draw a single support from the solid strip, with the cable on it."""
    route = cable_route(room, pair)
    route[0, 2] = bottom

    # Keep the riser behind the storage box in the full room view.
    (riser,) = ax.plot(*route[:2].T, lw=2.6, color=CABLE, zorder=1.8)
    (arm,) = ax.plot(*route[1:].T, lw=5, color=INK, zorder=4)
    (lead,) = ax.plot(*route[1:].T, lw=1.8, color=CABLE, zorder=5)
    (anchor,) = ax.plot(*route[1], marker="s", markersize=6, color=CABLE, zorder=5)
    return [riser, arm, lead, anchor]


def draw_camera_bodies(ax, pair):
    """Draw illustrative camera housings aligned with each camera's actual axes."""
    ax.plot(
        *np.array([pair.left.position, pair.right.position]).T,
        color=BAR,
        lw=5,
        zorder=6,
    )

    for label, camera in zip("LR", (pair.left, pair.right)):
        right, down, forward = camera.rotation
        lens = np.array(camera.position)

        # Build the front face around the lens center. Housing dimensions
        # illustrate the orientation only, since hardware has not been chosen.
        front = np.array(
            [
                lens + side * 1.65 * right + level * 1.05 * down
                for side, level in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
            ]
        )
        back = front - 1.6 * forward
        sides = [[front[i - 1], front[i], back[i], back[i - 1]] for i in range(4)]
        ax.add_collection3d(
            Poly3DCollection(
                [back, *sides, front],
                facecolors=[INK, INK, "#458D8B", INK, INK, BAR],
                edgecolors=INK,
                linewidths=0.6,
                zorder=7,
            )
        )
        ax.plot(
            *lens,
            marker="o",
            color=INK,
            markeredgecolor="white",
            markersize=7,
            zorder=8,
        )
        ax.text(
            *(lens + [0, 0, 3]),
            label,
            color=BAR,
            weight="bold",
            ha="center",
            va="center",
            zorder=9,
        )


def draw_detail(scene, panel, room, pair):
    """Show a rotatable cutaway and a scaled overhead view of the same mount."""
    closet = room.closet
    wall_x = room.floor[1, 0]
    reach = wall_x - pair.left.position[0]

    # Crop the walls around the bar. Keep the global axes in the 3D scene.
    span = max(40, reach + 15, pair.right.position[1] + 15)
    bottom = closet.height - 20
    ceiling = room.height
    near_x = wall_x - span
    walls = [
        [
            (near_x, 0, bottom),
            (wall_x, 0, bottom),
            (wall_x, 0, ceiling),
            (near_x, 0, ceiling),
        ],
        [
            (wall_x, 0, bottom),
            (wall_x, span, bottom),
            (wall_x, span, ceiling),
            (wall_x, 0, ceiling),
        ],
    ]
    scene.add_collection3d(
        Poly3DCollection(
            walls, facecolors=["#E6EBEE", "#FDFDFC"], edgecolors="#90A6B6", zorder=0
        )
    )
    scene.set(xlim=(near_x, wall_x), ylim=(0, span), zlim=(bottom, ceiling))
    scene.set_box_aspect((span, span, ceiling - bottom))
    scene.set_proj_type("ortho")
    scene.view_init(elev=27, azim=144)
    scene.set_axis_off()

    draw_closet(scene, room, True, bottom, span)
    draw_cable(scene, room, pair, bottom)
    draw_camera_bodies(scene, pair)
    scene.text(
        wall_x,
        (span + closet.start_y) / 2,
        bottom + 9,
        "CLOSET",
        color=DOOR,
        weight="bold",
        ha="center",
        zorder=3,
    )
    scene.text(
        near_x + 12,
        0,
        bottom + 9,
        "DESK WALL",
        color=DOOR,
        weight="bold",
        ha="center",
        zorder=3,
    )

    draw_mount_plan(panel, room, pair)


def draw_mount_plan(panel, room, pair):
    """Show the horizontal overhang and vertical clearances separately."""
    closet = room.closet
    wall_x = room.floor[1, 0]
    height = pair.left.position[2]
    reach = wall_x - pair.left.position[0]
    overhang = max(0, pair.right.position[1] - closet.start_y)

    # Local distances in this inset increase rightward from the closet wall
    # and downward from the desk wall, matching the original sketch.
    panel.set_axis_off()
    panel.set_navigate(False)
    panel.text(0, 0.95, "Corner from above", weight="bold", fontsize=14, color=INK)
    inset = panel.inset_axes([0, 0.40, 0.98, 0.49])
    inset.set_aspect("equal")
    inset.set_xlim(-3, reach + 4)
    inset.set_ylim(pair.right.position[1] + 5, -4)
    inset.set_axis_off()

    inset.plot([0, 0, reach + 3], [closet.start_y, 0, 0], lw=2, color=INK)
    inset.text(reach * 0.5, -1.3, "Desk wall", ha="center", color=INK)
    inset.plot([0, 0], [closet.start_y, pair.right.position[1] + 4], lw=6, color=DOOR)
    inset.text(
        -1.3,
        closet.start_y / 2,
        f"{closet.start_y:g} in",
        rotation=90,
        ha="center",
        va="center",
        color=INK,
    )
    inset.text(
        -1.5,
        closet.start_y + 4.5,
        "Door",
        rotation=90,
        va="center",
        ha="center",
        color=DOOR,
    )

    route = cable_route(room, pair)
    inset.plot(wall_x - route[1:, 0], route[1:, 1], color=CABLE, lw=2, marker="s")
    lenses = np.array([pair.left.position, pair.right.position])
    inset.plot(wall_x - lenses[:, 0], lenses[:, 1], color=BAR, lw=3)
    for label, (x, y, _) in zip("LR", lenses):
        inset.text(
            wall_x - x,
            y,
            label,
            ha="center",
            va="center",
            color="white",
            weight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc=BAR, ec="white"),
        )

    panel.text(0, 0.36, "Cable up the fixed wall strip", color=CABLE, weight="bold")
    rows = [
        ("Door top", closet.height),
        ("Lens centers", height),
        ("Above door top", height - closet.height),
        ("Past door edge", overhang),
        ("Below ceiling", room.height - height),
    ]
    for index, (name, value) in enumerate(rows):
        y = 0.29 - index * 0.06
        panel.text(0, y, name, color=INK)
        panel.text(0.9, y, f"{value:g} in", ha="right", color=INK)
