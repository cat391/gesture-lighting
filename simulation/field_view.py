"""Draw the camera viewing volumes and a synchronized horizontal coverage map."""

from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from frustum import coverage_slice, frustum_faces


COLORS = {
    "left": "#5278D9",
    "right": "#F0A037",
    "both": "#5DBFA9",
    "neither": "#DFE5EB",
}
INK = "#18334A"


def draw_summary(panel, pair, height, fractions):
    """Explain what the four mutually exclusive area percentages represent."""
    panel.clear()
    panel.set_axis_off()
    panel.set_navigate(False)
    panel.set(xlim=(0, 1), ylim=(0, 1))

    panel.text(0, 0.95, "Horizontal slice", color=INK, weight="bold", fontsize=14)
    panel.text(0, 0.88, f"{height:g} in above the floor", color=INK, fontsize=11)

    labels = {
        "both": "Both cameras",
        "left": "Left only",
        "right": "Right only",
        "neither": "Neither",
    }
    for index, (region, label) in enumerate(labels.items()):
        y = 0.75 - index * 0.085
        panel.scatter(0.03, y, color=COLORS[region], marker="s", s=115)
        panel.text(0.10, y, label, va="center", color=INK)
        panel.text(
            0.9,
            y,
            f"{fractions[region]:.1%}",
            va="center",
            ha="right",
            weight="bold",
            color=INK,
        )

    panel.axhline(0.41, color="#CCD6DE")
    panel.text(0, 0.34, "Lens angles", fontsize=12, weight="bold", color=INK)
    camera = pair.left
    panel.text(
        0,
        0.27,
        f"{camera.horizontal_fov_deg:g}° horizontal    /    {camera.vertical_fov_deg:.1f}° vertical",
        color=INK,
    )
    panel.text(
        0,
        0.17,
        "Area inside the image boundaries.\nWalls, furniture and people may block\nthe view within these regions.",
        va="top",
        color="#506A7C",
        linespacing=1.5,
    )


class CoverageOverlay:
    """Manage temporary plot elements without rebuilding the room or resetting its angle."""

    def __init__(self, scene, plan, room, pair, height):
        self.scene = scene
        self.plan = plan
        self.room = room
        self.pair = pair
        self.panel = scene.figure.add_axes([0.69, 0.08, 0.29, 0.81])
        self.artists = []
        self.slice_artists = []

        for side, camera in [("left", pair.left), ("right", pair.right)]:
            # Light surfaces keep the furniture readable through both volumes.
            color = COLORS[side]
            shell = Poly3DCollection(
                frustum_faces(room, camera),
                facecolors=color + "14",
                edgecolors=color + "AD",
                linewidths=0.9,
                zorder=3.1,
            )
            scene.add_collection3d(shell, autolim=False)
            self.artists.append(shell)

        # Retain the furniture outlines for context under the colored map.
        outlines = [
            box.vertices[[0, 1, 2, 3, 0], :2] for box in room.furniture.values()
        ]
        borders = LineCollection(outlines, colors=INK, linewidths=0.8, zorder=3.9)
        plan.add_collection(borders, autolim=False)
        self.artists.append(borders)
        self.set_height(height)

    def set_height(self, height):
        """Replace only the moving slice and its report when the height changes."""
        polygons, fractions = coverage_slice(self.room, self.pair, height)
        self.height = height

        for artist in self.slice_artists:
            artist.remove()
        self.slice_artists.clear()

        # Paint the shared region last so its color is explicit, not the
        # accidental result of blending the two individual camera colors.
        regions = {"neither": [self.room.floor], **polygons}
        for name, parts in regions.items():
            for polygon in parts:
                if len(polygon) < 3:
                    continue

                patch = Polygon(
                    polygon[:, :2],
                    facecolor=COLORS[name],
                    alpha=0.87,
                    edgecolor="none",
                    zorder=3.5,
                )
                self.plan.add_patch(patch)
                self.slice_artists.append(patch)

        overlap = [part for part in polygons["both"] if len(part) >= 3]
        if overlap:
            sheet = Poly3DCollection(
                overlap, facecolors=COLORS["both"] + "65", edgecolors="none", zorder=3.2
            )
            self.scene.add_collection3d(sheet, autolim=False)
            self.slice_artists.append(sheet)

        draw_summary(self.panel, self.pair, height, fractions)

    def set_visible(self, visible):
        """Switch the 3D surfaces, floor map and summary together."""
        for artist in self.artists + self.slice_artists:
            artist.set_visible(visible)
        self.panel.set_visible(visible)
