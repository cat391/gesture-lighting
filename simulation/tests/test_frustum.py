"""Check field-of-view geometry against projection into both camera images."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backend_bases import KeyEvent
from matplotlib.path import Path
import numpy as np
import pytest

from frustum import area, coverage_slice, floor_sections, frustum_faces, image_rays
from placement import WALLS, load_camera_settings, place_cameras
from room import build_room
from visualize import create_viewer


def in_image(camera, points):
    """Project sampled room points without using the polygon clipping algorithm."""
    homogeneous = np.column_stack([points, np.ones(len(points))])
    scaled_x, scaled_y, depth = camera.projection_matrix @ homogeneous.T
    inside_x = (scaled_x >= 0) & (scaled_x <= camera.width_px * depth)
    inside_y = (scaled_y >= 0) & (scaled_y <= camera.height_px * depth)
    return (depth > 0) & inside_x & inside_y


@pytest.mark.parametrize("wall", (*WALLS, "corner"))
def test_projected_coverage(measurements, wall):
    """Independently sample a quarter-inch grid and compare all four area fractions."""
    room = build_room(measurements["room"])
    if wall == "corner" and room.closet is None:
        pytest.skip("No corner mount in this room")

    pair = place_cameras(room, wall, load_camera_settings(example=True))
    assert sum(area(part) for part in floor_sections(room)) == pytest.approx(
        area(room.floor)
    )

    width, depth, _ = room.floor.max(axis=0)
    x, y = np.meshgrid(np.arange(0.125, width, 0.25), np.arange(0.125, depth, 0.25))
    grid = np.column_stack([x.ravel(), y.ravel()])
    inside = Path(room.floor[:, :2]).contains_points(grid)
    sample = grid[inside]

    for height in (0, 40, 55, room.height):
        points = np.column_stack([sample, np.full(len(sample), height)])
        left = in_image(pair.left, points)
        right = in_image(pair.right, points)
        expected = {
            "both": left & right,
            "left": left & ~right,
            "right": right & ~left,
            "neither": ~left & ~right,
        }

        _, fractions = coverage_slice(room, pair, height)
        assert sum(fractions.values()) == pytest.approx(1)
        for region, mask in expected.items():
            # The grid approximates sloping edges by small square cells.
            assert fractions[region] == pytest.approx(mask.mean(), abs=0.002)


def test_rays_map_back_to_image_corners(measurements):
    """Every boundary ray should project back to the corresponding frame corner."""
    room = build_room(measurements["room"])
    pair = place_cameras(room, "desk", load_camera_settings(example=True))

    for camera in (pair.left, pair.right):
        rays = image_rays(camera)
        pixels = (camera.intrinsic_matrix @ camera.rotation @ rays.T).T
        width, height = camera.width_px, camera.height_px
        expected = [[0, 0, 1], [width, 0, 1], [width, height, 1], [0, height, 1]]
        np.testing.assert_allclose(pixels, expected, atol=1e-10)

        for face in frustum_faces(room, camera):
            for point in face:
                assert room.contains(np.round(point, 8))


def test_view_controls(measurements):
    """Move the slice, switch projections, compare mounts and restore the room."""
    fig = create_viewer(
        measurements["room"],
        wall="desk",
        show_fov=True,
        settings=load_camera_settings(example=True),
    )
    try:
        scene, plan, legend, summary = fig.axes
        original_count = len(plan.patches)
        for key in ("2", "]", "]", "["):
            fig.canvas.callbacks.process(
                "key_press_event", KeyEvent("key_press_event", fig.canvas, key=key)
            )

        assert plan.get_visible() and summary.get_visible()
        assert any("41 in above" in text.get_text() for text in summary.texts)
        assert abs(len(plan.patches) - original_count) <= 2

        for key in ("3", "5", "1", "5"):
            fig.canvas.callbacks.process(
                "key_press_event", KeyEvent("key_press_event", fig.canvas, key=key)
            )

        assert scene.get_visible() and legend.get_visible()
        assert not summary.get_visible()
    finally:
        plt.close(fig)
