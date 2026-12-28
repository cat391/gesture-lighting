"""Check camera placement in the room and from each lens's perspective."""

import numpy as np
import pytest

from placement import WALLS, load_camera_settings, place_cameras
from room import build_room


@pytest.fixture
def room(measurements):
    """Exercise the same mounting rules on each available floor plan."""
    return build_room(measurements["room"])


@pytest.fixture
def settings():
    """Keep test inputs independent of changes to personal camera settings."""
    return load_camera_settings(example=True)


def test_desk_center_and_tilt(room, settings):
    """The desk determines the bar's center, even if the desk moves."""
    pair = place_cameras(room, "desk", settings)
    desk = room.furniture["desk"]
    midpoint = np.mean([pair.left.position, pair.right.position], axis=0)
    desk_center = desk.origin[0] + desk.size[0] / 2

    np.testing.assert_allclose(midpoint, [desk_center, 0, settings["height_in"]])

    # A 45-degree downward tilt gives equal horizontal and vertical travel.
    settings["aim_height_in"] = settings["height_in"] - room.floor[-1, 1] / 2
    tilted_pair = place_cameras(room, "desk", settings)
    assert tilted_pair.tilt_deg == pytest.approx(45)


@pytest.mark.parametrize("wall", WALLS)
@pytest.mark.parametrize("spacing", [12, 24, 36, 48])
def test_parallel_alignment_and_disparity(room, settings, wall, spacing):
    """Both images should see the same row and a predictable horizontal shift."""
    settings["baseline_in"] = spacing
    pair = place_cameras(room, wall, settings)
    left, right = pair.left, pair.right

    assert pair.baseline == pytest.approx(spacing)
    np.testing.assert_allclose(left.rotation, right.rotation)
    np.testing.assert_allclose(left.intrinsic_matrix, right.intrinsic_matrix)

    for camera in (left, right):
        assert room.contains(camera.position)
        assert room.contains(camera.target)
        assert camera.target[2] == pytest.approx(settings["aim_height_in"])

    # Pick a point directly between the two aim points. In a parallel pair,
    # disparity is positive and equals focal length times baseline over depth.
    point = np.mean([left.target, right.target], axis=0)
    left_x, left_y, depth = left.projection_matrix @ [*point, 1]
    right_x, right_y, right_depth = right.projection_matrix @ [*point, 1]

    assert depth > 0
    assert depth == pytest.approx(right_depth)
    assert left_y / depth == pytest.approx(right_y / right_depth)
    disparity = left_x / depth - right_x / right_depth
    assert disparity == pytest.approx(left.focal_length_px * spacing / depth)


def test_short_wall_rejects_overhang(room, settings):
    """The straight section ends where the entrance recess begins."""
    settings["baseline_in"] = room.floor[2, 1] + 1
    with pytest.raises(ValueError, match="does not fit"):
        place_cameras(room, "left", settings)


@pytest.mark.parametrize(
    "key,value",
    [
        ("height_in", 0),
        ("height_in", 200),
        ("baseline_in", -1),
        ("aim_height_in", -1),
    ],
)
def test_invalid_measurements(room, settings, key, value):
    """Catch physically invalid settings before constructing the cameras."""
    settings[key] = value
    with pytest.raises(ValueError):
        place_cameras(room, "desk", settings)


def test_dresser_mount(room, settings):
    """Reproduce the tested lens heights, diagonal spacing and direction."""
    pair = place_cameras(room, "dresser", settings)
    midpoint = np.mean([pair.left.position, pair.right.position], axis=0)
    np.testing.assert_allclose(midpoint, [10, 10, 89])
    assert pair.baseline == pytest.approx(18)
    assert pair.tilt_deg == pytest.approx(35)
    assert pair.left.position[0] < pair.right.position[0]
    np.testing.assert_allclose(pair.left.rotation, pair.right.rotation)
    forward = pair.left.rotation[2]
    assert np.degrees(np.arctan2(forward[0], forward[1])) == pytest.approx(40)
    assert np.subtract(
        pair.left.position, pair.right.position
    ) @ forward == pytest.approx(0)


def test_dresser_mount_keeps_both_lenses_inside(room, settings):
    settings["dresser"]["baseline_in"] = 40
    with pytest.raises(ValueError, match="outside"):
        place_cameras(room, "dresser", settings)
