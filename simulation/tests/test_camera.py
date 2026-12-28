"""Check pinhole geometry using simple poses with hand-calculated answers."""

import numpy as np
import pytest

from camera import Camera


@pytest.fixture
def level_camera():
    """Face the bed wall horizontally to isolate the change of coordinate axes."""
    return Camera(position=(40, 10, 60), target=(40, 90, 60))


def test_lens_geometry(level_camera):
    """With a 90-degree field of view, focal length equals half the image width."""
    expected = [
        [960, 0, 960],
        [0, 960, 540],
        [0, 0, 1],
    ]

    np.testing.assert_allclose(level_camera.intrinsic_matrix, expected)
    assert level_camera.vertical_fov_deg == pytest.approx(58.715507, abs=1e-6)


def test_room_axes_and_translation(level_camera):
    """The lens is the local origin. Room height maps to negative image Y."""
    transform = level_camera.extrinsic_matrix
    lens = [*level_camera.position, 1]

    np.testing.assert_allclose(transform @ lens, [0, 0, 0])
    np.testing.assert_allclose(transform @ [60, 90, 50, 1], [20, 10, 80])
    np.testing.assert_allclose(transform @ [40, 5, 60, 1], [0, 0, -5])


def test_projection_by_similar_triangles(level_camera):
    """Both points lie along one ray, so they must land on the same pixel."""
    # 960 * (20 / 80) = 240 pixels right and 960 * (10 / 80) = 120 down.
    for point in ([60, 90, 50, 1], [50, 50, 55, 1]):
        scaled_x, scaled_y, depth = level_camera.projection_matrix @ point

        assert depth > 0
        np.testing.assert_allclose([scaled_x / depth, scaled_y / depth], [1200, 660])


def test_tilted_camera():
    """Tilting the camera should preserve distances and center its aim point."""
    camera = Camera(position=(15, 5, 80), target=(50, 85, 30))
    rotation = camera.rotation

    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1)

    target = camera.extrinsic_matrix @ [*camera.target, 1]
    distance = np.linalg.norm(np.subtract(camera.target, camera.position))
    np.testing.assert_allclose(target, [0, 0, distance], atol=1e-12)


def test_downward_camera():
    """For a ceiling view, specify which wall should appear at the image top."""
    camera = Camera(position=(0, 0, 90), target=(0, 0, 0), up=(0, -1, 0))
    np.testing.assert_allclose(camera.rotation @ [0, -1, 0], [0, -1, 0])


@pytest.mark.parametrize("fov", [70, 90, 110])
def test_frame_edges_at_different_lens_angles(fov):
    """The rightmost ray should reach the image edge at any resolution."""
    camera = Camera(
        (0, 0, 0), (0, 1, 0), width_px=1280, height_px=720, horizontal_fov_deg=fov
    )
    depth = 50
    half_width = depth * np.tan(np.deg2rad(fov / 2))

    image_point = camera.projection_matrix @ [half_width, depth, 0, 1]
    assert image_point[0] / image_point[2] == pytest.approx(camera.width_px)


@pytest.mark.parametrize(
    "settings",
    [
        {"width_px": 0},
        {"height_px": -1},
        {"horizontal_fov_deg": 0},
        {"horizontal_fov_deg": 180},
        {"target": (0, 0, 0)},
        {"target": (0, 0, -1)},
        {"target": (np.nan, 1, 2)},
    ],
)
def test_invalid_camera_settings(settings):
    """Reject invalid measurements before dividing by a zero length or angle."""
    options = {"position": (0, 0, 0), "target": (0, 1, 0), **settings}
    with pytest.raises(ValueError):
        Camera(**options)
