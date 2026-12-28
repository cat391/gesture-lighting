"""Check image boundaries, stereo geometry and interaction with the projection viewer."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backend_bases import KeyEvent, MouseEvent
import numpy as np
import pytest

from camera import Camera
from placement import WALLS, load_camera_settings, place_cameras
from project import create_projection_view
from room import build_room


@pytest.fixture
def camera():
    """At 80 inches forward, one inch of lateral offset spans 12 pixels."""
    return Camera((0, 0, 0), (0, 1, 0))


def test_frame_edges(camera):
    """The upper and left edges are included while bottom and right are excluded."""
    points = [
        [-80, 80, 45],
        [80, 80, 0],
        [0, 80, -45],
        [79.99, 80, -44.99],
        [-81, 80, 0],
        [0, 80, 46],
    ]
    image = camera.project(points)

    np.testing.assert_array_equal(
        image.in_frame, [True, False, False, True, False, False]
    )
    np.testing.assert_allclose(
        image.pixels,
        [[0, 0], [1920, 540], [960, 1080], [1919.88, 1079.88], [-12, 540], [960, -12]],
    )


def test_points_at_and_behind_lens(camera):
    """Zero depth must never cause division by zero or a spurious pixel."""
    with np.errstate(all="raise"):
        image = camera.project([[0, 0, 0], [2, 0, 2], [0, -1, 0]])

    assert not image.in_frame.any()
    assert np.isnan(image.pixels).all()
    np.testing.assert_array_equal(image.depth_in, [0, 0, -1])


def test_repeated_points(camera):
    """Preserve the shape of a batch of joint tracks across frames."""
    tracks = np.tile([20, 80, -10], (5, 3, 1))
    image = camera.project(tracks)

    assert image.pixels.shape == (5, 3, 2)
    assert image.in_frame.shape == image.depth_in.shape == (5, 3)
    assert image.in_frame.all()
    np.testing.assert_allclose(image.pixels, np.tile([1200, 660], (5, 3, 1)))


@pytest.mark.parametrize(
    "point", [[], [1, 2], [1, 2, 3, 4], [0, np.nan, 0], [np.inf, 0, 0]]
)
def test_reject_bad_inputs(camera, point):
    """The API accepts finite room coordinates, not homogeneous coordinates."""
    with pytest.raises(ValueError):
        camera.project(point)


@pytest.mark.parametrize("wall", (*WALLS, "corner"))
def test_stereo_projection(measurements, wall):
    """Cross-check direct projection against the existing homogeneous matrices."""
    room = build_room(measurements["room"])
    if wall == "corner" and room.closet is None:
        pytest.skip("No corner mount in this room")

    pair = place_cameras(room, wall, load_camera_settings(example=True))
    points = np.vstack([box.vertices for box in room.furniture.values()])
    homogeneous = np.column_stack([points, np.ones(len(points))])

    for lens in (pair.left, pair.right):
        image = lens.project(points)
        scaled = homogeneous @ lens.projection_matrix.T
        in_front = scaled[:, 2] > 1e-10

        np.testing.assert_allclose(image.depth_in, scaled[:, 2], atol=1e-9)
        expected = scaled[in_front, :2] / scaled[in_front, 2:]
        np.testing.assert_allclose(image.pixels[in_front], expected, atol=1e-8)

    left, right = pair.left.project(points), pair.right.project(points)
    shared = left.in_frame & right.in_frame
    assert shared.any()
    shift = left.pixels[shared] - right.pixels[shared]
    expected_shift = pair.left.focal_length_px * pair.baseline / left.depth_in[shared]

    np.testing.assert_allclose(shift[:, 0], expected_shift)
    np.testing.assert_allclose(shift[:, 1], 0, atol=1e-9)


def test_click_and_height_controls(measurements):
    """Moving the probe should update both images and clear stale markers."""
    room = build_room(measurements["room"])
    pair = place_cameras(room, "desk", load_camera_settings(example=True))
    fig = create_projection_view(room, pair, [10, 10, 0])

    try:
        plan, left, right = fig.axes
        assert not left.lines[-1].get_visible()

        center = np.mean([pair.left.target, pair.right.target], axis=0)
        x, y = plan.transData.transform(center[:2])
        event = MouseEvent("button_press_event", fig.canvas, x, y, button=1)
        fig.canvas.callbacks.process(event.name, event)

        change_height = KeyEvent("key_press_event", fig.canvas, key="]")
        fig.canvas.callbacks.process(change_height.name, change_height)

        for frame, lens in zip((left, right), (pair.left, pair.right)):
            expected = lens.project([*np.round(center[:2], 1), 1])
            assert frame.lines[-1].get_visible() == expected.in_frame
            np.testing.assert_allclose(frame.lines[-1].get_xydata()[0], expected.pixels)
    finally:
        plt.close(fig)
