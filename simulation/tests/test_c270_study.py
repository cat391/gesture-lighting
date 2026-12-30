"""Verify the C270 optics and matched controls without opening a webcam."""

from math import atan, degrees, hypot

import numpy as np
import pytest

from c270_study import horizontal_angle, make_pair
from room import build_room
from triangulation import triangulate


def test_diagonal_is_recovered_from_the_camera_matrix(measurements):
    camera = make_pair(build_room(measurements["room"]), "dresser").left
    assert (camera.width_px, camera.height_px) == (1280, 720)
    assert camera.horizontal_fov_deg == pytest.approx(48.809, abs=0.001)
    assert camera.vertical_fov_deg == pytest.approx(28.634, abs=0.001)
    half_diagonal = hypot(camera.width_px, camera.height_px) / 2
    assert degrees(2 * atan(half_diagonal / camera.focal_length_px)) == pytest.approx(
        55
    )


@pytest.mark.parametrize("angle", [0, 180, float("nan")])
def test_rejects_invalid_diagonal(angle):
    with pytest.raises(ValueError):
        horizontal_angle(angle)


def test_only_optics_change_across_dresser_trials(measurements):
    room = build_room(measurements["room"])
    reference, control, actual = [
        make_pair(room, name) for name in ("reference", "wide720", "dresser")
    ]
    assert reference.left.width_px == 1920
    assert control.left.width_px == actual.left.width_px == 1280
    assert reference.left.horizontal_fov_deg == control.left.horizontal_fov_deg == 90
    for side in ("left", "right"):
        cameras = [getattr(pair, side) for pair in (reference, control, actual)]
        assert len({c.position for c in cameras}) == 1
        assert len({c.target for c in cameras}) == 1


def test_independently_aimed_cameras_recover_a_shared_point(measurements):
    room = build_room(measurements["room"])
    pair = make_pair(room, "split")
    assert not np.allclose(pair.left.rotation, pair.right.rotation)
    point = np.array([55, 66, 42])
    left, right = [lens.project(point) for lens in (pair.left, pair.right)]
    assert left.in_frame and right.in_frame
    result = triangulate(pair, left.pixels, right.pixels)
    np.testing.assert_allclose(result.points_in, point, atol=1e-8)


def test_placement_view_reuses_split_study_lenses(measurements):
    """Both views should keep each lens at the coordinates used for scoring."""
    from matplotlib import pyplot as plt
    from matplotlib.backend_bases import KeyEvent

    from visualize import create_viewer

    config = measurements["room"]
    pair = make_pair(build_room(config), "split")
    figure = create_viewer(config, wall="split")
    try:
        scene, plan, key = figure.axes
        for name, camera in (("L", pair.left), ("R", pair.right)):
            lens = next(t for t in scene.texts if t.get_text() == name)
            marker = next(t for t in plan.texts if t.get_text() == name)
            np.testing.assert_allclose(lens.get_position_3d(), camera.position)
            np.testing.assert_allclose(marker.get_position(), camera.position[:2])
        labels = [item.get_text() for item in key.texts]
        assert "30° toward bed   /   25° down" in labels
        assert "15° toward desk   /   20° down" in labels
        canvas = figure.canvas
        for button in ("5", "2", "]", "5"):
            event = KeyEvent("key_press_event", canvas, key=button)
            canvas.callbacks.process(event.name, event)
        assert plan.get_visible() and key.get_visible()
        assert not scene.get_visible()
    finally:
        plt.close(figure)
