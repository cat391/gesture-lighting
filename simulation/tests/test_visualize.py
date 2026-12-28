"""Exercise the viewer without opening a window during test runs."""

import matplotlib

# Select the noninteractive renderer before importing pyplot. It still handles
# simulated mouse and keyboard events, even on machines without a display.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backend_bases import KeyEvent, MouseEvent
import numpy as np
import pytest

from placement import load_camera_settings, place_cameras
from room import build_room
from visualize import create_viewer


@pytest.fixture
def viewer(measurements):
    """Close each figure after its test so the next room starts fresh."""
    figure = create_viewer(measurements["room"])
    figure.canvas.draw()

    try:
        yield figure
    finally:
        plt.close(figure)


def test_rotation_and_view_switch(viewer):
    """Simulate a drag, inspect the plan, then return to the same 3D angle."""
    scene, plan, _ = viewer.axes
    canvas = viewer.canvas
    initial_angle = (scene.elev, scene.azim)

    # Start the drag in the center of the plot, regardless of display DPI.
    x, y = scene.transAxes.transform((0.5, 0.5))
    for event_name, offset in [
        ("button_press_event", 0),
        ("motion_notify_event", 40),
        ("button_release_event", 40),
    ]:
        event = MouseEvent(event_name, canvas, x + offset, y, button=1)
        canvas.callbacks.process(event_name, event)

    rotated_angle = (scene.elev, scene.azim)
    assert rotated_angle != initial_angle

    for key in ("2", "1"):
        canvas.callbacks.process(
            "key_press_event", KeyEvent("key_press_event", canvas, key=key)
        )
        assert scene.get_visible() == (key == "1")
        assert plan.get_visible() == (key == "2")

    assert (scene.elev, scene.azim) == rotated_angle


def test_plan_scale_and_positions(viewer, measurements):
    """Verify the sketch orientation, inch scale and placement of every footprint."""
    room = build_room(measurements["room"])
    _, plan, _ = viewer.axes
    canvas = viewer.canvas
    canvas.callbacks.process(
        "key_press_event", KeyEvent("key_press_event", canvas, key="2")
    )
    canvas.draw()

    # One inch left and one inch down must travel the same distance in pixels.
    origin, left, down = plan.transData.transform([(0, 0), (1, 0), (0, 1)])
    assert left[0] < origin[0]
    assert down[1] < origin[1]
    assert origin[0] - left[0] == pytest.approx(origin[1] - down[1])

    floor, *footprints = plan.patches
    np.testing.assert_allclose(floor.get_xy()[:-1], room.floor[:, :2])
    for patch, box in zip(footprints, room.furniture.values(), strict=True):
        np.testing.assert_allclose(patch.get_xy(), box.origin[:2])
        np.testing.assert_allclose(patch.get_bbox().max, box.upper[:2])


def test_stereo_bar_in_both_views(measurements):
    """The plan should show the same lens centers as the 3D scene, minus Z."""
    config = measurements["room"]
    settings = load_camera_settings(example=True)
    pair = place_cameras(build_room(config), "desk", settings)
    expected = np.array([pair.left.position, pair.right.position])

    figure = create_viewer(config, wall="desk", settings=settings)
    try:
        scene, plan, _ = figure.axes
        np.testing.assert_allclose(scene.lines[-1].get_data_3d(), expected.T)
        np.testing.assert_allclose(plan.lines[-1].get_xydata(), expected[:, :2])
    finally:
        plt.close(figure)


@pytest.mark.parametrize("wall", [None, "bed"])
def test_toggle_all_walls(measurements, wall):
    """Compare four pairs, switch views, then recover the starting layout."""
    figure = create_viewer(
        measurements["room"], wall=wall, settings=load_camera_settings(example=True)
    )
    try:
        scene, plan, _ = figure.axes
        scene.view_init(elev=30, azim=20)
        initial = 2 if wall else 0
        for key, count in [("3", 8), ("2", 8), ("3", initial), ("1", initial)]:
            event = KeyEvent("key_press_event", figure.canvas, key=key)
            figure.canvas.callbacks.process(event.name, event)
            for ax in (scene, plan):
                lenses = [
                    t for t in ax.texts if t.get_visible() and t.get_text() in ("L", "R")
                ]
                assert len(lenses) == count
        assert (scene.elev, scene.azim) == (30, 20)
    finally:
        plt.close(figure)
