"""Check the corner mount against the opening and the original viewer controls."""

from copy import deepcopy

import matplotlib

matplotlib.use("Agg")

from matplotlib.backend_bases import KeyEvent
import matplotlib.pyplot as plt
import numpy as np
import pytest

from placement import cable_route, load_camera_settings, place_cameras
from room import build_room, load_config
from visualize import create_viewer


@pytest.mark.parametrize("spacing", [18, 24])
def test_corner_geometry(measurements, spacing):
    """Changing the bar length should preserve the door overhang and wall route."""
    room = build_room(measurements["room"])
    if room.closet is None:
        pytest.skip("No closet in this local room")

    settings = load_camera_settings(example=True)
    mount = settings["corner"]
    mount["baseline_in"] = spacing

    pair = place_cameras(room, "corner", settings)
    route = cable_route(room, pair)
    left, right = pair.left, pair.right

    assert pair.baseline == pytest.approx(spacing)
    assert pair.tilt_deg == pytest.approx(mount["tilt_deg"])
    assert right.position[1] - room.closet.start_y == pytest.approx(
        mount["overhang_in"]
    )
    assert left.position[1] == mount["wall_gap_in"]
    assert room.closet.height < left.position[2] == right.position[2] < room.height

    # Every point along either straight cable segment must stay in the fixed strip.
    assert np.all((route[:, 1] > 0) & (route[:, 1] < room.closet.start_y))
    np.testing.assert_allclose(route[:2, 0], room.floor[1, 0])
    np.testing.assert_allclose(
        route[-1], np.mean([left.position, right.position], axis=0)
    )
    np.testing.assert_allclose(left.rotation, right.rotation, atol=1e-12)
    np.testing.assert_allclose(
        left.rotation @ np.subtract(right.position, left.position),
        [spacing, 0, 0],
        atol=1e-12,
    )


def test_old_room_without_closet(measurements):
    """Older rooms should still open without a corner mount."""
    config = deepcopy(measurements["room"])
    config.pop("closet", None)
    room = build_room(config)
    assert room.closet is None
    with pytest.raises(ValueError, match="solid strip"):
        place_cameras(room, "corner", load_camera_settings(example=True))


def test_mount_cannot_cross_door_or_ceiling():
    """Check the bracket midpoint as well as the lens centers."""
    room = build_room(load_config(example=True)[1])
    settings = load_camera_settings(example=True)
    settings["corner"]["baseline_in"] = 32
    settings["corner"]["overhang_in"] = room.closet.start_y
    with pytest.raises(ValueError, match="midpoint"):
        place_cameras(room, "corner", settings)

    settings["corner"]["height_above_doors_in"] = room.height
    with pytest.raises(ValueError, match="ceiling"):
        place_cameras(room, "corner", settings)


def test_corner_shortcuts(measurements):
    """The close-up and comparison modes must not leak into the room view."""
    config = measurements["room"]
    if "closet" not in config:
        pytest.skip("No closet in this local room")
    fig = create_viewer(
        config, wall="corner", settings=load_camera_settings(example=True)
    )
    try:
        scene, plan, key, detail, detail_key = fig.axes
        for shortcut in "4234131":
            event = KeyEvent("key_press_event", fig.canvas, key=shortcut)
            fig.canvas.callbacks.process(event.name, event)
            fig.canvas.draw()
            assert sum(ax.get_visible() for ax in [scene, plan, detail]) == 1
            assert detail_key.get_visible() == detail.get_visible()
            assert key.get_visible() != detail.get_visible()
            if shortcut == "4":
                assert detail.get_visible()
    finally:
        plt.close(fig)
