"""Test box geometry, room boundaries, object placement, and layout validation."""

import numpy as np
import pytest

from room import Box, Room, build_room, floor_outline


def test_box_corners_and_contact():
    """Verify that a box has eight distinct corners and touching faces do not count as overlap."""
    box = Box((1, 2, 3), (4, 5, 6))

    assert len(np.unique(box.vertices, axis=0)) == 8
    np.testing.assert_array_equal(box.vertices.min(axis=0), [1, 2, 3])
    np.testing.assert_array_equal(box.vertices.max(axis=0), [5, 7, 9])

    assert not box.overlaps(Box((5, 2, 3), (1, 1, 1)))
    assert box.overlaps(Box((4.9, 2, 3), (1, 1, 1)))


def test_recess_and_diagonal():
    """Verify that Room.contains accounts for the recess, diagonal wall, and ceiling."""
    dimensions = dict(
        width=10,
        depth=12,
        width_at_entrance=14,
        recess_start_y=6,
        angled_corner_endpoints=[[14, 8], [10, 12]],
    )
    room = Room(floor_outline(dimensions, {}), 9, {}, {})

    assert len(room.walls) == 7
    assert not room.contains((11, 5, 0))
    assert room.contains((14, 6, 9))
    assert room.contains((12, 10, 0))
    assert not room.contains((12.1, 10, 0))
    assert not room.contains((5, 5, 10))


def test_closed_walls_and_anchors(measurements):
    """Verify that walls form a closed loop and furniture and lamps follow the configured layout."""
    config = measurements["room"]
    room = build_room(config)

    np.testing.assert_array_equal(room.walls[:, 1], np.roll(room.floor, -1, axis=0))
    assert np.all(room.walls[:, 2:, 2] == room.height)
    assert set(room.furniture) == set(config["furniture"])

    boxes = room.furniture
    assert boxes["nightstand"].upper[1] == boxes["bed"].origin[1]
    assert boxes["bed"].upper[1] == config["room"]["depth"]

    gap = boxes["desk"].origin[0] - boxes["dresser"].upper[0]
    assert gap == pytest.approx(config["layout"]["estimated_desk_dresser_gap"])

    for name, lamp in config["lamps"].items():
        np.testing.assert_array_equal(room.lamps[name], lamp["position"])


def test_reject_invalid_layout(measurements):
    """Verify that Room.validate rejects an out-of-bounds lamp and a chair overlapping the desk."""

    room = build_room(measurements["room"])
    room.lamps["standing"][0] = -1

    with pytest.raises(ValueError, match="outside"):
        room.validate()

    room = build_room(measurements["room"])
    room.furniture["desk_chair"] = room.furniture["desk"]

    with pytest.raises(ValueError, match="overlaps"):
        room.validate()
