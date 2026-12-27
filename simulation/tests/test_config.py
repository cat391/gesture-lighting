"""Check the public examples and any local measurement pair."""

import json
from pathlib import Path

import pytest

# Resolve paths from this file so tests work from either project directory.
CONFIG = Path(__file__).resolve().parents[1] / "config"
SOURCES = [CONFIG / "examples"]
# Include partial local setups so a missing companion file fails visibly.
if any((CONFIG / name).exists() for name in ("body.json", "room.json")):
    SOURCES.append(CONFIG)


@pytest.fixture(params=SOURCES, ids=lambda path: path.name)
def measurements(request):
    """Load both files from one directory to avoid mixing two room setups."""
    return {
        name: json.loads((request.param / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("room", "body")
    }


def test_furniture_dimensions(measurements):
    """Check units and require positive dimensions for each measured axis."""
    room = measurements["room"]
    assert room["units"] == "inches"
    for name, item in room["furniture"].items():
        for axis in ("width", "depth", "height"):
            value = item[axis]
            # Chair height matters for visibility even before its footprint is known.
            if name == "desk_chair" and axis != "height" and value is None:
                continue
            assert value > 0, (name, axis)


def test_lamp_targets_within_room_bounds(measurements):
    """Check outer bounds until the exact entrance outline is available."""
    config = measurements["room"]
    room = config["room"]
    for lamp in config["lamps"].values():
        x, y, z = lamp["position"]
        assert 0 <= x <= room["width_at_entrance"]
        assert 0 <= y <= room["depth"]
        assert 0 < z < room["approximate_ceiling_height"]


def test_body_measurements(measurements):
    """Check shoulder heights, arm lengths and support for either arm."""
    body = measurements["body"]
    assert body["units"] == measurements["room"]["units"]
    for pose in ("standing", "seated"):
        assert 0 < body[f"{pose}_shoulder_height"] < body[f"{pose}_height"]
    assert set(body["pointing"]["arms"]) == {"left", "right"}
    for key in ("upper_arm_length", "forearm_length", "wrist_to_index_tip", "shoulder_width"):
        assert body[key] > 0, key
