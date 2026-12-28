"""Check scenario placement, repeatability and independent arm overrides."""

import json

import numpy as np
import pytest

from kinematics import ArmAngles
from poses import PoseGenerator, SCENARIOS
from room import CONFIG, build_room
from zones import load_environment


@pytest.fixture
def generator(measurements):
    """Use the same sampling grid for the local and example measurements."""
    room = build_room(measurements["room"])
    settings = json.loads((CONFIG / "examples" / "coverage.json").read_text())
    return PoseGenerator(room, measurements["body"], settings)


def test_seed_replays_each_scenario(generator):
    """Running a scenario alone should reproduce its part of a larger experiment."""
    for scenario, zone_name in SCENARIOS.items():
        zone = generator.zones[zone_name]
        if not len(zone.points):
            with pytest.raises(ValueError, match=zone_name):
                generator.generate(scenario)
            continue

        poses = generator.generate(scenario, count=8, seed=42)
        assert len(poses) == 8
        assert generator.generate(scenario, count=3, seed=42) == poses[:3]
        assert generator.generate(scenario, count=3, seed=43) != poses[:3]

        for pose in poses:
            assert pose.shoulder_center[2] == zone.height
            skeleton = pose.skeleton()
            np.testing.assert_allclose(skeleton.shoulder_center, pose.shoulder_center)
            for point in skeleton.arm_points.reshape(-1, 3):
                assert generator.room.contains(point)


def test_standing_space(generator):
    """Shoulders need space to turn even when a nearby object is below them."""
    room = generator.room
    radius = generator.body.shoulder_width / 2
    for pose in generator.generate("standing", count=25):
        x, y, _ = pose.shoulder_center
        assert x < room.floor[1, 0]
        assert pose.shoulder_center[2] == generator.body.standing_shoulder_height
        for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            point = (x + radius * np.cos(angle), y + radius * np.sin(angle), 0)
            assert room.contains(point)
            for box in room.furniture.values():
                assert not np.all(
                    (point[:2] > np.array(box.origin[:2])) & (point[:2] < box.upper[:2])
                )


def test_desk_arm_override(generator):
    """Changing either arm keeps the desk position and the other arm fixed."""
    chair = generator.room.furniture["desk_chair"]
    for pose in generator.generate("desk", count=8):
        center = np.array(pose.shoulder_center)
        assert np.all(center[:2] >= chair.origin[:2])
        assert np.all(center[:2] <= chair.upper[:2])
        assert center[2] == generator.body.seated_shoulder_height
        assert abs(pose.yaw_deg) <= 20

        resting = pose.skeleton()
        left = pose.skeleton(left=ArmAngles())
        right = pose.skeleton(right=ArmAngles())
        assert left.right == resting.right and left.left != resting.left
        assert right.left == resting.left and right.right != resting.right
        assert pose.skeleton() == resting


@pytest.mark.parametrize("scenario", ["lying", "upright"])
def test_mattress_support(generator, scenario):
    """Check the headboard orientation and keep resting arms above the bed."""
    bed = generator.room.furniture["bed"]
    body = generator.body

    for pose in generator.generate(scenario, count=15):
        points = pose.skeleton().arm_points
        assert np.all(points[:, :, :2] >= bed.origin[:2])
        assert np.all(points[:, :, :2] <= bed.upper[:2])
        assert np.all(points[:, :, 2] >= bed.upper[2])

        # A forward reach goes toward the ceiling when lying down and
        # toward the foot of the bed when seated.
        arm = pose.skeleton(right=ArmAngles()).right
        direction = np.subtract(arm.index_tip, arm.shoulder) / body.fingertip_reach
        if scenario == "lying":
            assert direction[2] > 0.98
            x = pose.shoulder_center[0]
            assert x >= body.standing_height - body.standing_shoulder_height
            assert x + body.standing_shoulder_height <= bed.upper[0]
        else:
            assert direction[0] > 0.9


def test_entrance_uses_recess():
    """Test the angled entrance even on a checkout without personal files."""
    room, body, settings = load_environment(example=True)
    rectangular = PoseGenerator(room, body, settings)
    with pytest.raises(ValueError, match="Entrance"):
        rectangular.generate("entering")

    config = json.loads((CONFIG / "examples" / "room.json").read_text())
    config["room"].update(
        width_at_entrance=200,
        recess_start_y=90,
        angled_corner_endpoints=[[200, 125], [180, 144]],
    )
    room = build_room(config)
    generator = PoseGenerator(room, body, settings)
    for pose in generator.generate("entering", count=20):
        assert pose.shoulder_center[0] >= room.floor[1, 0]
        assert -110 <= pose.yaw_deg <= -70
        assert all(
            room.contains(point) for point in pose.skeleton().arm_points.reshape(-1, 3)
        )


def test_unavailable_poses(generator):
    """Invalid requests and impossible placements should never silently move zones."""
    with pytest.raises(ValueError, match="scenario"):
        generator.generate("unknown")
    with pytest.raises(ValueError, match="count"):
        generator.generate("desk", count=0)

    # Place both shoulders below the mattress surface to force a failed fit.
    generator.zones["Bed upright"].points[:, 2] = 1
    with pytest.raises(ValueError, match="Could not fit"):
        generator.generate("upright")
