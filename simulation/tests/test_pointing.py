"""Check pointing against known directions and the lamps in both room setups."""

import json

import numpy as np
import pytest

from kinematics import RESTING_ARM
from pointing import ideal_point_at, point_at
from poses import Pose, PoseGenerator, SCENARIOS
from room import CONFIG, build_room
from skeleton import BodyMeasurements


@pytest.fixture
def standing(measurements):
    """Start upright facing the desk, so room directions are easy to verify."""
    body = BodyMeasurements.from_config(measurements["body"])
    center = (70, 65, body.standing_shoulder_height)
    return Pose("standing", body, center, 0, 0, RESTING_ARM)


def test_both_arms_aim_from_their_own_shoulders(standing):
    """Both arms must angle inward to point at a lamp centered in front."""
    target = np.add(standing.shoulder_center, [0, -50, 0])
    left = point_at(standing, target, "left")
    right = point_at(standing, target, "right")

    assert left.direction[0] < 0 < right.direction[0]
    assert left.angles.outward_deg == pytest.approx(right.angles.outward_deg)
    assert left.angles.outward_deg < 0
    assert left.angles.elevation_deg == pytest.approx(0)
    assert not left.warnings and not right.warnings


@pytest.mark.parametrize("side", ["left", "right"])
def test_lamp_alignment_across_scenarios(measurements, side):
    """Reconstruct the target from the generated joints in each available zone."""
    room = build_room(measurements["room"])
    settings = json.loads((CONFIG / "examples" / "coverage.json").read_text())
    generator = PoseGenerator(room, measurements["body"], settings)

    for scenario, zone_name in SCENARIOS.items():
        if not len(generator.zones[zone_name].points):
            continue

        for pose in generator.generate(scenario, count=3, seed=17):
            resting = pose.skeleton()
            for target in room.lamps.values():
                gesture = ideal_point_at(pose, target, side)
                arm = gesture.arm
                if side == "left":
                    assert gesture.skeleton.right == resting.right
                    assert arm.shoulder == resting.left.shoulder
                else:
                    assert gesture.skeleton.left == resting.left
                    assert arm.shoulder == resting.right.shoulder

                # Compare every segment to the intended direction. This also
                # catches a reversed ray or a fingertip bent away from the lamp.
                offset = target - arm.shoulder
                distance = np.linalg.norm(offset)
                lengths = [
                    pose.body.upper_arm_length,
                    pose.body.forearm_length,
                    pose.body.wrist_to_index_tip,
                ]
                expected = np.outer(lengths, offset / distance)
                np.testing.assert_allclose(
                    np.diff(arm.points, axis=0), expected, atol=1e-10
                )
                np.testing.assert_allclose(
                    gesture.direction, offset / distance, atol=1e-10
                )
                assert gesture.beyond_tip_in == pytest.approx(
                    distance - pose.body.fingertip_reach
                )

            assert pose.skeleton() == resting


@pytest.mark.parametrize("sign", [-1, 1])
def test_vertical_reach(standing, sign):
    """A directly overhead or downward target needs no horizontal swing."""
    target = np.add(standing.skeleton().right.shoulder, [0, 0, sign * 40])
    gesture = ideal_point_at(standing, target, "right")
    assert gesture.angles.outward_deg == 0
    assert gesture.angles.elevation_deg == pytest.approx(sign * 90)
    np.testing.assert_allclose(gesture.direction, [0, 0, sign], atol=1e-10)
    assert not gesture.warnings


def test_reclined_pose_uses_chest_direction(standing):
    """When lying face up, a target below the shoulder plane is behind the torso."""
    pose = Pose("lying", standing.body, (15, 90, 32), 90, -90, RESTING_ARM)
    shoulder = pose.skeleton().left.shoulder
    above = ideal_point_at(pose, np.add(shoulder, [0, 0, 50]), "left")
    below = ideal_point_at(pose, np.add(shoulder, [40, 0, -10]), "left")

    assert above.angles.elevation_deg == pytest.approx(0)
    assert above.angles.outward_deg == pytest.approx(0)
    assert not above.warnings
    assert below.warnings == ("behind torso",)


def test_near_target_keeps_full_reach(standing):
    """The arm cannot shrink to make a nearby target look reachable."""
    shoulder = standing.skeleton().right.shoulder
    reach = standing.body.fingertip_reach
    tip = np.add(shoulder, [0, -reach, 0])
    near = ideal_point_at(standing, tip + [0, 5, 0], "right")
    exact = ideal_point_at(standing, tip, "right")

    np.testing.assert_allclose(near.arm.index_tip, tip)
    assert near.beyond_tip_in == pytest.approx(-5)
    assert near.warnings == ("past target",)
    assert not exact.warnings
    assert exact.beyond_tip_in == pytest.approx(0)


def test_invalid_inputs(standing):
    """Avoid undefined directions or accidentally selecting the wrong side."""
    with pytest.raises(ValueError, match="left or right"):
        point_at(standing, [1, 2, 3], "both")
    with pytest.raises(ValueError, match="coincide"):
        point_at(standing, standing.skeleton().left.shoulder, "left")
    for target in ([1, 2], [1, 2, np.nan], [np.inf, 2, 3]):
        with pytest.raises(ValueError, match="finite"):
            point_at(standing, target, "left")
