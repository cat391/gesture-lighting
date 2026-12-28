"""Check elbow flexion with mirrored, close targets and physical obstacles."""

from dataclasses import replace

import numpy as np
import pytest

from anatomy import DEFAULT_LIMITS, obstruction
from kinematics import RESTING_ARM
from pointing import UnreachableTarget, point_at
from poses import Pose, PoseGenerator
from room import Box
from zones import load_environment


@pytest.fixture
def pose():
    """Hold the chest still so the elbow alone has to shorten the reach."""
    generator = PoseGenerator(*load_environment(example=True))
    return Pose("entering", generator.body, (75, 70, 55), 0, 0, RESTING_ARM)


FIXED = replace(DEFAULT_LIMITS, entering_twist=0)


@pytest.mark.parametrize("side", ["left", "right"])
def test_short_reach_preserves_lengths_and_aim(pose, side):
    arm = getattr(pose.skeleton(), side)
    target = arm.shoulder + 22 * pose.axes[0]
    reach = point_at(pose, target, side, limits=FIXED)
    assert reach.pose == pose
    assert 0 < reach.angles.elbow_deg <= FIXED.elbow_flexion
    assert abs(reach.angles.twist_deg) <= FIXED.arm_twist
    assert reach.beyond_tip_in >= 1
    np.testing.assert_allclose(reach.arm.segment_lengths, arm.segment_lengths)
    np.testing.assert_allclose(
        reach.arm.index_tip + reach.beyond_tip_in * reach.direction, target
    )
    upper, forearm, finger = np.diff(reach.arm.points, axis=0)
    np.testing.assert_allclose(finger / np.linalg.norm(finger), reach.direction)
    cosine = upper @ forearm / (np.linalg.norm(upper) * np.linalg.norm(forearm))
    assert np.degrees(np.arccos(cosine)) == pytest.approx(reach.angles.elbow_deg)

    for limit in (0, 15):
        with pytest.raises(UnreachableTarget):
            point_at(pose, target, side, limits=replace(FIXED, elbow_flexion=limit))


def test_long_reach_and_impossible_reach(pose):
    """A clear straight arm remains the first choice, even for a nearby lamp."""
    shoulder = np.array(pose.skeleton().left.shoulder)
    target = shoulder + pose.axes[0] * (pose.body.fingertip_reach + 2)
    assert point_at(pose, target, "left", limits=FIXED).angles.elbow_deg == 0
    with pytest.raises(UnreachableTarget):
        point_at(pose, shoulder + pose.axes[0] * 5, "left", limits=FIXED)


def test_obstacle_must_follow_both_arm_segments(pose):
    """A block at the elbow is missed by a shoulder-to-fingertip shortcut."""
    room, _, _ = load_environment(example=True)
    shoulder = np.array(pose.skeleton().right.shoulder)
    arm = point_at(pose, shoulder + 22 * pose.axes[0], "right", limits=FIXED).arm

    def blocked_at(center):
        box = Box(tuple(np.subtract(center, 0.5)), (1, 1, 1))
        return obstruction(pose, arm, replace(room, furniture={"block": box}))

    assert blocked_at(arm.elbow) == "Arm intersects block"
    assert blocked_at(np.mean([arm.elbow, arm.wrist], axis=0)) == "Arm intersects block"
    assert not blocked_at(np.mean([arm.shoulder, arm.index_tip], axis=0))


def test_reclined_arm_bends_toward_a_nearby_side_target(pose):
    """Reclining rotates the elbow frame along with the shoulder and torso."""
    lying = replace(pose, scenario="lying", yaw_deg=90, lean_deg=-90)
    forward, left, up = lying.axes
    shoulder = lying.skeleton().right.shoulder
    target = shoulder - 20 * left + 8 * up - 5 * forward
    reach = point_at(lying, target, "right")
    assert reach.angles.elbow_deg > 0
    assert abs(reach.pose.twist_deg) <= DEFAULT_LIMITS.lying_roll
    np.testing.assert_allclose(
        reach.arm.index_tip + reach.direction * reach.beyond_tip_in, target
    )


def test_arm_thickness_at_mattress_edge(pose):
    """The arm centerline alone could clear the mattress while the arm sinks in."""
    room, _, _ = load_environment(example=True)
    arm = pose.skeleton().right
    x, y, z = arm.index_tip
    # Place a short mattress edge beside the upper arm, ending far above the hand.
    bed = Box((x + 1, y - 3, z + 22), (4, 6, 5))
    assert (
        obstruction(pose, arm, replace(room, furniture={"bed": bed}))
        == "Arm intersects bed"
    )


@pytest.mark.parametrize("limit", [-1, 181, float("nan")])
def test_invalid_elbow_limit(limit):
    with pytest.raises(ValueError, match="elbow_flexion"):
        replace(FIXED, elbow_flexion=limit)
