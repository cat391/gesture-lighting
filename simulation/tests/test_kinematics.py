"""Verify joint rotations with simple poses and combined torso movements."""

import numpy as np
import pytest

from kinematics import ArmAngles, forward_kinematics
from skeleton import BodyMeasurements, Skeleton


@pytest.fixture
def body(measurements):
    """Run the geometry checks with each available set of measurements."""
    return BodyMeasurements.from_config(measurements["body"])


def test_outstretched_arms_match_reference(body):
    """The original T pose gives an independent check on left and right."""
    sideways = ArmAngles(outward_deg=90)
    pose = forward_kinematics(body, left=sideways, right=sideways)

    np.testing.assert_allclose(
        pose.arm_points, Skeleton.reference(body).arm_points, atol=1e-10
    )


def test_bend_one_elbow(body):
    """With the upper arm down, a right-angle bend brings the forearm forward."""
    center = (60, 45, body.seated_shoulder_height)
    resting = forward_kinematics(body, center)
    bent = forward_kinematics(
        body, center, left=ArmAngles(elevation_deg=-90, elbow_deg=90)
    )

    x = center[0] + body.shoulder_width / 2
    y = center[1]
    z = center[2] - body.upper_arm_length

    np.testing.assert_allclose(bent.left.elbow, [x, y, z])
    np.testing.assert_allclose(bent.left.wrist, [x, y - body.forearm_length, z])
    np.testing.assert_allclose(
        bent.left.index_tip, [x, y - body.forearm_length - body.wrist_to_index_tip, z]
    )
    np.testing.assert_array_equal(bent.right.points, resting.right.points)
    assert bent.right.index_tip[2] == pytest.approx(center[2] - body.fingertip_reach)


def test_twist_mirrors_the_bend(body):
    """Turn both forearms inward while the upper arms point straight ahead."""
    inward = ArmAngles(twist_deg=90, elbow_deg=90)
    pose = forward_kinematics(body, left=inward, right=inward)

    for arm, direction in ((pose.left, -1), (pose.right, 1)):
        offset = np.subtract(arm.wrist, arm.elbow)
        np.testing.assert_allclose(
            offset, [direction * body.forearm_length, 0, 0], atol=1e-10
        )

    # Twisting a straight arm should leave every landmark in place.
    straight = forward_kinematics(body, right=ArmAngles())
    twisted = forward_kinematics(body, right=ArmAngles(twist_deg=75))
    np.testing.assert_allclose(twisted.arm_points, straight.arm_points)


@pytest.mark.parametrize(
    "yaw, lean, tilt, expected_left, expected_forward",
    [
        (90, 0, 0, [0, 1, 0], [1, 0, 0]),  # Turn toward the left wall.
        (0, -90, 0, [1, 0, 0], [0, 0, 1]),  # Lie face up.
        (0, 0, 90, [0, 0, -1], [0, -1, 0]),  # Lie on the left side.
        (90, 90, 0, [0, 1, 0], [0, 0, -1]),  # Turn first, then lean forward.
    ],
)
def test_torso_moves_both_arms(body, yaw, lean, tilt, expected_left, expected_forward):
    """Check shoulder spacing and reaching direction against the room axes."""
    pose = forward_kinematics(
        body,
        yaw_deg=yaw,
        lean_deg=lean,
        tilt_deg=tilt,
        left=ArmAngles(),
        right=ArmAngles(),
    )
    shoulder_line = np.subtract(pose.left.shoulder, pose.right.shoulder)
    np.testing.assert_allclose(
        shoulder_line / body.shoulder_width, expected_left, atol=1e-10
    )

    for arm in (pose.left, pose.right):
        reach = np.subtract(arm.index_tip, arm.shoulder)
        np.testing.assert_allclose(
            reach / body.fingertip_reach, expected_forward, atol=1e-10
        )


def test_combined_rotations_keep_joint_angles(body):
    """Recover elbow flexion from the rotated segments in room coordinates."""
    center = (65, 72, body.standing_shoulder_height)
    left = ArmAngles(outward_deg=35, elevation_deg=15, twist_deg=50, elbow_deg=23)
    right = ArmAngles(outward_deg=-10, elevation_deg=-40, twist_deg=-25, elbow_deg=105)
    pose = forward_kinematics(
        body, center, yaw_deg=53, lean_deg=15, tilt_deg=-8, left=left, right=right
    )
    np.testing.assert_allclose(pose.shoulder_center, center)

    for arm, angles in ((pose.left, left), (pose.right, right)):
        lengths = [body.upper_arm_length, body.forearm_length, body.wrist_to_index_tip]
        np.testing.assert_allclose(arm.segment_lengths, lengths)

        upper, forearm, finger = (
            np.diff(arm.points, axis=0) / np.array(lengths)[:, None]
        )
        flexion = np.degrees(np.arccos(upper @ forearm))
        assert flexion == pytest.approx(angles.elbow_deg)
        np.testing.assert_allclose(finger, forearm)


@pytest.mark.parametrize(
    "invalid",
    [
        {"elbow_deg": -1},
        {"elbow_deg": 181},
        {"elevation_deg": 91},
        {"outward_deg": np.inf},
        {"twist_deg": np.nan},
    ],
)
def test_invalid_arm_angles(invalid):
    """Reject invalid angles before projecting the skeleton."""
    with pytest.raises(ValueError):
        ArmAngles(**invalid)


def test_invalid_torso(body):
    """Catch missing coordinates and nonfinite values at the source."""
    for center in ((0, 0), (0, np.nan, 0)):
        with pytest.raises(ValueError, match="Shoulder center"):
            forward_kinematics(body, center)

    with pytest.raises(ValueError, match="Torso angles"):
        forward_kinematics(body, yaw_deg=np.inf)
