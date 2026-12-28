"""Compute both arms' 3D landmarks from torso orientation and joint angles."""

from dataclasses import dataclass
from math import cos, isfinite, radians, sin

import numpy as np

from skeleton import Arm, BodyMeasurements, Point, Skeleton


@dataclass(frozen=True)
class ArmAngles:
    """Angles in degrees relative to the torso. All zeros point straight ahead.

    Positive outward angles move each arm toward its own side. Elevation
    raises the upper arm. Twist turns the elbow's bend toward the other arm
    when reaching forward. A straight elbow has zero flexion.
    """

    outward_deg: float = 0
    elevation_deg: float = 0
    twist_deg: float = 0
    elbow_deg: float = 0

    def __post_init__(self):
        """Reject invalid geometry before calculating any landmark positions."""
        angles = (self.outward_deg, self.elevation_deg, self.twist_deg, self.elbow_deg)
        if not all(isfinite(angle) for angle in angles):
            raise ValueError("Arm angles must be finite")
        if not -90 <= self.elevation_deg <= 90:
            raise ValueError("Elevation must be between -90 and 90 degrees")
        if not 0 <= self.elbow_deg <= 180:
            raise ValueError("Elbow flexion must be between 0 and 180 degrees")


# An unspecified arm hangs alongside the torso, even when the person reclines.
RESTING_ARM = ArmAngles(elevation_deg=-90)


def _rotate_pair(first, second, degrees):
    """Rotate two perpendicular unit vectors together, turning first toward second."""
    angle = radians(degrees)
    cosine = cos(angle)
    sine = sin(angle)

    return cosine * first + sine * second, cosine * second - sine * first


def _build_arm(body, shoulder, forward, outward, up, angles):
    """Follow the arm from its shoulder, carrying each rotation down the chain."""
    # Rotate the elbow's bending plane along with the upper arm. Keeping
    # both directions lets us bend the elbow even when the arm is vertical.
    aim, side = _rotate_pair(forward, outward, angles.outward_deg)
    upper_arm, bend = _rotate_pair(aim, up, angles.elevation_deg)

    # Twist changes where a bent elbow sends the wrist. With zero flexion
    # the forearm still follows the upper arm regardless of twist.
    bend, _ = _rotate_pair(bend, -side, angles.twist_deg)
    forearm, _ = _rotate_pair(upper_arm, bend, angles.elbow_deg)

    elbow = shoulder + body.upper_arm_length * upper_arm
    wrist = elbow + body.forearm_length * forearm

    # Assume a straight wrist and an extended index finger for pointing.
    index_tip = wrist + body.wrist_to_index_tip * forearm
    return Arm(tuple(shoulder), tuple(elbow), tuple(wrist), tuple(index_tip))


def torso_axes(yaw_deg, lean_deg, tilt_deg=0, twist_deg=0):
    """Return forward, left and up in room XYZ for both posing and aiming."""
    if not all(isfinite(angle) for angle in (yaw_deg, lean_deg, tilt_deg, twist_deg)):
        raise ValueError("Torso angles must be finite")

    # These directions belong to the person. In the bedroom, X increases
    # to the left on the floor plan and the desk wall is at Y = 0.
    forward = np.array([0, -1, 0])
    toward_left = np.array([1, 0, 0])
    up = np.array([0, 0, 1])

    forward, toward_left = _rotate_pair(forward, toward_left, yaw_deg)
    up, forward = _rotate_pair(up, forward, lean_deg)
    up, toward_left = _rotate_pair(up, toward_left, tilt_deg)

    # Twist around the spine after reclining. In bed this rolls the chest
    # toward one side without swinging the head across the mattress.
    forward, toward_left = _rotate_pair(forward, toward_left, twist_deg)
    return forward, toward_left, up


def forward_kinematics(
    body: BodyMeasurements,
    shoulder_center: Point = (0, 0, 0),
    *,
    yaw_deg: float = 0,
    lean_deg: float = 0,
    tilt_deg: float = 0,
    twist_deg: float = 0,
    left: ArmAngles = RESTING_ARM,
    right: ArmAngles = RESTING_ARM,
) -> Skeleton:
    """Place the shoulder midpoint in inches and return a skeleton in room XYZ.

    Start facing the desk. Turn left for positive yaw, lean forward for
    positive lean, then tilt toward the left shoulder for positive tilt.
    Arm angles follow the resulting torso directions.
    """
    center = np.asarray(shoulder_center, dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("Shoulder center needs three finite coordinates")

    forward, toward_left, up = torso_axes(yaw_deg, lean_deg, tilt_deg, twist_deg)

    # Half the shoulder spacing on each side keeps the torso centered.
    # Mirroring the outward axis gives both arms the same angle controls.
    offset = toward_left * (body.shoulder_width / 2)
    return Skeleton(
        body=body,
        left=_build_arm(body, center + offset, forward, toward_left, up, left),
        right=_build_arm(body, center - offset, forward, -toward_left, up, right),
    )
