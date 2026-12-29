"""Move the pointing arm before projection, keeping the intended lamp fixed."""

from dataclasses import dataclass, replace
from math import atan2, cos, degrees, hypot, isfinite, radians, sin

import numpy as np

from anatomy import DEFAULT_LIMITS, obstruction
from kinematics import ArmAngles
from pointing import UnreachableTarget


AIM_LEVELS_DEG = (0, 1, 3, 5, 10, 15)


def _offset_direction(direction, angle, bearing):
    """Move a unit vector by an exact angle in a chosen direction around it."""
    # Choose the least aligned room axis so even a vertical reach has a
    # well-defined pair of perpendicular directions in which to miss.
    axis = np.eye(3)[np.argmin(np.abs(direction))]
    across = np.cross(direction, axis)
    across /= np.linalg.norm(across)
    along = np.cross(direction, across)
    deviation = cos(bearing) * across + sin(bearing) * along
    return cos(angle) * direction + sin(angle) * deviation


def _arm_angles(gesture, direction, limits):
    """Resolve the new forearm direction in the person's own coordinate frame."""
    forward, left, up = gesture.pose.axes
    outward = left if gesture.side == "left" else -left
    old = gesture.angles
    if old.elbow_deg == 0:
        # Keep a straight arm straight. The entire arm turns at the shoulder.
        ahead, side = direction @ forward, direction @ outward
        yaw = degrees(atan2(side, ahead))
        pitch = degrees(atan2(direction @ up, hypot(ahead, side)))
        if (
            not -limits.cross_body <= yaw <= limits.outward
            or abs(pitch) > limits.elevation
        ):
            raise UnreachableTarget("Aim offset exceeds shoulder limits")
        return ArmAngles(outward_deg=yaw, elevation_deg=pitch)

    # A bent reach keeps its elbow position. Invert the bending plane used
    # in forward kinematics to find the new flexion and upper-arm twist.
    yaw, pitch = radians(old.outward_deg), radians(old.elevation_deg)
    horizontal = cos(yaw) * forward + sin(yaw) * outward
    inward = sin(yaw) * forward - cos(yaw) * outward
    upper = cos(pitch) * horizontal + sin(pitch) * up
    bend = cos(pitch) * up - sin(pitch) * horizontal
    raised, across = direction @ bend, direction @ inward
    flexion = degrees(atan2(hypot(raised, across), direction @ upper))
    twist = degrees(atan2(across, raised)) if flexion > 1e-10 else 0
    if flexion > limits.elbow_flexion or abs(twist) > limits.arm_twist:
        raise UnreachableTarget("Aim offset exceeds elbow or twist limits")
    return replace(old, elbow_deg=flexion, twist_deg=twist)


@dataclass(frozen=True)
class AimVariation:
    """A fixed angular miss with a uniform, repeatable bearing around the aim."""

    angle_deg: float = 0
    seed: int = 0

    def __post_init__(self):
        if not isfinite(self.angle_deg) or not 0 <= self.angle_deg <= 180:
            raise ValueError("Use an aim offset between 0 and 180 degrees")
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("Use a nonnegative integer aim seed")

    def apply(self, gesture, *, sample, lamp, room, limits=DEFAULT_LIMITS):
        """Keep the original turn, resting arm and target for a matched trial."""
        if self.angle_deg == 0:
            return gesture

        # Separate from pose and detector randomness. Leave the magnitude
        # out of the key to make the arm drift the same way at each level.
        key = f"aim/{self.seed}/{sample}/{gesture.pose.scenario}/{gesture.side}/{lamp}"
        rng = np.random.default_rng(list(key.encode("utf-8")))
        bearing = rng.uniform(0, 2 * np.pi)
        direction = _offset_direction(
            gesture.direction, radians(self.angle_deg), bearing
        )
        angles = _arm_angles(gesture, direction, limits)
        pose = gesture.pose
        skeleton = (
            pose.skeleton(left=angles)
            if gesture.side == "left"
            else pose.skeleton(right=angles)
        )
        varied = replace(gesture, angles=angles, skeleton=skeleton)

        # Do not silently redraw a more convenient miss or swivel toward it.
        blocked = obstruction(pose, varied.arm, room, varied.resting_arm)
        if blocked:
            raise UnreachableTarget(blocked)
        return varied


def closest_aim_point(gesture):
    """Find the nearest point to the lamp on the forward ray from the wrist."""
    wrist = np.asarray(gesture.arm.wrist)
    direction = gesture.direction
    distance = np.dot(np.subtract(gesture.target, wrist), direction)
    return wrist + max(0.0, distance) * direction


def miss_distance(gesture):
    """Measure distance to the lamp center, independent of lamp size or camera error."""
    return float(
        np.linalg.norm(np.subtract(gesture.target, closest_aim_point(gesture)))
    )
