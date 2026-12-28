"""Find a comfortable elbow position while keeping the finger on the target ray."""

from functools import lru_cache

import numpy as np

from kinematics import ArmAngles


def _samples(lower, upper):
    """Include neutral and both limits even when they fall between grid steps."""
    steps = np.arange(np.ceil(lower / 10) * 10, upper, 10)
    return np.unique([lower, *steps, upper])


@lru_cache(maxsize=16)
def _elbow_frames(limits):
    """Sample shoulder rotations once in local forward, outward and up coordinates."""
    outward, elevation = np.meshgrid(
        _samples(-limits.cross_body, limits.outward),
        _samples(-limits.elevation, limits.elevation),
    )
    outward = outward.ravel()
    elevation = elevation.ravel()
    yaw = np.radians(outward)
    pitch = np.radians(elevation)

    # These are the same three directions that forward kinematics uses at
    # the elbow. With zero twist the forearm bends up, then toward the chest
    # as twist increases. Both arms use their own outward direction.
    aim = np.column_stack((np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)))
    inward = np.column_stack((np.sin(yaw), -np.cos(yaw), np.zeros_like(yaw)))
    up = np.array([0, 0, 1])
    upper = aim * np.cos(pitch[:, None]) + up * np.sin(pitch[:, None])
    bend = up * np.cos(pitch[:, None]) - aim * np.sin(pitch[:, None])
    return outward, elevation, upper, bend, inward


def bent_angles(pose, target, side, limits):
    """Try upper arm angles, then solve the elbow bend exactly for each one."""
    body = pose.body
    forward, left, up = pose.axes
    outward = left if side == "left" else -left
    shoulder = pose.shoulder_center + outward * (body.shoulder_width / 2)
    offset = np.array([forward, outward, up]) @ (target - shoulder)

    yaw, pitch, upper, bend, inward = _elbow_frames(limits)
    to_lamp = offset - body.upper_arm_length * upper
    distance = np.linalg.norm(to_lamp, axis=1)
    gap = distance - body.forearm_length - body.wrist_to_index_tip

    # The target must be beyond the finger. Use a little clearance so that
    # pointing at the shade doesn't require touching it with the fingertip.
    possible = gap >= 1
    if not possible.any():
        return

    # Resolve the elbow-to-lamp vector in each candidate's elbow frame.
    # atan2 works on unnormalized components, even for a very close lamp.
    along = np.sum(to_lamp * upper, axis=1)
    raised = np.sum(to_lamp * bend, axis=1)
    across = np.sum(to_lamp * inward, axis=1)
    flexion = np.degrees(np.arctan2(np.hypot(raised, across), along))
    twist = np.degrees(np.arctan2(across, raised))
    possible &= (flexion > 0) & (flexion <= limits.elbow_flexion)
    possible &= np.abs(twist) <= limits.arm_twist

    # Prefer a low elbow and a modest bend. The score only breaks ties
    # between legal poses and never uses the cameras or their visibility.
    cost = flexion + 0.35 * np.abs(twist) + 0.5 * np.abs(pitch + 35)
    cost += 0.2 * np.abs(yaw) + 5 * np.maximum(0, 4 - gap)
    choices = np.flatnonzero(possible)
    for index in choices[np.argsort(cost[choices], kind="stable")]:
        yield ArmAngles(
            outward_deg=float(yaw[index]),
            elevation_deg=float(pitch[index]),
            twist_deg=float(twist[index]),
            elbow_deg=float(flexion[index]),
        )
