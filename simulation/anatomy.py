"""Adjustable simulation limits for pointing from a sampled pose."""

from dataclasses import dataclass, fields, replace
from math import atan2, degrees, pi, sqrt

import numpy as np


# Estimated radii in inches, shared with the camera obstruction mesh.
ARM_SEGMENTS = (("Upper arm", 1.65), ("Forearm", 1.25), ("Hand", 0.65))


@dataclass(frozen=True)
class MovementLimits:
    """Starting assumptions in degrees, independent of the user's measurements."""

    chair_swivel: float = 90
    seated_twist: float = 35
    upright_twist: float = 40
    lying_roll: float = 15
    entering_twist: float = 30
    cross_body: float = 45
    outward: float = 85
    elevation: float = 80
    # Provisional movement limits for pointing. Zero flexion restores the
    # original straight-arm experiment for a matched comparison.
    elbow_flexion: float = 135
    arm_twist: float = 105

    def __post_init__(self):
        """Keep impossible settings out of the turn search."""
        for field in fields(self):
            limit = getattr(self, field.name)
            maximum = (
                180
                if field.name in ("chair_swivel", "elbow_flexion", "arm_twist")
                else 90
            )
            if not 0 <= limit <= maximum:
                raise ValueError(
                    f"{field.name} must be between 0 and {maximum} degrees"
                )


DEFAULT_LIMITS = MovementLimits()


def turn_candidates(pose, target, limits):
    """Prefer relaxed reaches, then try nearby legal turns if something blocks one."""
    forward, left, _ = pose.axes
    offset = target - pose.shoulder_center
    bearing = degrees(atan2(offset @ left, offset @ forward))

    # Standing allows a foot pivot. In the doorway keep the walking direction.
    # A chair can swivel first, leaving only the remaining angle to the spine.
    pivot, twist = {
        "standing": (180, 0),
        "desk": (limits.chair_swivel, limits.seated_twist),
        "entering": (0, limits.entering_twist),
        "upright": (0, limits.upright_twist),
        "lying": (0, limits.lying_roll),
    }[pose.scenario]

    # Avoid turning the whole body for a lamp already close to straight ahead.
    # For larger angles leave a little work to the arm. Include both ends of
    # the allowable range so that the search also works at the exact limits.
    maximum = min(180, pivot + twist)
    preferred = 0 if abs(bearing) <= 35 else bearing - np.sign(bearing) * 15
    preferred = float(np.clip(preferred, -maximum, maximum))
    turns = {0, preferred, maximum, -maximum}
    turns.update(range(-int(maximum), int(maximum) + 1, 5))

    for turn in sorted(
        turns, key=lambda value: (abs(value - preferred), abs(value), value)
    ):
        base = float(np.clip(turn, -pivot, pivot))
        yield replace(pose, yaw_deg=pose.yaw_deg + base, twist_deg=turn - base)


@dataclass(frozen=True)
class Torso:
    """A tapered outline with elliptical cross sections, measured in inches."""

    chest_radius: float
    middle_radius: float
    depth_radius: float
    length: float

    @classmethod
    def from_body(cls, body):
        """Scale an estimated ellipse to the measured mid-torso circumference."""
        # Circumference alone cannot tell us width and depth. Use a provisional
        # 1.4 to 1 ratio and Ramanujan's ellipse perimeter approximation.
        ratio = 1.4
        perimeter = pi * (3 * (ratio + 1) - sqrt((3 * ratio + 1) * (ratio + 3)))
        if body.mid_torso_circumference is None:
            width_radius = 0.32 * body.shoulder_width
        else:
            width_radius = body.mid_torso_circumference * ratio / perimeter

        # Leave space for the shoulder joints on either side of the chest.
        return cls(
            0.41 * body.shoulder_width,
            width_radius,
            width_radius / ratio,
            0.85 * body.shoulder_width,
        )

    def surface(self, pose):
        """Return two rings for the viewer, aligned with the person's spine."""
        forward, left, up = pose.axes
        angle = np.linspace(0, 2 * pi, 41)[:, None]
        depth = self.depth_radius * np.sin(angle) * forward
        top = pose.shoulder_center + depth + self.chest_radius * np.cos(angle) * left
        middle = (
            pose.shoulder_center + depth + self.middle_radius * np.cos(angle) * left
        )
        return np.array([top, middle - self.length * up])

    def intersects_arm(self, pose, points):
        """Check points along the arm against the same taper drawn in the viewer."""
        local = (points - pose.shoulder_center) @ np.array(pose.axes).T
        front, left, up = local.T
        fraction = np.clip(-up / self.length, 0, 1)
        width = self.chest_radius + fraction * (self.middle_radius - self.chest_radius)
        inside = (front / self.depth_radius) ** 2 + (left / width) ** 2 < 1
        return np.any(inside & (up <= 0) & (up >= -self.length))


def head_geometry(pose):
    """Estimate a round head from shoulder-to-crown height, following the spine."""
    height = pose.body.standing_height - pose.body.standing_shoulder_height
    center = pose.shoulder_center + pose.axes[2] * (height * 0.65)
    return center, height * 0.35


def _touches_segment(points, start, end, radius):
    """Project onto a finite body segment to catch a crossing between joints."""
    axis = np.subtract(end, start)
    fraction = np.clip((points - start) @ axis / (axis @ axis), 0, 1)
    nearest = start + fraction[:, None] * axis
    return np.any(np.sum((points - nearest) ** 2, axis=1) < radius**2)


def obstruction(pose, arm, room, other=None):
    """Follow the actual limb through the elbow at quarter-inch intervals."""
    # A straight shoulder-to-tip shortcut can miss an elbow or pass through
    # furniture the bent arm actually clears. Sample each bone separately.
    segments = []
    radii = []
    for start, end, (_, radius) in zip(arm.points, arm.points[1:], ARM_SEGMENTS):
        count = int(np.ceil(np.linalg.norm(end - start) * 4)) + 1
        segments.append(np.linspace(start, end, count))
        radii.append(np.full(count, radius))
    points = np.vstack(segments)
    thickness = np.concatenate(radii)
    if Torso.from_body(pose.body).intersects_arm(pose, points):
        return "Arm crosses torso"

    head, radius = head_geometry(pose)
    if np.any(np.sum((points - head) ** 2, axis=1) < radius**2):
        return "Arm crosses head"
    if _touches_segment(points, pose.shoulder_center, head, radius * 0.5):
        return "Arm crosses neck"
    if other is not None:
        for start, end, (_, radius) in zip(
            other.points, other.points[1:], ARM_SEGMENTS
        ):
            if _touches_segment(points, start, end, thickness + radius):
                return "Arms cross"

    if room is None:
        return None

    for name, box in room.furniture.items():
        # The chair box includes the person sitting in it and the air above
        # the seat. Treating it as solid would reject every desk gesture.
        if name == "desk_chair" and pose.scenario == "desk":
            continue
        if name == "bed":
            # An elbow just above the mattress can still sink into it. Keep
            # the modeled arm clear of the edge as it reaches over the side.
            nearest = np.clip(points, box.origin, box.upper)
            if np.any(np.sum((points - nearest) ** 2, axis=1) < thickness**2):
                return "Arm intersects bed"
        elif np.any(np.all((points > box.origin) & (points < box.upper), axis=1)):
            return "Arm intersects " + name.replace("_", " ")

    if not all(room.contains(point) for point in points):
        return "Arm crosses room boundary"
    return None
