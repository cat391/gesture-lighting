"""Trace finite camera-to-landmark segments against the modeled room and person."""

from dataclasses import dataclass

import numpy as np

from anatomy import Torso
from kinematics import torso_axes


def chair_surfaces(room, pose):
    """Share the viewer's rotating seat and backrest instead of a solid chair box."""
    chair = room.furniture["desk_chair"]
    center = (chair.upper + chair.origin) / 2
    forward, left, up = torso_axes(pose.yaw_deg if pose.scenario == "desk" else 0, 0)

    # Seat height and radius are estimates. An open chair leaves sightlines
    # through the space beneath the seat and between the sides of the back.
    center[2] = chair.size[2] * 0.42
    radius = min(chair.size[:2]) * 0.45
    angles = np.linspace(0, 2 * np.pi, 32)[:, None]
    seat = center + radius * (np.cos(angles) * left + np.sin(angles) * forward)
    back = center - radius * forward
    edge = np.array([back - radius * left, back + radius * left])
    top = edge + (chair.upper[2] - center[2]) * up
    return center, seat, np.vstack([edge, top[::-1]])


def head_geometry(pose):
    """Estimate a round head from shoulder-to-crown height, following the spine."""
    height = pose.body.standing_height - pose.body.standing_shoulder_height
    center = pose.shoulder_center + pose.axes[2] * (height * 0.65)
    return center, height * 0.35


def _fan(vertices):
    """Split one convex polygon into triangles radiating from its first vertex."""
    return np.stack(
        [
            np.broadcast_to(vertices[0], vertices[1:-1].shape),
            vertices[1:-1],
            vertices[2:],
        ],
        axis=1,
    )


def _solid(rings):
    """Connect adjacent ring samples and close both ends of the solid."""
    first, last = rings[0], rings[-1]
    a, b = rings[:-1, :-1], rings[:-1, 1:]
    c, d = rings[1:, 1:], rings[1:, :-1]
    sides = np.stack([a, b, c, a, c, d], axis=-2).reshape(-1, 3, 3)
    return np.concatenate([sides, _fan(first[:-1]), _fan(last[:-1])])


def _cylinder(start, end, radius):
    """Approximate a limb with a narrow closed cylinder along its measured axis."""
    axis = end - start
    # Pick the coordinate axis least aligned with the limb, including for
    # vertical arms where a fixed up vector would give a zero cross product.
    sideways = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    sideways /= np.linalg.norm(sideways)
    normal = np.cross(axis / np.linalg.norm(axis), sideways)
    angle = np.linspace(0, 2 * np.pi, 17)[:, None]
    rim = radius * (np.cos(angle) * sideways + np.sin(angle) * normal)
    return _solid(np.stack([start + rim, end + rim]))


@dataclass
class Obstacles:
    """Store the triangles once so both lenses test exactly the same surfaces."""

    triangles: np.ndarray
    names: np.ndarray
    arm_segments: np.ndarray

    def blockers(self, lens, points):
        """Return the nearest obstruction before each landmark, or None."""
        distances = intersection_fractions(lens, points, self.triangles)

        # A joint belongs to the segments that meet at it. Looking at the
        # surface of its own limb counts as seeing that joint. Other segments
        # can still hide it when the arm points almost along the optical axis.
        for joint, row in enumerate(distances):
            row[np.isin(self.arm_segments, [joint - 1, joint])] = np.inf

        nearest = distances.argmin(axis=1)
        return tuple(
            str(self.names[i]) if np.isfinite(row[i]) else None
            for row, i in zip(distances, nearest)
        )


def intersection_fractions(lens, points, triangles):
    """Return the fraction along each sightline at each hit, infinity for misses."""
    # Intersect a batch of line segments with two-sided triangles. In the
    # Möller–Trumbore test u and v measure position along the face edges.
    origin = np.asarray(lens, dtype=float)
    rays = (np.asarray(points) - origin)[:, None, :]
    a, b, c = np.asarray(triangles).transpose(1, 0, 2)
    edge1, edge2 = b - a, c - a
    perpendicular = np.cross(rays, edge2)
    determinant = np.sum(edge1 * perpendicular, axis=-1)
    parallel = abs(determinant) < 1e-10
    divisor = np.where(parallel, 1, determinant)

    offset = origin - a
    cross = np.cross(offset, edge1)
    u = np.sum(offset * perpendicular, axis=-1) / divisor
    v = np.sum(rays * cross, axis=-1) / divisor
    fraction = np.sum(edge2 * cross, axis=-1) / divisor

    # Adjacent faces share edges. Allow roundoff there, but exclude the
    # lens and the landmark themselves, including a lens on a mounting wall.
    eps = 1e-9
    inside = (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps)
    between = (fraction > eps) & (fraction < 1 - eps)
    return np.where(~parallel & inside & between, fraction, np.inf)


def build_obstacles(room, gesture):
    """Assemble walls, furniture and body surfaces in room coordinates."""
    pose = gesture.pose
    surfaces, names, segments = [], [], []

    def add(name, triangles, segment=-2):
        """Only the active arm needs segment IDs for the joint exception."""
        surfaces.append(triangles)
        names.extend([name] * len(triangles))
        segments.extend([segment] * len(triangles))

    for wall in room.walls:
        add("Wall", _fan(wall))

    for name, box in room.furniture.items():
        if name == "desk_chair":
            _, seat, back = chair_surfaces(room, pose)
            add("Chair seat", _fan(seat[:-1]))
            add("Chair back", _fan(back))
        else:
            # Each box lists the bottom perimeter followed by its top.
            rings = box.vertices.reshape(2, 4, 3)
            closed = np.concatenate([rings, rings[:, :1]], axis=1)
            add(name.replace("_", " ").capitalize(), _solid(closed))

    add("Torso", _solid(Torso.from_body(pose.body).surface(pose)))
    center, radius = head_geometry(pose)
    latitude = np.linspace(-np.pi / 2, np.pi / 2, 13)[:, None]
    longitude = np.linspace(0, 2 * np.pi, 25)
    x = np.cos(latitude) * np.cos(longitude)
    y = np.cos(latitude) * np.sin(longitude)
    z = np.broadcast_to(np.sin(latitude), x.shape)
    add("Head", _solid(center + radius * np.stack([x, y, z], axis=-1)))
    add("Neck", _cylinder(np.array(pose.shoulder_center), center, radius * 0.5))

    # The three radii in inches are estimates. Use the thinnest cylinder
    # from the wrist to the extended fingertip.
    for side, arm in zip(("left", "right"), gesture.skeleton.arm_points):
        for i, (part, radius) in enumerate(
            (("Upper arm", 1.65), ("Forearm", 1.25), ("Hand", 0.65))
        ):
            limb = _cylinder(arm[i], arm[i + 1], radius)
            if side == gesture.side:
                add(part, limb, i)
            else:
                add("Other arm", limb)

    return Obstacles(np.concatenate(surfaces), np.array(names), np.array(segments))
