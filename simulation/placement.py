"""Place a stereo bar along a wall or diagonally across the desk and closet corner."""

from dataclasses import dataclass
import json

import numpy as np

from camera import Camera
from room import CONFIG, Room


DEFAULT_MOUNT = "dresser"
WALLS = ("desk", "left", "bed", "right")


def load_camera_settings(example=False):
    """Allow local experiments without changing the shared example settings."""
    path = CONFIG / "cameras.json"
    if example or not path.exists():
        path = CONFIG / "examples" / "cameras.json"

    settings = json.loads(path.read_text(encoding="utf-8"))

    # Local files created before corner mounts existed still work.
    if "corner" not in settings or "dresser" not in settings:
        defaults = CONFIG / "examples" / "cameras.json"
        mounts = json.loads(defaults.read_text(encoding="utf-8"))
        for name in ("corner", "dresser"):
            settings.setdefault(name, mounts[name])

    return settings


@dataclass(frozen=True)
class StereoPair:
    """Keep the cameras in image order, looking out from the wall."""

    left: Camera
    right: Camera

    @property
    def baseline(self):
        """Measure the distance between the two optical centers in inches."""
        return np.linalg.norm(np.subtract(self.right.position, self.left.position))

    @property
    def tilt_deg(self):
        """Report downward tilt from horizontal as a positive angle."""
        forward = self.left.rotation[2]
        return np.degrees(np.arctan2(-forward[2], np.linalg.norm(forward[:2])))


def wall_anchor(room, wall):
    """Return the wall segment, bar midpoint and distance to the aiming plane."""
    # Follow the floor perimeter in order. Each segment runs from left to
    # right when viewed by a camera on that wall looking into the room.
    floor = room.floor
    width = floor[1, 0]
    depth = floor[-1, 1]

    if wall == "desk":
        desk = room.furniture["desk"]
        desk_center = desk.origin[0] + desk.size[0] / 2
        return floor[0], floor[1], (desk_center, 0), depth / 2

    if wall == "left":
        # Stop at the first turn. A bar cannot span the doorway recess.
        straight_section = floor[2, 1]
        return floor[1], floor[2], (width, straight_section / 2), width / 2

    if wall == "bed":
        bed_edge = room.furniture["bed"].upper[0]
        standing_lamp = room.lamps["standing"][0]
        midpoint = (bed_edge + standing_lamp) / 2
        return floor[-2], floor[-1], (midpoint, depth), depth / 2

    if wall == "right":
        midpoint = (room.lamps["dresser"][1] + room.lamps["bedside"][1]) / 2
        return floor[-1], floor[0], (0, midpoint), width / 2

    raise ValueError(f"Unknown mounting wall: {wall}")


def parallel_pair(left, right, aim_offset, settings):
    """Keep the same lens settings and optical direction at both ends."""

    def camera_at(position):
        """Apply identical image settings to each end of the stereo bar."""
        return Camera(
            position=tuple(position.tolist()),
            target=tuple((position + aim_offset).tolist()),
            width_px=settings["width_px"],
            height_px=settings["height_px"],
            horizontal_fov_deg=settings["horizontal_fov_deg"],
        )

    return StereoPair(
        left=camera_at(left),
        right=camera_at(right),
    )


def dresser_pair(room, settings):
    """Place a diagonal stereo bar above the dresser at the floor plan origin."""
    mount = settings["dresser"]
    center = np.asarray(mount["midpoint_in"], dtype=float)
    spacing = mount["baseline_in"]
    yaw = np.radians(mount["yaw_deg"])
    tilt = np.radians(mount["tilt_deg"])
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("The dresser bar needs a finite XYZ midpoint")
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Lens spacing must be positive and finite")
    if not 0 < yaw < np.pi / 2 or not 0 <= tilt < np.pi / 2:
        raise ValueError("Aim the dresser cameras into the room")

    # Start facing away from the desk wall (+Y). Yaw turns the lenses toward
    # the closet (+X), while the stereo bar stays perpendicular to their aim.
    right = np.array([np.cos(yaw), -np.sin(yaw), 0])
    forward = np.array([np.sin(yaw), np.cos(yaw), -np.tan(tilt)])
    left_lens = center - right * spacing / 2
    right_lens = center + right * spacing / 2

    if not room.furniture["dresser"].upper[2] < center[2] < room.height:
        raise ValueError("Keep the lenses above the dresser and below the ceiling")
    if not all(room.contains(lens) for lens in (left_lens, right_lens)):
        raise ValueError("The dresser bar extends outside the room")
    return parallel_pair(left_lens, right_lens, 12 * np.cos(tilt) * forward, settings)


def corner_pair(room, settings):
    """Span the desk and closet walls diagonally while keeping the lenses parallel."""
    closet = room.closet
    if closet is None or closet.start_y <= 0:
        raise ValueError("The corner needs a solid strip before the closet doors")

    mount = settings["corner"]
    gap = mount["wall_gap_in"]
    overhang = mount["overhang_in"]
    tilt = np.radians(mount["tilt_deg"])
    spacing = mount["baseline_in"]
    height = closet.height + mount["height_above_doors_in"]

    if not 0 < gap < closet.start_y or not closet.height < height < room.height:
        raise ValueError("Keep lens centers clear of the walls, doors and ceiling")
    if not 0 <= tilt < np.pi / 2:
        raise ValueError("Invalid downward tilt")
    if not 0 <= overhang < closet.width:
        raise ValueError("Invalid distance past the closet edge")

    # Measure from the desk wall. Only the Y component of the bar projects
    # over the closet, leaving the rest of its length along the desk wall.
    along_closet = closet.start_y + overhang - gap

    # Hold the overhang fixed when comparing different lens spacings.
    # The bar is the hypotenuse of a right triangle in the floor plan.
    if not np.isfinite(spacing) or spacing <= along_closet:
        raise ValueError("Lens spacing is too short for the requested overhang")

    along_desk = np.sqrt(spacing**2 - along_closet**2)
    angle = np.arctan2(along_closet, along_desk)
    left_wall_x = room.floor[1, 0]
    left_lens = np.array([left_wall_x - gap - along_desk, gap, height])
    right_lens = np.array([left_wall_x - gap, gap + along_closet, height])

    if left_lens[0] <= 0 or right_lens[1] >= room.floor[2, 1]:
        raise ValueError("The bar extends beyond the corner")

    # The support arm ends at the bar midpoint. Keep that attachment point
    # on the same side of the opening as the vertical cable run.
    midpoint_y = (left_lens[1] + right_lens[1]) / 2
    if midpoint_y >= closet.start_y:
        raise ValueError("The bar midpoint must stay before the closet opening")

    # Rotate the aim with the bar so the stereo baseline remains perpendicular
    # to the sight lines. A 12-inch ray is sufficient to define the orientation.
    inward = np.array([-np.sin(angle), np.cos(angle), -np.tan(tilt)])
    return parallel_pair(left_lens, right_lens, 12 * np.cos(tilt) * inward, settings)


def cable_route(room, pair):
    """Run up the solid wall strip, then follow a proposed arm to the bar center."""
    wall_x = room.floor[1, 0]
    cable_y = room.closet.start_y / 2
    center = np.mean([pair.left.position, pair.right.position], axis=0)
    return np.array([(wall_x, cable_y, 0), (wall_x, cable_y, center[2]), center])


def place_cameras(room: Room, wall: str, settings: dict) -> StereoPair:
    """Build two parallel cameras with identical lenses and a shared tilt."""
    if wall == "dresser":
        return dresser_pair(room, settings)
    if wall == "corner":
        return corner_pair(room, settings)

    baseline = settings["baseline_in"]
    height = settings["height_in"]
    aim_height = settings["aim_height_in"]

    if not np.isfinite(baseline) or baseline <= 0:
        raise ValueError("Lens spacing must be positive and finite")
    if not 0 < height < room.height:
        raise ValueError("Lens height must be above the floor and below the ceiling")
    if not 0 <= aim_height < room.height:
        raise ValueError("Aim height must be inside the room")

    start, end, midpoint, aim_distance = wall_anchor(room, wall)
    center = np.array([*midpoint, height])
    wall_length = np.linalg.norm(end - start)
    right = (end - start) / wall_length

    # Measure along this wall only. A lens just past the end of the wall
    # might still be inside the floor polygon, but would have no wall behind it.
    center_offset = np.dot(center - start, right)
    half_spacing = baseline / 2

    if center_offset < half_spacing or center_offset + half_spacing > wall_length:
        raise ValueError(f"The stereo bar does not fit on the {wall} wall")

    # Turn 90 degrees from the bar into the room, then tilt both cameras down.
    # Each lens gets its own target offset by the same vector. A single shared
    # target would turn the lenses toward one another and change the stereo math.
    inward = np.cross([0, 0, 1], right)
    aim_offset = inward * aim_distance
    aim_offset[2] = aim_height - height

    return parallel_pair(
        center - half_spacing * right,
        center + half_spacing * right,
        aim_offset,
        settings,
    )
