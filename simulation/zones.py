"""Use the same room regions and shoulder heights for coverage and poses."""

from dataclasses import dataclass
import json

from matplotlib.path import Path as PolygonPath
import numpy as np

from room import CONFIG, build_room, load_config
from skeleton import BodyMeasurements


def load_environment(example=False):
    """Load body and room measurements from the same directory."""
    room_path, config = load_config(example)
    body_path = room_path.with_name("body.json")
    body = json.loads(body_path.read_text(encoding="utf-8"))

    experiment_path = CONFIG / "coverage.json"
    if example or not experiment_path.exists():
        experiment_path = CONFIG / "examples" / "coverage.json"

    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    return build_room(config), body, experiment


@dataclass
class Zone:
    """A horizontal grid of possible shoulder locations, measured in inches."""

    name: str
    height: float
    points: np.ndarray


def sample_zones(room, body, experiment):
    """Use the same floor grid for every mount so comparisons are repeatable."""
    step = experiment["grid_step_in"]
    if not np.isfinite(step) or step <= 0:
        raise ValueError("The sampling interval must be positive and finite")

    # Sample at cell centers to avoid counting a shared edge twice.
    width, depth, _ = room.floor.max(axis=0)
    # Bound memory use when someone accidentally supplies a tiny grid step.
    if width * depth / step / step > 1_000_000:
        raise ValueError("Use a coarser grid to stay below one million samples")
    x, y = np.meshgrid(
        np.arange(step / 2, width, step), np.arange(step / 2, depth, step)
    )
    grid = np.column_stack([x.ravel(), y.ravel()])
    floor = PolygonPath(room.floor[:, :2])
    points = grid[floor.contains_points(grid)]

    def footprint(box):
        """Select the rectangle beneath a piece of furniture, regardless of height."""
        return np.all((points >= box.origin[:2]) & (points < box.upper[:2]), axis=1)

    # Keep the entrance separate so a large open floor cannot hide a poor
    # view of someone entering. A rectangular example has no measured recess.
    entrance = points[:, 0] >= room.floor[1, 0]
    open_floor = ~entrance
    for box in room.furniture.values():
        open_floor &= ~footprint(box)

    bed = room.furniture["bed"]
    head_half = footprint(bed) & (points[:, 0] < bed.origin[0] + bed.size[0] / 2)
    chair = footprint(room.furniture["desk_chair"])

    # Keep the original measurements intact. Use mattress-relative estimates
    # only when a shoulder height has not been measured.
    measurements = BodyMeasurements.from_config(body)
    lying = measurements.lying_shoulder_height
    if lying is None:
        lying = bed.upper[2] + experiment["lying_shoulder_above_bed_in"]

    upright = measurements.upright_bed_shoulder_height
    if upright is None:
        upright = bed.upper[2] + experiment["upright_shoulder_above_bed_in"]

    def zone(name, height, mask):
        """Lift selected floor cells to the shoulder height for this pose."""
        if not 0 <= height <= room.height:
            raise ValueError(f"{name} height is outside the room")
        positions = np.column_stack([points[mask], np.full(mask.sum(), height)])
        return Zone(name, float(height), positions)

    standing = measurements.standing_shoulder_height
    seated = measurements.seated_shoulder_height
    return [
        zone("Desk chair", seated, chair),
        zone("Lying down", lying, head_half),
        zone("Bed upright", upright, head_half),
        zone("Open floor", standing, open_floor),
        zone("Entrance", standing, entrance),
        zone("Whole room", seated, np.ones(len(points), dtype=bool)),
    ]
