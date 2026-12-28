"""Model a room in inches with X pointing left, Y toward the bed, and Z upward."""

import argparse
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path

import numpy as np

CONFIG = Path(__file__).resolve().parent / "config"


@dataclass(frozen=True)
class Box:
    """Represent furniture as an axis-aligned box with its origin at the minimum corner (smallest XYZ coordinates)."""

    origin: tuple[float, float, float]
    size: tuple[float, float, float]

    def __post_init__(self):
        """Reject nonfinite coordinates, nonfinite dimensions, and nonpositive dimensions."""
        if not np.isfinite([self.origin, self.size]).all() or min(self.size) <= 0:
            raise ValueError("Box coordinates must be finite and dimensions positive")

    @property
    def upper(self):
        """Return the maximum X, Y, and Z coordinates of the box."""
        return np.add(self.origin, self.size)

    @property
    def vertices(self):
        """Return the eight corners in perimeter order, bottom face first."""
        min_x, min_y, min_z = self.origin
        max_x, max_y, max_z = self.upper

        footprint = [
            (min_x, min_y),
            (max_x, min_y),
            (max_x, max_y),
            (min_x, max_y),
        ]

        return np.array([(x, y, z) for z in (min_z, max_z) for x, y in footprint])

    def overlaps(self, other):
        """Return True if the boxes overlap by a positive distance along all three axes."""
        lower_corner = np.maximum(self.origin, other.origin)
        upper_corner = np.minimum(self.upper, other.upper)

        # A shared face has zero thickness, so touching boxes are allowed.
        return (upper_corner > lower_corner).all()


def floor_outline(dimensions, estimates):
    """Return floor vertices in perimeter order, including any entrance recess and angled wall."""
    width, depth = dimensions["width"], dimensions["depth"]
    entrance_width = dimensions["width_at_entrance"]

    if not 0 < width <= entrance_width or not depth > 0:
        raise ValueError("Invalid room dimensions")

    points = [(0, 0), (width, 0)]

    if entrance_width == width:
        points.append((width, depth))
    else:
        # Use estimates only for missing entrance measurements.
        recess_y = dimensions["recess_start_y"]
        if recess_y is None:
            recess_y = estimates["recess_start_y"]

        diagonal_start, diagonal_end = (
            dimensions["angled_corner_endpoints"]
            or estimates["angled_corner_endpoints"]
        )

        starts_on_outer_wall = (
            diagonal_start[0] == entrance_width and recess_y < diagonal_start[1] < depth
        )
        ends_on_bed_wall = (
            diagonal_end[1] == depth and 0 < diagonal_end[0] < entrance_width
        )

        if not (recess_y > 0 and starts_on_outer_wall and ends_on_bed_wall):
            raise ValueError("Entrance must join the outer wall to the bed wall")

        points.extend(
            [
                (width, recess_y),
                (entrance_width, recess_y),
                diagonal_start,
                diagonal_end,
            ]
        )

    points.append((0, depth))

    return np.array([(x, y, 0) for x, y in points], dtype=float)


@dataclass(frozen=True)
class Closet:
    """Closed doors occupy a vertical plane on the left wall."""

    start_y: float
    width: float
    height: float
    door_count: int

    @property
    def end_y(self):
        """Locate the far jamb relative to the desk wall."""
        return self.start_y + self.width

    @property
    def edges(self):
        """Divide the opening into equal leaves when individual widths are unknown."""
        return np.linspace(self.start_y, self.end_y, self.door_count + 1)


@dataclass
class Room:
    """Represent a room by its floor outline, ceiling height, furniture boxes, and lamp positions."""

    floor: np.ndarray
    height: float
    furniture: dict[str, Box]
    lamps: dict[str, np.ndarray]
    closet: Closet | None = None

    @property
    def walls(self):
        """Return one wall per floor edge, connecting the last vertex back to the first."""
        edge_ends = np.roll(self.floor, -1, axis=0)
        ceiling_offset = [0, 0, self.height]

        return np.stack(
            [
                self.floor,
                edge_ends,
                edge_ends + ceiling_offset,
                self.floor + ceiling_offset,
            ],
            axis=1,
        )

    def contains(self, point):
        """Return True if the point lies inside the room or on its boundary."""
        x, y, z = point

        if not (0 <= z <= self.height and 0 <= y <= self.floor[-1, 1]):
            return False

        # The right wall is at x = 0. Find the opposite wall at the given y.
        # At the recess boundary, both widths apply, so use the larger one.
        wall_limits = []
        for edge_start, edge_end in zip(self.floor, self.floor[1:]):
            start_x, start_y, _ = edge_start
            end_x, end_y, _ = edge_end

            if start_y < end_y and start_y <= y <= end_y:
                wall_x = np.interp(y, [start_y, end_y], [start_x, end_x])
                wall_limits.append(wall_x)

        return 0 <= x <= max(wall_limits)

    def validate(self):
        """Raise ValueError for overlapping furniture or any furniture corner or lamp outside the room."""
        for name, box in self.furniture.items():
            if not all(self.contains(corner) for corner in box.vertices):
                raise ValueError(f"{name} extends outside the room")

        for first, second in combinations(self.furniture, 2):
            if self.furniture[first].overlaps(self.furniture[second]):
                raise ValueError(f"{first} overlaps {second}")

        for name, target in self.lamps.items():
            if not self.contains(target):
                raise ValueError(f"{name} lamp is outside the room")


def build_room(config):
    """Build and validate a room from the configured dimensions, furniture layout, and lamp positions."""
    if config["units"] != "inches":
        raise ValueError("Expected inches")

    dimensions, layout = config["room"], config["layout"]
    estimates = config.get("estimates", {})
    width, depth = dimensions["width"], dimensions["depth"]

    sizes = {}
    for name, item in config["furniture"].items():
        # Use the configured estimate for each missing furniture dimension.
        sizes[name] = tuple(
            item[axis] if item[axis] is not None else estimates[f"{name}_{axis}"]
            for axis in ("width", "depth", "height")
        )

    boxes = {}

    def place(name, x, y):
        """Place the furniture box on the floor with its origin at (x, y, 0)."""
        boxes[name] = Box((x, y, 0), sizes[name])

    # Measure the desk offset from the right wall using the dresser width and gap.
    place("dresser", 0, 0)
    desk_gap = layout["estimated_desk_dresser_gap"]
    if desk_gap < 0 or (desk_gap == 0) != layout["desk_touches_dresser"]:
        raise ValueError("Desk gap conflicts with the contact setting")

    desk_x = sizes["dresser"][0] + desk_gap
    place("desk", desk_x, 0)

    if "box_storage" in sizes:
        place("box_storage", width - sizes["box_storage"][0], 0)

    # Align the center of the chair with the center of the desk along the X axis.
    desk_width, desk_depth, _ = sizes["desk"]
    chair_width = sizes["desk_chair"][0]

    chair_x = desk_x + (desk_width - chair_width) / 2
    chair_y = desk_depth + layout.get("chair_gap_from_desk", 0)
    place("desk_chair", chair_x, chair_y)

    # The nightstand touches the side of the bed facing the desk.
    bed_y = depth - sizes["bed"][1]
    place("bed", 0, bed_y)
    place("nightstand", 0, bed_y - sizes["nightstand"][1])

    if "small_dresser" in sizes:
        place("small_dresser", sizes["bed"][0], depth - sizes["small_dresser"][1])

    if "keyboard" in sizes:
        keyboard_left = (
            dimensions["width_at_entrance"]
            - layout["keyboard_offset_from_entrance_wall"]
        )
        place(
            "keyboard",
            keyboard_left - sizes["keyboard"][0],
            depth - sizes["keyboard"][1],
        )

    if sizes.keys() != boxes.keys():
        raise ValueError(f"Missing placement rules for {sizes.keys() - boxes.keys()}")

    lamps = {
        name: np.array(lamp["position"], dtype=float)
        for name, lamp in config["lamps"].items()
    }

    floor = floor_outline(dimensions, estimates)
    closet = None

    if "closet" in config:
        opening = config["closet"]
        if opening["wall"] != "left":
            raise ValueError("The closet model uses the left wall")

        closet = Closet(
            start_y=opening["offset_from_desk_wall"],
            width=opening["width"],
            height=opening["approximate_height"],
            door_count=opening["door_count"],
        )

        # The left wall ends at the first turn into the entrance recess.
        if not 0 <= closet.start_y < closet.end_y <= floor[2, 1]:
            raise ValueError("Closet opening must fit the straight left wall")
        if not 0 < closet.height < dimensions["approximate_ceiling_height"]:
            raise ValueError("Closet height must be below the ceiling")
        if not isinstance(closet.door_count, int) or closet.door_count < 1:
            raise ValueError("Closet needs at least one door")

    room = Room(
        floor=floor,
        closet=closet,
        height=dimensions["approximate_ceiling_height"],
        furniture=boxes,
        lamps=lamps,
    )
    room.validate()
    return room


def load_config(example=False):
    """Use the same room file for the geometry report and both visualizations."""
    config_path = CONFIG / "room.json"
    if example or not config_path.exists():
        config_path = CONFIG / "examples" / "room.json"

    config = json.loads(config_path.read_text(encoding="utf-8"))
    return config_path, config


def main():
    """Load the selected room and print its floor outline, furniture bounds, and lamp positions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", action="store_true", help="Use the synthetic room")
    args = parser.parse_args()

    config_path, config = load_config(args.example)
    room = build_room(config)

    print(
        f"{config_path.relative_to(CONFIG.parent)} | inches | {len(room.walls)} walls"
    )
    print("Floor XY:", room.floor[:, :2].tolist())

    for name, box in room.furniture.items():
        print(f"{name:16} {box.origin} to {tuple(box.upper.tolist())}")

    for name, point in room.lamps.items():
        print(f"{name + ' lamp':16} {tuple(point.tolist())}")


if __name__ == "__main__":
    main()
