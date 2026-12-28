"""Generate repeatable upper-body poses for the five bedroom scenarios."""

import argparse
from dataclasses import dataclass

import numpy as np

from kinematics import ArmAngles, RESTING_ARM, forward_kinematics, torso_axes
from skeleton import BodyMeasurements, Point, Skeleton
from zones import load_environment, sample_zones


# Each scenario uses the same floor cells and heights as its coverage report.
SCENARIOS = {
    "standing": "Open floor",
    "desk": "Desk chair",
    "lying": "Lying down",
    "upright": "Bed upright",
    "entering": "Entrance",
}


@dataclass(frozen=True)
class Pose:
    """Keep the torso fixed so either arm can be tested from the same position."""

    scenario: str
    body: BodyMeasurements
    shoulder_center: Point
    yaw_deg: float
    lean_deg: float
    resting_arm: ArmAngles
    twist_deg: float = 0

    @property
    def axes(self):
        """Use the same chest orientation when aiming, drawing and checking reach."""
        return torso_axes(self.yaw_deg, self.lean_deg, twist_deg=self.twist_deg)

    def skeleton(self, *, left=None, right=None) -> Skeleton:
        """Override either resting arm without changing the original pose."""
        return forward_kinematics(
            self.body,
            self.shoulder_center,
            yaw_deg=self.yaw_deg,
            lean_deg=self.lean_deg,
            twist_deg=self.twist_deg,
            left=self.resting_arm if left is None else left,
            right=self.resting_arm if right is None else right,
        )


def _posture(scenario, rng):
    """Choose yaw, forward lean and a relaxed arm position, all in degrees."""
    if scenario == "standing":
        return rng.uniform(-180, 180), 0, RESTING_ARM

    if scenario == "entering":
        # The recess is on the left. Face into the room, roughly along -X.
        return rng.uniform(-110, -70), 0, RESTING_ARM

    if scenario == "desk":
        # Face the desk with lowered elbows and forearms over the worktop.
        arms = ArmAngles(elevation_deg=-90, elbow_deg=110)
        return rng.uniform(-20, 20), 0, arms

    # The headboard is at X = 0. A quarter turn to the left puts the
    # feet toward +X. Leaning back 90 degrees then points the chest up.
    if scenario == "lying":
        arms = ArmAngles(elevation_deg=-90, elbow_deg=12)
        return 90, rng.uniform(-90, -80), arms

    # Sit up in bed with a small recline and hands above the lap.
    arms = ArmAngles(elevation_deg=-90, elbow_deg=75)
    return rng.uniform(75, 105), rng.uniform(-15, 0), arms


def _candidate_centers(room, body, scenario, points):
    """Narrow the coverage grid to plausible shoulder positions before sampling."""
    if scenario == "desk":
        # Leave room for small shifts without sliding off the chair.
        chair = room.furniture["desk_chair"]
        midpoint = (chair.upper + chair.origin) / 2
        offset = np.abs(points[:, :2] - midpoint[:2])
        return points[np.all(offset <= np.array(chair.size[:2]) / 5, axis=1)]

    if scenario == "lying":
        # Approximate a straight body along X. Reserve space for both the
        # head and the legs even though the skeleton only models the arms.
        bed = room.furniture["bed"]
        head_space = body.standing_height - body.standing_shoulder_height
        first = bed.origin[0] + head_space
        last = bed.upper[0] - body.standing_shoulder_height
        return points[(points[:, 0] >= first) & (points[:, 0] <= last)]

    return points


def _has_turning_space(room, center, radius):
    """Keep a shoulder-width circle clear of walls and furniture footprints."""
    # Project onto each wall segment. Clamping to the ends also handles
    # the inside corner of the entrance and its diagonal outer wall.
    starts = room.floor[:, :2]
    edges = np.roll(starts, -1, axis=0) - starts
    along = np.sum((center - starts) * edges, axis=1) / np.sum(edges**2, axis=1)
    closest = starts + np.clip(along, 0, 1)[:, None] * edges
    if np.any(np.linalg.norm(closest - center, axis=1) < radius):
        return False

    for box in room.furniture.values():
        nearest = np.clip(center, box.origin[:2], box.upper[:2])
        if np.linalg.norm(center - nearest) < radius:
            return False

    return True


def _fits(room, pose):
    """Screen resting poses against room bounds and their supporting furniture."""
    if pose.scenario in ("standing", "entering"):
        center = np.array(pose.shoulder_center[:2])
        if pose.body.standing_height > room.height:
            return False
        if not _has_turning_space(room, center, pose.body.shoulder_width / 2):
            return False

    points = pose.skeleton().arm_points.reshape(-1, 3)
    if not all(room.contains(point) for point in points):
        return False

    if pose.scenario in ("lying", "upright"):
        # Both arms should start over the mattress, with no joint below its top.
        bed = room.furniture["bed"]
        return (
            np.all(points[:, :2] >= bed.origin[:2])
            and np.all(points[:, :2] <= bed.upper[:2])
            and np.all(points[:, 2] >= bed.upper[2])
        )

    return True


class PoseGenerator:
    """Build the room grid once and sample it repeatedly without using a camera."""

    def __init__(self, room, body_config, experiment):
        self.room = room
        self.body = BodyMeasurements.from_config(body_config)
        zones = sample_zones(room, body_config, experiment)
        self.zones = {zone.name: zone for zone in zones}

    def generate(self, scenario, *, count=1, seed=0) -> list[Pose]:
        """Return a reproducible batch or explain why this scenario cannot fit."""
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario: {scenario}")
        if count < 1:
            raise ValueError("Pose count must be positive")

        zone = self.zones[SCENARIOS[scenario]]
        points = _candidate_centers(self.room, self.body, scenario, zone.points)
        if not len(points):
            raise ValueError(f"No sample positions in {zone.name}")

        # A local generator makes a scenario reproducible when run on its own
        # or as part of a complete comparison. Never change NumPy's global seed.
        rng = np.random.default_rng(seed)
        poses = []
        for _ in range(count):
            # Limit retries so an incompatible room or height fails explicitly.
            for _ in range(250):
                center = points[rng.integers(len(points))]
                yaw, lean, arms = _posture(scenario, rng)
                pose = Pose(
                    scenario, self.body, tuple(center.tolist()), yaw, lean, arms
                )
                if _fits(self.room, pose):
                    poses.append(pose)
                    break
            else:
                raise ValueError(
                    f"Could not fit a resting pose in {zone.name} after 250 attempts"
                )

        return poses


def main():
    """Report sampled positions and angles without opening a 3D viewer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--example", action="store_true", help="Use synthetic measurements"
    )
    parser.add_argument("--scenario", choices=SCENARIOS, help="Show only one scenario")
    parser.add_argument("--count", type=int, default=1, help="Poses per scenario")
    parser.add_argument(
        "--seed", type=int, default=0, help="Repeat a particular sample"
    )
    args = parser.parse_args()

    if args.seed < 0 or args.count < 1:
        parser.error("Use a nonnegative seed and a positive count")

    generator = PoseGenerator(*load_environment(args.example))
    scenarios = [args.scenario] if args.scenario else SCENARIOS
    print("Scenario       Shoulder midpoint (in)      Yaw     Lean   (degrees)")
    for scenario in scenarios:
        try:
            poses = generator.generate(scenario, count=args.count, seed=args.seed)
        except ValueError as error:
            if args.scenario:
                parser.error(str(error))
            print(f"{scenario:<12} unavailable ({error})")
            continue

        for pose in poses:
            x, y, z = pose.shoulder_center
            print(
                f"{scenario:<12} ({x:6.2f}, {y:6.2f}, {z:6.2f})"
                f" {pose.yaw_deg:8.1f} {pose.lean_deg:8.1f}"
            )


if __name__ == "__main__":
    main()
