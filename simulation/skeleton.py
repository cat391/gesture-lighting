"""Upper-body measurements and reference landmarks for the pointing simulation."""

import argparse
from dataclasses import dataclass, fields
import json
from math import isfinite
from pathlib import Path

import numpy as np


CONFIG = Path(__file__).resolve().parent / "config"
Point = tuple[float, float, float]


@dataclass(frozen=True)
class BodyMeasurements:
    """Lengths in inches. Shoulder heights are measured from the floor."""

    standing_height: float
    standing_shoulder_height: float
    seated_height: float
    seated_shoulder_height: float
    shoulder_width: float
    upper_arm_length: float
    forearm_length: float
    wrist_to_index_tip: float
    lying_shoulder_height: float | None = None
    upright_bed_shoulder_height: float | None = None
    mid_torso_circumference: float | None = None

    def __post_init__(self):
        """Allow unknown optional dimensions while rejecting nonpositive lengths."""
        optional = {
            "lying_shoulder_height",
            "upright_bed_shoulder_height",
            "mid_torso_circumference",
        }

        for field in fields(self):
            value = getattr(self, field.name)
            if field.name in optional and value is None:
                continue

            # JSON booleans behave like integers in Python. Reject them here
            # so a stray true cannot silently become a one-inch measurement.
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f"{field.name} must be a positive, finite length")

        if self.standing_shoulder_height >= self.standing_height:
            raise ValueError("Standing shoulders must be below standing height")
        if self.seated_shoulder_height >= self.seated_height:
            raise ValueError("Seated shoulders must be below seated height")

    @classmethod
    def from_config(cls, config):
        """Read the shared arm measurements from a body.json dictionary."""
        if config.get("units") != "inches" or config.get("height_reference") != "Floor":
            raise ValueError("Use inches and measure shoulder heights from the floor")

        pointing = config.get("pointing")
        if not isinstance(pointing, dict) or pointing.get("arms") not in (
            ["left", "right"],
            ["right", "left"],
        ):
            raise ValueError("The skeleton requires left and right arms")
        if pointing.get("assume_equal_arm_lengths") is not True:
            raise ValueError("This model uses one set of lengths for both arms")

        return cls(**{field.name: config.get(field.name) for field in fields(cls)})

    @property
    def wrist_reach(self):
        """Maximum shoulder-to-wrist distance with the elbow straight."""
        return self.upper_arm_length + self.forearm_length

    @property
    def fingertip_reach(self):
        """Maximum reach when the index finger continues the forearm line."""
        return self.wrist_reach + self.wrist_to_index_tip


@dataclass(frozen=True)
class Arm:
    """Four landmarks in anatomical order, from shoulder to index fingertip."""

    shoulder: Point
    elbow: Point
    wrist: Point
    index_tip: Point

    @property
    def points(self):
        """Return a fresh 4 by 3 XYZ array in shoulder-to-tip order."""
        return np.array(
            [self.shoulder, self.elbow, self.wrist, self.index_tip], dtype=float
        )

    @property
    def segment_lengths(self):
        """Measure the three connected segments even when the elbow is bent."""
        offsets = np.diff(self.points, axis=0)
        return np.linalg.norm(offsets, axis=1)


@dataclass(frozen=True)
class Skeleton:
    """One upper-body snapshot. Left and right always refer to the person."""

    body: BodyMeasurements
    left: Arm
    right: Arm

    def __post_init__(self):
        """Check the shoulder span and each segment independently of orientation."""
        expected = (
            self.body.upper_arm_length,
            self.body.forearm_length,
            self.body.wrist_to_index_tip,
        )

        for side, arm in (("left", self.left), ("right", self.right)):
            if arm.points.shape != (4, 3) or not np.isfinite(arm.points).all():
                raise ValueError(f"The {side} arm needs four finite XYZ points")
            if not np.allclose(arm.segment_lengths, expected, rtol=0, atol=1e-7):
                raise ValueError(f"The {side} arm does not match the measured lengths")

        span = np.linalg.norm(np.subtract(self.left.shoulder, self.right.shoulder))
        if not np.isclose(span, self.body.shoulder_width, rtol=0, atol=1e-7):
            raise ValueError("Shoulder spacing does not match the measured width")

    @property
    def shoulder_center(self):
        """Use the midpoint between shoulders as the torso reference point."""
        return np.mean([self.left.shoulder, self.right.shoulder], axis=0)

    @property
    def arm_points(self):
        """Stack left then right into a (2, 4, 3) array for camera projection."""
        return np.stack([self.left.points, self.right.points])

    @classmethod
    def reference(cls, body):
        """Build a straight-arm T reference centered between the shoulders."""
        # Face the desk wall (-Y). In this orientation the person's left
        # shoulder lies along +X. Camera labels never determine body sides.
        half_width = body.shoulder_width / 2

        def extended_arm(sign):
            """Mirror the measured offsets across the torso centerline."""
            return Arm(
                shoulder=(sign * half_width, 0, 0),
                elbow=(sign * (half_width + body.upper_arm_length), 0, 0),
                wrist=(sign * (half_width + body.wrist_reach), 0, 0),
                index_tip=(sign * (half_width + body.fingertip_reach), 0, 0),
            )

        return cls(body, left=extended_arm(1), right=extended_arm(-1))


def main():
    """Print a measurement audit without assigning a pose in the bedroom."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--example", action="store_true", help="Use synthetic measurements"
    )
    args = parser.parse_args()

    path = CONFIG / "body.json"
    if args.example or not path.exists():
        path = CONFIG / "examples" / "body.json"

    body = BodyMeasurements.from_config(json.loads(path.read_text(encoding="utf-8")))
    skeleton = Skeleton.reference(body)
    span = np.linalg.norm(
        np.subtract(skeleton.left.index_tip, skeleton.right.index_tip)
    )

    print(f"Reference skeleton from {path.relative_to(CONFIG.parent)}")
    print(f"Shoulder to wrist: {body.wrist_reach:g} in")
    print(f"Shoulder to fingertip: {body.fingertip_reach:g} in")
    print(f"Fingertip span: {span:g} in")
    print("Local X in inches, with the shoulder midpoint at zero")
    print("             Shoulder     Elbow     Wrist       Tip")
    for name, arm in (("Left", skeleton.left), ("Right", skeleton.right)):
        offsets = "".join(f"{x:10g}" for x in arm.points[:, 0])
        print(f"{name:<11}{offsets}")


if __name__ == "__main__":
    main()
