"""Rank lamps from one reconstructed wrist ray without access to the intended target."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from direction import PointingRay, angular_error_deg


@dataclass(frozen=True)
class Decision:
    """A rejected gesture keeps its scores so we can explain the miss."""

    lamp: str | None
    reason: str
    angles_deg: dict[str, float]


@dataclass(frozen=True)
class SelectionRules:
    """Provisional thresholds for one frame. Smaller angular errors rank first."""

    max_angle_deg: float = 15
    min_gap_deg: float = 5

    def __post_init__(self):
        if not 0 < self.max_angle_deg < 90:
            raise ValueError("Maximum angle must be between 0 and 90 degrees")
        if not 0 <= self.min_gap_deg <= 90:
            raise ValueError("Minimum gap must be between 0 and 90 degrees")

    def select(self, ray: PointingRay, lamps) -> Decision:
        """Compare the wrist-to-lamp bearings with the forearm direction."""
        origin = np.asarray(ray.origin_in, dtype=float)
        direction = np.asarray(ray.direction, dtype=float)
        if origin.shape != (3,) or direction.shape != (3,):
            raise ValueError("Select a lamp from one wrist and direction at a time")

        length = np.linalg.norm(direction)
        if not np.isfinite(origin).all() or not isfinite(length) or length < 1e-10:
            return Decision(None, "No direction", {})
        direction = direction / length

        angles = {}
        for name, center in lamps.items():
            offset = np.subtract(center, origin)
            distance = np.linalg.norm(offset)
            # A lamp at the wrist has no bearing. Targets behind the wrist
            # or perpendicular to the forearm cannot win or create a tie.
            if not isfinite(distance) or distance < 1e-10 or offset @ direction <= 0:
                continue
            angles[name] = float(angular_error_deg(direction, offset / distance))

        if not angles:
            return Decision(None, "No lamp ahead", angles)

        ranked = sorted(angles, key=angles.get)
        best = ranked[0]
        if angles[best] > self.max_angle_deg + 1e-9:
            return Decision(None, "Outside angle", angles)

        # Include the runner-up even when it sits just beyond the cutoff.
        # Equal scores always abstain, regardless of dictionary order.
        if len(ranked) > 1:
            gap = angles[ranked[1]] - angles[best]
            if gap <= 1e-9 or gap < self.min_gap_deg - 1e-9:
                return Decision(None, "Ambiguous", angles)
        return Decision(best, "Selected", angles)


def add_selection_arguments(parser):
    """Allow a single replay and a batch to use identical decision cutoffs."""
    parser.add_argument(
        "--max-angle",
        type=float,
        default=SelectionRules.max_angle_deg,
        help="Largest accepted angle in degrees",
    )
    parser.add_argument(
        "--min-gap",
        type=float,
        default=SelectionRules.min_gap_deg,
        help="Minimum lead over the next lamp in degrees",
    )
