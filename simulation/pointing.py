"""Aim one straight arm at a known target while keeping the sampled pose fixed."""

import argparse
from dataclasses import dataclass
from math import atan2, degrees, hypot

import numpy as np

from kinematics import ArmAngles, torso_axes
from poses import Pose, PoseGenerator, SCENARIOS
from skeleton import Arm, Point, Skeleton
from zones import load_environment


SIDES = ("left", "right")


@dataclass(frozen=True)
class PointingGesture:
    """Record the intended target separately from the generated landmarks."""

    side: str
    target: Point
    angles: ArmAngles
    skeleton: Skeleton

    @property
    def arm(self) -> Arm:
        """Select the person's pointing arm, independent of the camera view."""
        return self.skeleton.left if self.side == "left" else self.skeleton.right

    @property
    def direction(self):
        """Recover a unit pointing direction using only the elbow and wrist."""
        forearm = np.subtract(self.arm.wrist, self.arm.elbow)
        return forearm / np.linalg.norm(forearm)

    @property
    def beyond_tip_in(self):
        """Signed distance along the ray. Negative means the hand passed the target."""
        return float(np.subtract(self.target, self.arm.index_tip) @ self.direction)

    @property
    def warnings(self):
        """Flag ideal directions that may require a different starting pose."""
        issues = []
        if abs(self.angles.outward_deg) > 90 + 1e-9:
            issues.append("behind torso")
        if self.beyond_tip_in < -1e-9:
            issues.append("past target")
        return tuple(issues)


def point_at(pose: Pose, target: Point, side: str) -> PointingGesture:
    """Solve the shoulder angles for an extended arm and aligned index finger."""
    if side not in SIDES:
        raise ValueError("Choose the left or right arm")

    target = np.asarray(target, dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("The target needs three finite coordinates")

    # The same lamp gives a different direction from each shoulder. Using
    # the torso midpoint would make both hands miss by a shoulder offset.
    resting = pose.skeleton()
    shoulder = resting.left.shoulder if side == "left" else resting.right.shoulder
    offset = target - shoulder
    if np.linalg.norm(offset) < 1e-9:
        raise ValueError("The target and pointing shoulder coincide")

    # Express the room displacement in the person's frame. When lying on
    # your back, for example, forward points toward the ceiling.
    forward, left, up = torso_axes(pose.yaw_deg, pose.lean_deg)
    ahead = offset @ forward
    outward = offset @ left if side == "left" else -(offset @ left)
    height = offset @ up

    # A vertical reach has no unique horizontal angle. Use zero so tiny
    # roundoff errors cannot flip the arm from one side to the other.
    horizontal = hypot(ahead, outward)
    angles = ArmAngles(
        outward_deg=degrees(atan2(outward, ahead)) if horizontal > 1e-10 else 0,
        elevation_deg=degrees(atan2(height, horizontal)),
    )

    # Forward kinematics keeps all three measured lengths intact, even
    # when the target is closer to the shoulder than the fingertip.
    skeleton = (
        pose.skeleton(left=angles) if side == "left" else pose.skeleton(right=angles)
    )
    return PointingGesture(side, tuple(target.tolist()), angles, skeleton)


def main():
    """Compare both arms and all lamps from the same repeatable starting poses."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--example", action="store_true", help="Use synthetic measurements"
    )
    parser.add_argument("--scenario", choices=SCENARIOS, help="Limit to one posture")
    parser.add_argument("--lamp", help="Lamp name from room.json")
    parser.add_argument("--arm", choices=SIDES, help="Limit to one pointing arm")
    parser.add_argument("--seed", type=int, default=0, help="Same seed as poses.py")
    parser.add_argument(
        "--landmarks", action="store_true", help="Print the four arm points in inches"
    )
    args = parser.parse_args()

    room, body, experiment = load_environment(args.example)
    generator = PoseGenerator(room, body, experiment)
    if args.seed < 0:
        parser.error("Use a nonnegative seed")
    if args.lamp is not None and args.lamp not in room.lamps:
        parser.error("Choose a lamp from " + ", ".join(room.lamps))

    scenarios = [args.scenario] if args.scenario else SCENARIOS
    lamps = [args.lamp] if args.lamp else room.lamps
    sides = [args.arm] if args.arm else SIDES

    print("Scenario   Lamp       Arm     Outward°   Elevation°   Beyond tip (in)")
    for scenario in scenarios:
        try:
            pose = generator.generate(scenario, seed=args.seed)[0]
        except ValueError as error:
            if args.scenario:
                parser.error(str(error))
            print(f"{scenario:<10} unavailable ({error})")
            continue

        for lamp in lamps:
            for side in sides:
                gesture = point_at(pose, room.lamps[lamp], side)
                angles = gesture.angles
                print(
                    f"{scenario:<10} {lamp:<10} {side:<6}"
                    f"{angles.outward_deg:9.1f} {angles.elevation_deg:12.1f}"
                    f"{gesture.beyond_tip_in:17.1f}  {', '.join(gesture.warnings)}".rstrip()
                )
                if args.landmarks:
                    print("    Shoulder, elbow, wrist, index tip in room XYZ")
                    print(gesture.arm.points.round(2))


if __name__ == "__main__":
    main()
