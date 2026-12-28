"""Aim either arm with a bounded body turn and optional elbow flexion."""

import argparse
from dataclasses import dataclass, replace
from math import atan2, degrees, hypot

import numpy as np

from anatomy import DEFAULT_LIMITS, obstruction, turn_candidates
from bent_reach import bent_angles
from kinematics import ArmAngles
from landmark_noise import LandmarkNoise, add_noise_arguments
from placement import DEFAULT_MOUNT, load_camera_settings, place_cameras
from poses import Pose, PoseGenerator, SCENARIOS
from visibility import assess_visibility, LANDMARKS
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
    pose: Pose
    pivot_deg: float = 0

    @property
    def arm(self) -> Arm:
        """Select the person's pointing arm, independent of the camera view."""
        return self.skeleton.left if self.side == "left" else self.skeleton.right

    @property
    def resting_arm(self):
        """The opposite arm rotates with the torso, even when it stays down."""
        return self.skeleton.right if self.side == "left" else self.skeleton.left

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


class UnreachableTarget(ValueError):
    """No permitted turn and arm position give a clear reach from this sample."""


def _validate_target(target, side):
    """Validate before trying alternate turns so bad inputs are never hidden."""
    if side not in SIDES:
        raise ValueError("Choose the left or right arm")

    target = np.asarray(target, dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("The target needs three finite coordinates")

    return target


def _aim(pose, target, side):
    """Resolve the lamp relative to the shoulder after this particular turn."""
    # The same lamp gives a different direction from each shoulder. Using
    # the torso midpoint would make both hands miss by a shoulder offset.
    forward, left, up = pose.axes
    lateral = left if side == "left" else -left
    shoulder = pose.shoulder_center + lateral * (pose.body.shoulder_width / 2)
    offset = target - shoulder
    distance = float(np.linalg.norm(offset))
    if distance < 1e-9:
        raise ValueError("The target and pointing shoulder coincide")

    # Express the room displacement in the person's frame. When lying on
    # your back, for example, forward points toward the ceiling.
    ahead = offset @ forward
    outward = offset @ lateral
    height = offset @ up

    # A vertical reach has no unique horizontal angle. Use zero so tiny
    # roundoff errors cannot flip the arm from one side to the other.
    horizontal = hypot(ahead, outward)
    angles = ArmAngles(
        outward_deg=degrees(atan2(outward, ahead)) if horizontal > 1e-10 else 0,
        elevation_deg=degrees(atan2(height, horizontal)),
    )

    return angles, distance


def _gesture(pose, target, side, angles, pivot=0):
    """Rebuild both arms together so the resting shoulder follows the turn."""
    skeleton = (
        pose.skeleton(left=angles) if side == "left" else pose.skeleton(right=angles)
    )
    return PointingGesture(side, tuple(target.tolist()), angles, skeleton, pose, pivot)


def ideal_point_at(pose: Pose, target: Point, side: str) -> PointingGesture:
    """Unrestricted mathematical reference for geometry tests only."""
    target = _validate_target(target, side)
    angles, _ = _aim(pose, target, side)
    return _gesture(pose, target, side, angles)


def _resting_obstruction(gesture, room):
    """Test the final posture, including the arm resting on the other side."""
    other = gesture.resting_arm
    pose = gesture.pose
    if room is not None:
        if not all(room.contains(point) for point in other.points):
            return "Resting arm outside room"
        if pose.scenario in ("lying", "upright"):
            if np.any(other.points[:, 2] < room.furniture["bed"].upper[2]):
                return "Resting arm below mattress"
    return None


def _pointing_obstruction(gesture, room):
    """Follow the raised arm through the room and past the resting arm."""
    other = gesture.resting_arm
    return obstruction(gesture.pose, gesture.arm, room, other)


def point_at(
    pose: Pose, target: Point, side: str, *, room=None, limits=DEFAULT_LIMITS
) -> PointingGesture:
    """Try plausible orientations without moving the sampled shoulder midpoint."""
    target = _validate_target(target, side)
    # A target at the initial shoulder has no direction. Reuse this solution
    # for the common case where the person can point without turning.
    initial = _aim(pose, target, side)
    reason = "Outside shoulder range"
    nearby = []

    for candidate in turn_candidates(pose, target, limits):
        try:
            angles, distance = (
                initial if candidate == pose else _aim(candidate, target, side)
            )
        except ValueError:
            # A different turn can move the shoulder onto a very close target.
            continue

        # Preserve the straight-arm model for distant lamps. For targets
        # within one and a half arm lengths, keep this turn as a fallback.
        if limits.elbow_flexion and distance <= 1.5 * pose.body.fingertip_reach:
            nearby.append(candidate)

        if not -limits.cross_body <= angles.outward_deg <= limits.outward:
            continue
        if abs(angles.elevation_deg) > limits.elevation:
            continue
        if distance < pose.body.fingertip_reach - 1e-9:
            reason = "Too close for a straight arm"
            continue

        pivot = candidate.yaw_deg - pose.yaw_deg
        gesture = _gesture(candidate, target, side, angles, pivot)
        blocked = _resting_obstruction(gesture, room) or _pointing_obstruction(
            gesture, room
        )
        if not blocked:
            return gesture
        reason = blocked

    # Try bending only after every straight reach has failed. This keeps
    # the user's preference for pointing with the entire arm whenever possible.
    if nearby:
        reason = "No clear reach within joint limits"
    for candidate in nearby:
        pivot = candidate.yaw_deg - pose.yaw_deg
        for angles in bent_angles(candidate, target, side, limits):
            gesture = _gesture(candidate, target, side, angles, pivot)
            # Changing the pointing elbow cannot move the resting arm.
            resting_issue = _resting_obstruction(gesture, room)
            if resting_issue:
                reason = resting_issue
                break
            blocked = _pointing_obstruction(gesture, room)
            if not blocked:
                return gesture
            reason = blocked

    raise UnreachableTarget(reason)


def print_reconstruction(pair, report, observations):
    """Show only measured pixels and the resulting room coordinates."""
    result = observations.reconstruct(pair)
    print(
        "    Joint          Left (u, v)       Right (u, v)      Room XYZ (in)                   Residual L/R (px)"
    )
    for i, joint in enumerate(LANDMARKS):
        if not result.valid[i]:
            print(
                f"    {joint:<14} {result.status[i]}   /   {report.left.status[i]} and {report.right.status[i]}"
            )
            continue

        left, right = observations.left[i], observations.right[i]
        x, y, z = result.points_in[i]
        left_error, right_error = result.reprojection_error_px[i]
        print(
            f"    {joint:<14} ({left[0]:6.1f}, {left[1]:6.1f})  "
            f"({right[0]:6.1f}, {right[1]:6.1f})  "
            f"({x:7.2f}, {y:7.2f}, {z:7.2f})    {left_error:.2g} / {right_error:.2g}"
        )


def main():
    """Compare both arms and all lamps from the same repeatable starting poses."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--example", action="store_true", help="Use synthetic measurements"
    )
    parser.add_argument("--scenario", choices=SCENARIOS, help="Limit to one posture")
    parser.add_argument("--lamp", help="Lamp name from room.json")
    parser.add_argument("--arm", choices=SIDES, help="Limit to one pointing arm")
    parser.add_argument(
        "--chair-swivel",
        type=float,
        default=DEFAULT_LIMITS.chair_swivel,
        help="Maximum chair turn in either direction, 0 for a fixed seat",
    )
    parser.add_argument("--seed", type=int, default=0, help="Same seed as poses.py")
    parser.add_argument(
        "--visibility",
        action="store_true",
        help="Report per-joint framing, blockers and forearm projection from the corner pair",
    )
    parser.add_argument(
        "--landmarks", action="store_true", help="Print the four arm points in inches"
    )
    parser.add_argument(
        "--mount",
        choices=("dresser", "corner"),
        default=DEFAULT_MOUNT,
        help="Choose the dresser or the original closet corner",
    )
    parser.add_argument(
        "--max-elbow",
        type=float,
        default=DEFAULT_LIMITS.elbow_flexion,
        help="Maximum pointing elbow bend in degrees, 0 for straight arms only",
    )
    parser.add_argument(
        "--reconstruct",
        action="store_true",
        help="Recover room XYZ from the two camera views for each shared joint",
    )
    add_noise_arguments(parser)
    args = parser.parse_args()

    try:
        noise = LandmarkNoise(args.noise_px or 0, args.noise_seed)
        limits = replace(
            DEFAULT_LIMITS, chair_swivel=args.chair_swivel, elbow_flexion=args.max_elbow
        )
    except ValueError as error:
        parser.error(str(error))

    room, body, experiment = load_environment(args.example)
    generator = PoseGenerator(room, body, experiment)
    pair = None
    reconstruct = args.reconstruct or args.noise_px is not None
    if args.visibility or reconstruct:
        try:
            pair = place_cameras(room, args.mount, load_camera_settings(args.example))
        except ValueError as error:
            parser.error(str(error))
    if args.seed < 0:
        parser.error("Use a nonnegative seed")
    if args.lamp is not None and args.lamp not in room.lamps:
        parser.error("Choose a lamp from " + ", ".join(room.lamps))

    scenarios = [args.scenario] if args.scenario else SCENARIOS
    lamps = [args.lamp] if args.lamp else room.lamps
    sides = [args.arm] if args.arm else SIDES

    if noise.sigma_px:
        print(
            f"Landmark noise   σ = {noise.sigma_px:g} px per axis   /   Seed {noise.seed}"
        )
    print(
        "Scenario   Lamp       Arm     Outward°   Elevation°   Beyond tip (in)    Pivot°   Twist°   Elbow°"
    )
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
                try:
                    gesture = point_at(
                        pose, room.lamps[lamp], side, room=room, limits=limits
                    )
                except UnreachableTarget as error:
                    print(f"{scenario:<10} {lamp:<10} {side:<6} Unreachable   {error}")
                    continue
                angles = gesture.angles
                print(
                    f"{scenario:<10} {lamp:<10} {side:<6}"
                    f"{angles.outward_deg:9.1f} {angles.elevation_deg:12.1f}"
                    f"{gesture.beyond_tip_in:17.1f} {gesture.pivot_deg:9.1f} {gesture.pose.twist_deg:8.1f} {angles.elbow_deg:8.1f}"
                )
                if args.landmarks:
                    print("    Shoulder, elbow, wrist, index tip in room XYZ")
                    print(gesture.arm.points.round(2))
                if pair:
                    report = assess_visibility(room, pair, gesture)
                    print(f"    {report.summary}")
                    if reconstruct:
                        observations = noise.observe(
                            report,
                            scenario=scenario,
                            sample=args.seed,
                            side=side,
                            lamp=lamp,
                        )
                        print_reconstruction(pair, report, observations)
                    if not args.visibility:
                        continue
                    for name, view in (("Left", report.left), ("Right", report.right)):
                        details = ", ".join(
                            f"{joint}={state}"
                            for joint, state in zip(LANDMARKS, view.status)
                        )
                        if view.forearm_px is not None:
                            details += f"   /   {view.forearm_px:.1f} px, {view.angle_deg:.1f}°"
                            if view.foreshortened:
                                details += " (end-on)"
                        print(f"    {name:6} {details}")


if __name__ == "__main__":
    main()
