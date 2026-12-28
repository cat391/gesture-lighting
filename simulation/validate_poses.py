"""Compare reach and stereo visibility for repeatable samples from each posture.

Run .venv/bin/python simulation/validate_poses.py to explore the results.
Use --csv trials.csv or --save chart.png for a run without a window.
"""

import argparse
import csv
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np

from anatomy import DEFAULT_LIMITS
from placement import DEFAULT_MOUNT, load_camera_settings, place_cameras
from pointing import SIDES, UnreachableTarget, point_at
from poses import PoseGenerator, SCENARIOS
from visibility import LANDMARKS, VISIBLE, StereoVisibility, assess_visibility
from zones import load_environment


@dataclass(frozen=True)
class Trial:
    """Keep the viewer inputs even when the person cannot reach the lamp."""

    scenario: str
    seed: int
    lamp: str
    side: str
    report: StereoVisibility | None
    reason: str = ""
    error_in: float | None = None
    elbow_deg: float | None = None

    @property
    def reachable(self):
        return self.report is not None

    @property
    def visible(self):
        return self.reachable and self.report.forearm_visible

    @property
    def end_on(self):
        """Keep a short projected forearm as a warning on an otherwise clear view."""
        return self.visible and (
            self.report.left.foreshortened or self.report.right.foreshortened
        )

    @property
    def outcome(self):
        """Count a missed reach once, even if both lenses lose several joints."""
        if not self.reachable:
            return "Unreachable"
        if self.visible:
            return "Visible"

        missing = {
            status
            for view in (self.report.left, self.report.right)
            for status in view.status[1:3]
            if status != VISIBLE
        }
        framing = {"Out of frame", "Behind camera"}
        if missing <= framing:
            return "Outside frame"
        if missing & framing:
            return "Outside frame and occluded"
        return "Occluded"


class ArmPair(NamedTuple):
    """Compare the two attempts made from a single starting pose."""

    left: Trial
    right: Trial

    def select(self, side):
        # The 'either' column counts a pose just once, even if both arms work.
        if side == "either":
            return max(self, key=lambda trial: (trial.visible, trial.reachable))
        return self[SIDES.index(side)]


def stereo_error(pair, report, points):
    """Reconstruct shared landmarks from ideal pixels and check them in inches."""
    shared = np.array(report.shared)
    if not shared.any():
        return None

    # Each pixel supplies two linear equations for the same 3D point.
    # Eliminate depth from P @ [x, y, z, 1] = depth * [u, v, 1].
    equations = []
    for camera, view in ((pair.left, report.left), (pair.right, report.right)):
        projection = camera.projection_matrix
        pixels = view.pixels[shared]
        equations.append(projection[:2] - pixels[:, :, None] * projection[2])

    # Solve all shared points together. The last right singular vector
    # gives the homogeneous coordinates with the smallest residual.
    system = np.concatenate(equations, axis=1)
    _, _, vectors = np.linalg.svd(system)
    homogeneous = vectors[:, -1]
    if np.any(np.abs(homogeneous[:, 3]) < 1e-12):
        raise ValueError("Stereo reconstruction produced a point at infinity")
    recovered = homogeneous[:, :3] / homogeneous[:, 3:4]
    return float(np.linalg.norm(recovered - points[shared], axis=1).max())


def evaluate(room, pair, pose, seed, lamp, side, limits):
    """Validate the ideal aim before measuring which landmarks survive."""
    target = room.lamps[lamp]
    try:
        gesture = point_at(pose, target, side, room=room, limits=limits)
    except UnreachableTarget as error:
        return Trial(pose.scenario, seed, lamp, side, None, str(error))

    # A broken pointing ray or projection is a simulation error. Counting it
    # as a camera miss would hide a regression in the underlying geometry.
    tip = gesture.arm.index_tip
    aimed_at = tip + gesture.direction * gesture.beyond_tip_in
    sample = f"{pose.scenario}, sample {seed}, {side} arm, {lamp} lamp"
    if gesture.warnings or not np.allclose(aimed_at, target, atol=1e-7, rtol=0):
        raise ValueError(f"Invalid pointing ray for {sample}")

    report = assess_visibility(room, pair, gesture)
    error = stereo_error(pair, report, gesture.arm.points)
    if error is not None and (not np.isfinite(error) or error > 1e-7):
        raise ValueError(f"Stereo error of {error:g} inches for {sample}")
    return Trial(
        pose.scenario,
        seed,
        lamp,
        side,
        report,
        error_in=error,
        elbow_deg=gesture.angles.elbow_deg,
    )


def validate_poses(generator, pair, *, count=100, seed=0, limits=DEFAULT_LIMITS):
    """Group attempts by posture and lamp, with one pair of arms per seed."""
    if count < 1 or seed < 0:
        raise ValueError("Use a positive count and a nonnegative seed")

    room = generator.room
    groups = {}
    for scenario, zone in SCENARIOS.items():
        # A rectangular example room has no entrance recess. Omit that row
        # from the totals and show it as unsampled in the chart.
        if not len(generator.zones[zone].points):
            continue

        for sample in range(seed, seed + count):
            # Start a fresh random stream just like the viewer's Next button.
            # Both arms and all targets get the exact same initial posture.
            pose = generator.generate(scenario, seed=sample)[0]
            for lamp in room.lamps:
                attempts = ArmPair(
                    evaluate(room, pair, pose, sample, lamp, "left", limits),
                    evaluate(room, pair, pose, sample, lamp, "right", limits),
                )
                groups.setdefault((scenario, lamp), []).append(attempts)
    if not groups:
        raise ValueError("No sample positions in any scenario")
    return groups


def all_trials(groups):
    """Include both arms in the per-attempt report, without duplicating 'either'."""
    return [trial for group in groups.values() for arms in group for trial in arms]


def write_csv(path, trials):
    """Leave camera data blank for unreachable gestures. No image was tested."""
    fields = [
        "scenario",
        "seed",
        "lamp",
        "arm",
        "outcome",
        "reason",
        "max_error_in",
        "elbow_deg",
    ]
    for lens in SIDES:
        fields.extend(f"{lens}_{name.lower()}" for name in LANDMARKS)
        fields.extend([f"{lens}_forearm_px", f"{lens}_angle_deg"])

    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(fields)
        for trial in trials:
            row = [
                trial.scenario,
                trial.seed,
                trial.lamp,
                trial.side,
                trial.outcome,
                trial.reason,
                trial.error_in,
                trial.elbow_deg,
            ]
            if trial.reachable:
                for view in (trial.report.left, trial.report.right):
                    row.extend([*view.status, view.forearm_px, view.angle_deg])
            writer.writerow(row + [None] * (len(fields) - len(row)))


def print_summary(groups, trials):
    """Separate physical reach from visibility among reachable arms."""
    print(
        "Posture     Lamp           Left    Right   Either    (visible / all samples)"
    )
    for scenario in SCENARIOS:
        if not any(name == scenario for name, lamp in groups):
            print(f"{scenario:<12}No sample positions")
        for (name, lamp), group in groups.items():
            if name != scenario:
                continue
            rates = [
                sum(arms.select(side).visible for arms in group) / len(group)
                for side in (*SIDES, "either")
            ]
            print(f"{name:<12}{lamp:<12}" + "".join(f"{rate:9.1%}" for rate in rates))

    print(f"\n{len(trials):,} individual arm attempts")
    for outcome, total in Counter(t.outcome for t in trials).items():
        print(f"  {outcome:<30}{total:6,}")
    reachable = sum(t.reachable for t in trials)
    visible = sum(t.visible for t in trials)
    if reachable:
        print(f"Visible among reachable arms   {visible / reachable:.1%}")
    print(f"End-on warnings among visible arms   {sum(t.end_on for t in trials):,}")
    bent = [t for t in trials if t.elbow_deg]
    print(
        f"Bent-arm reaches   {len(bent):,}   /   Visible   {sum(t.visible for t in bent):,}"
    )
    errors = [t.error_in for t in trials if t.error_in is not None]
    if errors:
        print(f"Maximum ideal stereo error   {max(errors):.3g} in")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--example", action="store_true", help="Use synthetic measurements"
    )
    parser.add_argument("--count", type=int, default=100, help="Samples per posture")
    parser.add_argument(
        "--seed", type=int, default=0, help="First viewer sample number"
    )
    parser.add_argument(
        "--chair-swivel", type=float, default=DEFAULT_LIMITS.chair_swivel
    )
    parser.add_argument("--csv", type=Path, help="Save individual arm attempts")
    parser.add_argument("--save", type=Path, help="Save the summary chart")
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
    args = parser.parse_args()

    try:
        generator = PoseGenerator(*load_environment(args.example))
        pair = place_cameras(
            generator.room, args.mount, load_camera_settings(args.example)
        )
        limits = replace(
            DEFAULT_LIMITS, chair_swivel=args.chair_swivel, elbow_flexion=args.max_elbow
        )
        groups = validate_poses(
            generator, pair, count=args.count, seed=args.seed, limits=limits
        )
    except ValueError as error:
        parser.error(str(error))

    trials = all_trials(groups)
    print(
        "Camera mount   "
        + ("Dresser corner" if args.mount == "dresser" else "Closet corner")
    )
    print(f"Elbow limit   {limits.elbow_flexion:g}°")
    print_summary(groups, trials)
    if args.csv:
        write_csv(args.csv, trials)
    if args.save or not args.csv:
        from validation_view import show_results

        show_results(groups, generator, pair, limits, args.save, mount=args.mount)


if __name__ == "__main__":
    main()
