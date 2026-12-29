"""Measure the effect of fixed stereo calibration errors on the same images.

Run .venv/bin/python simulation/calibration.py for the dresser comparison.
The default isolates calibration. Add --noise-px 5 to repeat with detector noise.
"""

import argparse
import csv
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from landmark_noise import LandmarkNoise, add_noise_arguments
from placement import StereoPair, load_camera_settings
from poses import PoseGenerator
from reconstruction_errors import (
    dresser_pairs,
    matched_directions,
    matched_landmarks,
    observe_trials,
    score_reconstruction,
)
from validate_poses import all_trials, validate_poses
from zones import load_environment


def move_camera(camera, shift):
    """Translate the optical center and aim point together to preserve orientation."""
    return replace(
        camera,
        position=tuple(np.add(camera.position, shift)),
        target=tuple(np.add(camera.target, shift)),
    )


def adjust_focal_length(camera, percent):
    """Express a focal length bias through the existing pinhole camera model."""
    focal = camera.focal_length_px * (1 + percent / 100)
    if focal <= 0:
        raise ValueError("Assumed focal length must be positive")
    fov = 2 * np.degrees(np.arctan(camera.width_px / (2 * focal)))
    return replace(camera, horizontal_fov_deg=fov)


def turn_camera(camera, degrees, axis):
    """Rotate the assumed optical axis toward image right or image down."""
    if axis not in ("yaw", "pitch"):
        raise ValueError("Choose yaw or pitch")
    right, down, forward = camera.rotation
    angle = np.radians(degrees)
    toward = right if axis == "yaw" else down
    aim = np.cos(angle) * forward + np.sin(angle) * toward
    # Yaw keeps the image vertical fixed. For pitch the image vertical
    # rotates with the lens. Camera.up points opposite to image down.
    up = -down if axis == "yaw" else np.cross(right, aim)
    return replace(camera, target=tuple(camera.position + aim), up=tuple(up))


@dataclass(frozen=True)
class Offset:
    """One signed error in the assumed calibration, held fixed across poses."""

    name: str
    amount: float

    @property
    def unit(self):
        if self.name in ("Lens spacing", "Bar height"):
            return " in"
        if self.name in ("Right yaw", "Right pitch"):
            return "°"
        return "%" if self.name == "Focal length" else ""

    @property
    def label(self):
        if self.name == "Reference":
            return "Correct calibration"
        return f"{self.name}  {self.amount:+g}{self.unit}"

    def apply(self, pair):
        """Return the cameras used for triangulation without changing the scene."""
        if not np.isfinite(self.amount):
            raise ValueError("Calibration offsets must be finite")
        left, right = pair.left, pair.right
        if self.amount == 0:
            return pair
        if self.name == "Lens spacing":
            if pair.baseline + self.amount <= 0:
                raise ValueError("Assumed lens spacing must be positive")
            # Split the change equally to keep the bar midpoint fixed.
            along_bar = np.subtract(right.position, left.position) / pair.baseline
            shift = along_bar * self.amount / 2
            return StereoPair(move_camera(left, -shift), move_camera(right, shift))
        if self.name == "Bar height":
            shift = [0, 0, self.amount]
            return StereoPair(move_camera(left, shift), move_camera(right, shift))
        if self.name == "Focal length":
            return StereoPair(
                adjust_focal_length(left, self.amount),
                adjust_focal_length(right, self.amount),
            )
        if self.name == "Right yaw":
            return StereoPair(left, turn_camera(right, self.amount, "yaw"))
        if self.name == "Right pitch":
            return StereoPair(left, turn_camera(right, self.amount, "pitch"))
        raise ValueError(f"Unknown calibration offset {self.name}")


# These are sensitivity tests, not measurements of a particular camera.
# Positive yaw points toward image right, and positive pitch points down.
STEPS = {
    "Lens spacing": 0.25,
    "Bar height": 1,
    "Focal length": 1,
    "Right yaw": 0.5,
    "Right pitch": 0.5,
}
OFFSETS = (Offset("Reference", 0),) + tuple(
    Offset(name, sign * magnitude)
    for name, magnitude in STEPS.items()
    for sign in (-1, 1)
)


def sweep(pair, trials, noise):
    """Use the same visibility, pixel coordinates and random draw in every row."""
    pixels = observe_trials(trials, [noise])
    return [
        score_reconstruction(
            pair, trials, pixels, noise.seed, assumed_pair=offset.apply(pair)
        )
        for offset in OFFSETS
    ]


def common_samples(studies):
    """Use one comparison set even if a bad calibration loses a solution."""
    first, second = studies
    joints = matched_landmarks(first[0], second[0])
    for runs in studies:
        for run in runs:
            joints &= run.valid
    rays = matched_directions([run for runs in studies for run in runs], joints)
    return joints[0], rays[0]


def metrics(run, samples):
    """Use each recovered joint once and each reconstructed gesture once."""
    joints, rays = samples
    return (
        (run.error_in[0], joints),
        (run.depth_error_in[0], joints),
        (run.error_deg[0], rays),
    )


def statistics(run, samples, percentile):
    return [
        np.percentile(values[keep], percentile) if keep.any() else np.nan
        for values, keep in metrics(run, samples)
    ]


def report(studies, samples, noise, path=None):
    """Keep the full recovery counts alongside the matched error statistics."""
    joints, rays = samples
    print(
        f"{joints.sum():,} matched joints and {rays.sum():,} matched gestures at σ {noise.sigma_px:g} px per axis"
    )
    print("Median errors             3D (in)     Depth (in)   Angle (°)")
    rows = []
    for runs in studies:
        pair = runs[0].pair
        print(
            f"\n{pair.baseline:.0f} inch spacing at {pair.left.position[2]:g} inches high"
        )
        for offset, run in zip(OFFSETS, runs):
            median = statistics(run, samples, 50)
            high = statistics(run, samples, 95)
            print(f"{offset.label:<23}" + "".join(f"{value:10.2f}" for value in median))
            rows.append(
                [
                    round(pair.baseline, 6),
                    pair.left.position[2],
                    noise.sigma_px,
                    noise.seed,
                    run.trials[0].seed,
                    len(run.trials),
                    offset.name,
                    offset.amount,
                    offset.unit.strip(),
                    run.valid.sum(),
                    run.rays.valid.sum(),
                    joints.sum(),
                    rays.sum(),
                    *[value if np.isfinite(value) else None for value in median + high],
                ]
            )

    if path:
        with path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(
                "baseline_in height_in noise_px noise_seed first_sample attempts parameter offset unit "
                "recovered_joints recovered_rays matched_joints matched_rays "
                "median_3d_in median_depth_in median_angle_deg p95_3d_in p95_depth_in p95_angle_deg".split()
            )
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--example", action="store_true", help="Use synthetic measurements"
    )
    parser.add_argument("--count", type=int, default=100, help="Samples per posture")
    parser.add_argument(
        "--seed", type=int, default=500, help="First viewer sample number"
    )
    parser.add_argument("--height", type=float, default=90, help="Bar height in inches")
    parser.add_argument(
        "--save", type=Path, help="Save a chart without opening a window"
    )
    parser.add_argument(
        "--csv", type=Path, help="Export matched median and 95th percentile errors"
    )
    add_noise_arguments(parser)
    args = parser.parse_args()

    try:
        noise = LandmarkNoise(args.noise_px or 0, args.noise_seed)
        generator = PoseGenerator(*load_environment(args.example))
        pairs = dresser_pairs(
            generator.room, load_camera_settings(args.example), args.height
        )
        studies = []
        for pair in pairs:
            groups = validate_poses(generator, pair, count=args.count, seed=args.seed)
            studies.append(sweep(pair, all_trials(groups), noise))
        samples = common_samples(studies)
    except ValueError as error:
        parser.error(str(error))

    report(studies, samples, noise, args.csv)
    if args.save or not args.csv:
        from calibration_view import show_results

        show_results(studies, samples, noise, generator, args.save)


if __name__ == "__main__":
    main()
