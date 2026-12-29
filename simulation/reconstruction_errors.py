"""Measure 3D reconstruction error for two dresser baselines on matched poses.

Run .venv/bin/python simulation/reconstruction_errors.py to explore the chart.
Use --direction to measure elbow-to-wrist angular errors in degrees.
Use --csv for per-joint results or --save for a snapshot without a window.
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from direction import ELBOW, WRIST, PointingRay, angular_error_deg, forearm_ray
from landmark_noise import LandmarkNoise, NOISE_LEVELS_PX, Observations
from placement import StereoPair, load_camera_settings, place_cameras
from poses import PoseGenerator
from validate_poses import Trial, all_trials, validate_poses
from visibility import LANDMARKS
from zones import load_environment


def dresser_pairs(room, settings, height=90):
    """Hold the optimized height and aim fixed while changing lens spacing."""
    # Build temporary variants so an experiment never rewrites cameras.json.
    dresser = settings["dresser"]
    x, y, _ = dresser["midpoint_in"]
    pairs = []
    for spacing in (12, 18):
        mount = dict(dresser, midpoint_in=[x, y, height], baseline_in=spacing)
        pairs.append(place_cameras(room, "dresser", {**settings, "dresser": mount}))
    return pairs


@dataclass(frozen=True)
class Results:
    """Joint errors have one row per noise level and attempt, with one ray per row."""

    pair: StereoPair
    trials: list[Trial]
    noise_seed: int
    status: np.ndarray
    error_in: np.ndarray
    depth_error_in: np.ndarray
    rays: PointingRay
    error_deg: np.ndarray

    @property
    def valid(self):
        return self.status == "Recovered"


def measure(pair, trials, noise_seed=0):
    """Solve from noisy pixels first, then compare with the simulated skeleton."""
    models = [LandmarkNoise(sigma, noise_seed) for sigma in NOISE_LEVELS_PX]
    pixels = observe_trials(trials, models)
    return score_reconstruction(pair, trials, pixels, noise_seed)


def observe_trials(trials, models):
    """Capture each arm once per noise level so calibration can reuse the images."""
    shape = (len(models), len(trials), len(LANDMARKS), 2)
    left = np.full(shape, np.nan)
    right = np.full_like(left, np.nan)
    for row, trial in enumerate(trials):
        if not trial.reachable:
            continue
        for level, noise in enumerate(models):
            observation = noise.observe(
                trial.report,
                scenario=trial.scenario,
                sample=trial.seed,
                side=trial.side,
                lamp=trial.lamp,
            )
            left[level, row] = observation.left
            right[level, row] = observation.right

    return Observations(left, right)


def score_reconstruction(pair, trials, pixels, noise_seed, *, assumed_pair=None):
    """Solve with the supplied calibration, then score in the real room frame."""
    recovered = pixels.reconstruct(assumed_pair if assumed_pair is not None else pair)
    rays = forearm_ray(recovered.points_in)

    truth = np.full((len(trials), len(LANDMARKS), 3), np.nan)
    for row, trial in enumerate(trials):
        if trial.reachable:
            if trial.arm is None:
                raise ValueError(
                    "A reachable trial needs the simulated arm for scoring"
                )
            truth[row] = trial.arm.points
        else:
            recovered.status[:, row] = "Unreachable"

    # Both lenses look along the same axis. Camera depth follows that axis,
    # which is tilted down toward the floor. Room Z measures height instead.
    difference = recovered.points_in - truth
    forward = pair.left.rotation[2]
    return Results(
        pair,
        trials,
        noise_seed,
        recovered.status,
        np.linalg.norm(difference, axis=-1),
        np.abs(difference @ forward),
        rays,
        angular_error_deg(rays.direction, forearm_ray(truth).direction),
    )


def matched_landmarks(first, second):
    """Compare the same joints at each noise level, even when coverage differs."""

    def keys(result):
        return [(t.scenario, t.seed, t.side, t.lamp) for t in result.trials]

    if keys(first) != keys(second) or first.noise_seed != second.noise_seed:
        raise ValueError("Both spacings need the same attempts and noise seed")
    return first.valid & second.valid


def matched_directions(results, matched):
    """A fair angle comparison requires both endpoints in both setups."""
    keep = matched[..., ELBOW] & matched[..., WRIST]
    for run in results:
        keep &= run.rays.valid
    return keep


def print_directions(results, matched):
    """Show availability out of all attempts beside matched angular errors."""
    keep = matched_directions(results, matched)
    first = results[0]
    print(
        f"{len(first.trials):,} arm attempts per spacing at {first.pair.left.position[2]:g} in high"
    )
    print("Elbow-to-wrist direction error in degrees on matched attempts")
    print("Noise   Spacing    Usable rays    Matched    Median       P95")
    for level, sigma in enumerate(NOISE_LEVELS_PX):
        for run in results:
            errors = run.error_deg[level, keep[level]]
            usable = run.rays.valid[level].sum()
            counts = f"{sigma:>3} px   {run.pair.baseline:4.0f} in   {usable:12,}   {len(errors):8,}"
            if errors.size:
                median, high = np.percentile(errors, [50, 95])
                print(f"{counts}   {median:7.2f}   {high:7.2f}")
            else:
                print(f"{counts}   No matched directions")


def write_directions(path, results, matched):
    """Keep every attempt, including misses, with the ray used for replay."""
    keep = matched_directions(results, matched)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(
            "baseline_in height_in noise_px noise_seed scenario seed lamp arm "
            "elbow_status wrist_status usable matched wrist_x_in wrist_y_in wrist_z_in "
            "direction_x direction_y direction_z error_deg".split()
        )
        for run in results:
            usable = run.rays.valid
            for level, sigma in enumerate(NOISE_LEVELS_PX):
                for row, trial in enumerate(run.trials):
                    index = (level, row)
                    details = [None] * 7
                    if usable[index]:
                        details = [
                            *run.rays.origin_in[index],
                            *run.rays.direction[index],
                            run.error_deg[index],
                        ]
                    writer.writerow(
                        [
                            round(run.pair.baseline, 6),
                            run.pair.left.position[2],
                            sigma,
                            run.noise_seed,
                            trial.scenario,
                            trial.seed,
                            trial.lamp,
                            trial.side,
                            run.status[level, row, ELBOW],
                            run.status[level, row, WRIST],
                            usable[index],
                            keep[index],
                            *details,
                        ]
                    )


def print_summary(results, matched):
    """Report losses separately so failed reconstructions never score zero."""
    print(
        f"{len(results[0].trials):,} arm attempts per spacing at {results[0].pair.left.position[2]:g} in high"
    )
    print("Errors in inches for joints recovered at both spacings")
    print("Noise   Spacing    Recovered    Matched    Median       P95    Depth median")
    for level, sigma in enumerate(NOISE_LEVELS_PX):
        for run in results:
            keep = matched[level]
            errors = run.error_in[level][keep]
            depth = run.depth_error_in[level][keep]
            counts = f"{sigma:>3} px   {run.pair.baseline:4.0f} in   {run.valid[level].sum():10,}   {len(errors):8,}"
            if errors.size:
                median, high = np.percentile(errors, [50, 95])
                print(
                    f"{counts}   {median:7.2f}   {high:7.2f}   {np.median(depth):13.2f}"
                )
            else:
                print(f"{counts}   No matched joints")


def write_csv(path, results, matched):
    """Keep failures, visibility and replay keys alongside individual errors."""
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(
            [
                "baseline_in",
                "height_in",
                "noise_px",
                "noise_seed",
                "scenario",
                "seed",
                "lamp",
                "arm",
                "joint",
                "left_view",
                "right_view",
                "status",
                "matched",
                "error_in",
                "depth_error_in",
            ]
        )
        for run in results:
            for level, sigma in enumerate(NOISE_LEVELS_PX):
                for row, trial in enumerate(run.trials):
                    for joint, name in enumerate(LANDMARKS):
                        index = (level, row, joint)
                        report = trial.report
                        error = run.error_in[index]
                        writer.writerow(
                            [
                                round(run.pair.baseline, 6),
                                run.pair.left.position[2],
                                sigma,
                                run.noise_seed,
                                trial.scenario,
                                trial.seed,
                                trial.lamp,
                                trial.side,
                                name,
                                report.left.status[joint] if report else None,
                                report.right.status[joint] if report else None,
                                run.status[index],
                                matched[index],
                                error if np.isfinite(error) else None,
                                run.depth_error_in[index]
                                if np.isfinite(error)
                                else None,
                            ]
                        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--example", action="store_true", help="Use synthetic measurements"
    )
    parser.add_argument("--count", type=int, default=100, help="Samples per posture")
    parser.add_argument(
        "--seed", type=int, default=500, help="First viewer sample number"
    )
    parser.add_argument("--noise-seed", type=int, default=0)
    parser.add_argument(
        "--height", type=float, default=90, help="Dresser camera height in inches"
    )
    parser.add_argument(
        "--direction",
        action="store_true",
        help="Compare pointing directions in degrees",
    )
    parser.add_argument(
        "--csv", type=Path, help="Save individual joint or direction errors"
    )
    parser.add_argument("--save", type=Path, help="Save the comparison chart")
    args = parser.parse_args()

    try:
        LandmarkNoise(seed=args.noise_seed)
        generator = PoseGenerator(*load_environment(args.example))
        pairs = dresser_pairs(
            generator.room, load_camera_settings(args.example), args.height
        )
        results = []
        for pair in pairs:
            groups = validate_poses(generator, pair, count=args.count, seed=args.seed)
            results.append(measure(pair, all_trials(groups), args.noise_seed))
        matched = matched_landmarks(*results)
    except ValueError as error:
        parser.error(str(error))

    summarize = print_directions if args.direction else print_summary
    export = write_directions if args.direction else write_csv
    summarize(results, matched)
    if args.csv:
        export(args.csv, results, matched)
    if args.save or not args.csv:
        from reconstruction_view import show_results

        show_results(results, matched, generator, args.save, direction=args.direction)


if __name__ == "__main__":
    main()
