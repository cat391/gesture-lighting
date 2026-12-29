"""Compare physical pointing variation before adding any camera error.

Run .venv/bin/python simulation/aim_study.py to inspect and replay the results.
Use --csv for individual attempts or --save for a noninteractive chart.
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from human_aim import AIM_LEVELS_DEG, AimVariation, miss_distance
from pointing import SIDES, UnreachableTarget, point_at
from poses import SCENARIOS, PoseGenerator
from zones import load_environment


@dataclass(frozen=True)
class Attempt:
    """One starting pose, arm and intended lamp across every aim offset."""

    scenario: str
    sample: int
    side: str
    lamp: str
    misses: tuple[float, ...]
    reasons: tuple[str, ...]

    @property
    def matched(self):
        return not any(self.reasons)


def evaluate(room, pose, sample, side, lamp, variations):
    """Solve the ideal reach once and perturb that same arm at each level."""
    try:
        ideal = point_at(pose, room.lamps[lamp], side, room=room)
    except UnreachableTarget as error:
        return Attempt(
            pose.scenario,
            sample,
            side,
            lamp,
            (np.nan,) * len(variations),
            (str(error),) * len(variations),
        )

    misses, reasons = [], []
    for variation in variations:
        try:
            gesture = variation.apply(ideal, sample=sample, lamp=lamp, room=room)
        except UnreachableTarget as error:
            misses.append(np.nan)
            reasons.append(str(error))
        else:
            misses.append(miss_distance(gesture))
            reasons.append("")
    return Attempt(pose.scenario, sample, side, lamp, tuple(misses), tuple(reasons))


def run_study(generator, *, count=100, seed=500, aim_seed=0):
    """Sample both arms for every lamp, including missed and blocked reaches."""
    if count < 1 or seed < 0:
        raise ValueError("Use a positive count and a nonnegative first sample")
    variations = [AimVariation(angle, aim_seed) for angle in AIM_LEVELS_DEG]
    attempts = []
    for scenario, zone in SCENARIOS.items():
        if not len(generator.zones[zone].points):
            continue
        for sample in range(seed, seed + count):
            pose = generator.generate(scenario, seed=sample)[0]
            for lamp in generator.room.lamps:
                for side in SIDES:
                    attempts.append(
                        evaluate(generator.room, pose, sample, side, lamp, variations)
                    )
    if not attempts:
        raise ValueError("No sample positions in any scenario")
    return attempts


def matched_errors(attempts, percentile):
    """Use identical gestures in every column so movement limits cannot skew the trend."""
    rows = [trial.misses for trial in attempts if trial.matched]
    if not rows:
        return np.full(len(AIM_LEVELS_DEG), np.nan)
    return np.percentile(rows, percentile, axis=0)


def print_summary(attempts):
    median = matched_errors(attempts, 50)
    high = matched_errors(attempts, 95)
    legal = np.isfinite([trial.misses for trial in attempts]).sum(axis=0)
    print(
        f"{len(attempts):,} attempts, {legal[0]:,} ideal reaches, {sum(t.matched for t in attempts):,} legal at every angle"
    )
    print("Aim offset    Legal    Blocked by offset    Median miss   95th percentile")
    for i, angle in enumerate(AIM_LEVELS_DEG):
        counts = f"{angle:>5}°   {legal[i]:8,}   {legal[0] - legal[i]:18,}"
        if np.isfinite(median[i]):
            print(f"{counts}    {median[i]:8.2f} in      {high[i]:8.2f} in")
        else:
            print(f"{counts}    No matched reaches")


def write_csv(path, attempts, aim_seed):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(
            "scenario sample arm lamp aim_seed offset_deg ideal_reachable matched miss_in reason".split()
        )
        for trial in attempts:
            for angle, miss, reason in zip(AIM_LEVELS_DEG, trial.misses, trial.reasons):
                writer.writerow(
                    [
                        trial.scenario,
                        trial.sample,
                        trial.side,
                        trial.lamp,
                        aim_seed,
                        angle,
                        not trial.reasons[0],
                        trial.matched,
                        None if reason else miss,
                        reason,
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
    parser.add_argument(
        "--aim-seed", type=int, default=0, help="Change the direction of each miss"
    )
    parser.add_argument("--save", type=Path, help="Save the chart")
    parser.add_argument(
        "--csv", type=Path, help="Export all attempts and blocked reaches"
    )
    args = parser.parse_args()
    try:
        generator = PoseGenerator(*load_environment(args.example))
        attempts = run_study(
            generator, count=args.count, seed=args.seed, aim_seed=args.aim_seed
        )
    except ValueError as error:
        parser.error(str(error))

    print_summary(attempts)
    if args.csv:
        write_csv(args.csv, attempts, args.aim_seed)
    if args.save or not args.csv:
        from aim_view import show_results

        show_results(
            attempts, generator, args.aim_seed, args.save, example=args.example
        )


if __name__ == "__main__":
    main()
