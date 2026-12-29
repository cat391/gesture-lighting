"""Evaluate one-frame lamp selection from the dresser camera pair.

Run .venv/bin/python simulation/selection_study.py for the ideal reference.
Add --noise-px 2 --aim-deg 3 to test a hypothetical combination of errors.
Add --heatmap to compare arms and diagnose missed gestures.
"""

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from direction import forearm_ray
from human_aim import AimVariation
from lamp_selection import Decision, SelectionRules, add_selection_arguments
from landmark_noise import LandmarkNoise, add_noise_arguments
from placement import load_camera_settings
from pointing import SIDES, UnreachableTarget, point_at
from poses import PoseGenerator, SCENARIOS
from reconstruction_errors import dresser_pairs
from validate_poses import Trial
from visibility import LANDMARKS, VISIBLE, assess_visibility
from zones import load_environment


@dataclass(frozen=True)
class Settings:
    """Replay a decision with the same arm drift, detection errors and cutoffs."""

    rules: SelectionRules = SelectionRules()
    aim: AimVariation = AimVariation()
    noise: LandmarkNoise = LandmarkNoise()


@dataclass(frozen=True)
class Attempt:
    scenario: str
    sample: int
    side: str
    intended: str
    decision: Decision
    detail: str = ""
    missing_joints: tuple[str, ...] = ()

    @property
    def outcome(self):
        """Only the evaluation step compares the prediction with the answer."""
        if self.decision.lamp is None:
            return "No selection"
        return "Correct" if self.decision.lamp == self.intended else "Wrong"


def capture(room, pair, ideal, sample, lamp, aim):
    """Project the physical arm once so every detector sees the same scene."""
    pose, side = ideal.pose, ideal.side
    try:
        gesture = aim.apply(ideal, sample=sample, lamp=lamp, room=room)
    except UnreachableTarget as error:
        return Trial(pose.scenario, sample, lamp, side, None, str(error))

    report = assess_visibility(room, pair, gesture)
    return Trial(pose.scenario, sample, lamp, side, report)


def missing_joint(lens, joint, status):
    """Describe which lens lost the joint and what blocked the view."""
    if status in ("Out of frame", "Behind camera"):
        cause = status.lower()
    else:
        cause = f"hidden by {status.lower()}"
    return f"{lens} lens · {joint.lower()} {cause}"


def unavailable(trial):
    """Keep blocked motion and missing views separate from selector rejections."""
    key = (trial.scenario, trial.seed, trial.side, trial.lamp)
    if not trial.reachable:
        return Attempt(*key, Decision(None, "Blocked offset", {}), trial.reason)
    # Keep every lost sightline for diagnosis, but only one failed attempt.
    # The shoulder and fingertip are optional for the forearm ray.
    report = trial.report
    missing = tuple(
        missing_joint(lens, joint, status)
        for lens, view in (("Left", report.left), ("Right", report.right))
        for joint, status in zip(LANDMARKS[1:3], view.status[1:3])
        if status != VISIBLE
    )
    return Attempt(*key, Decision(None, "Missing view", {}), trial.outcome, missing)


def evaluate(room, pair, pose, sample, side, lamp, settings):
    """Generate a physical gesture, measure it, then let the selector see only the ray."""
    key = (pose.scenario, sample, side, lamp)
    try:
        ideal = point_at(pose, room.lamps[lamp], side, room=room)
    except UnreachableTarget as error:
        return Attempt(*key, Decision(None, "Unreachable", {}), str(error))

    trial = capture(room, pair, ideal, sample, lamp, settings.aim)
    if not trial.visible:
        return unavailable(trial)

    pixels = settings.noise.observe(
        trial.report, scenario=pose.scenario, sample=sample, side=side, lamp=lamp
    )
    recovered = pixels.reconstruct(pair)
    ray = forearm_ray(recovered.points_in)
    decision = settings.rules.select(ray, room.lamps)
    detail = "" if ray.valid else " / ".join(recovered.status[1:3])
    return Attempt(*key, decision, detail)


def run_study(generator, pair, settings, *, count=100, seed=500):
    """Keep both arms as independent attempts, even when one cannot reach."""
    if count < 1 or seed < 0:
        raise ValueError("Use a positive count and a nonnegative first sample")
    attempts = []
    for scenario, zone in SCENARIOS.items():
        if not len(generator.zones[zone].points):
            continue
        for sample in range(seed, seed + count):
            pose = generator.generate(scenario, seed=sample)[0]
            for lamp in generator.room.lamps:
                for side in SIDES:
                    attempts.append(
                        evaluate(
                            generator.room, pair, pose, sample, side, lamp, settings
                        )
                    )
    if not attempts:
        raise ValueError("No sample positions in any scenario")
    return attempts


def print_summary(attempts, lamps):
    """Count every missed reach and blind spot in the overall denominator."""
    totals = Counter(t.outcome for t in attempts)
    for outcome in ("Correct", "Wrong", "No selection"):
        print(
            f"{outcome:<16} {totals[outcome]:5,} / {len(attempts):,}   {totals[outcome] / len(attempts):7.2%}"
        )

    print("\nIntended    " + "".join(f"{name:>11}" for name in (*lamps, "None")))
    for intended in lamps:
        counts = Counter(t.decision.lamp for t in attempts if t.intended == intended)
        print(
            f"{intended:<12}"
            + "".join(f"{counts[name]:11,}" for name in (*lamps, None))
        )
    misses = Counter(t.decision.reason for t in attempts if t.decision.lamp is None)
    for reason, total in misses.most_common():
        print(f"  {reason:<20} {total:5,}")


def write_csv(path, attempts, lamps, pair, settings):
    """Keep replay settings and forward angles. Blank scores mean no candidate."""
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(
            [
                "scenario",
                "sample",
                "arm",
                "intended",
                "selected",
                "outcome",
                "reason",
                "detail",
                "missing_joints",
                "spacing_in",
                "height_in",
                "noise_px",
                "noise_seed",
                "aim_deg",
                "aim_seed",
                "max_angle_deg",
                "min_gap_deg",
                *[f"{name}_deg" for name in lamps],
            ]
        )
        for trial in attempts:
            decision = trial.decision
            writer.writerow(
                [
                    trial.scenario,
                    trial.sample,
                    trial.side,
                    trial.intended,
                    decision.lamp,
                    trial.outcome,
                    decision.reason,
                    trial.detail,
                    " | ".join(trial.missing_joints),
                    round(pair.baseline, 6),
                    pair.left.position[2],
                    settings.noise.sigma_px,
                    settings.noise.seed,
                    settings.aim.angle_deg,
                    settings.aim.seed,
                    settings.rules.max_angle_deg,
                    settings.rules.min_gap_deg,
                    *[decision.angles_deg.get(name) for name in lamps],
                ]
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--example", action="store_true", help="Use synthetic measurements"
    )
    parser.add_argument("--spacing", type=int, choices=(12, 18), default=18)
    parser.add_argument("--height", type=float, default=90, help="Bar height in inches")
    parser.add_argument("--count", type=int, default=100, help="Samples per posture")
    parser.add_argument(
        "--seed", type=int, default=500, help="First viewer sample number"
    )
    parser.add_argument("--aim-deg", type=float, default=0)
    parser.add_argument("--aim-seed", type=int, default=0)
    add_selection_arguments(parser)
    parser.add_argument("--save", type=Path, help="Save the chart without a window")
    parser.add_argument("--csv", type=Path, help="Export individual attempts")
    parser.add_argument(
        "--heatmap",
        action="store_true",
        help="Break down picks and blind spots by posture, arm and lamp",
    )
    add_noise_arguments(parser)
    args = parser.parse_args()

    try:
        settings = Settings(
            SelectionRules(args.max_angle, args.min_gap),
            AimVariation(args.aim_deg, args.aim_seed),
            LandmarkNoise(args.noise_px or 0, args.noise_seed),
        )
        generator = PoseGenerator(*load_environment(args.example))
        pairs = dresser_pairs(
            generator.room, load_camera_settings(args.example), args.height
        )
        pair = next(pair for pair in pairs if round(pair.baseline) == args.spacing)
        attempts = run_study(
            generator, pair, settings, count=args.count, seed=args.seed
        )
    except ValueError as error:
        parser.error(str(error))

    print(
        f"{args.spacing} in spacing, {args.height:g} in high, {settings.noise.sigma_px:g} px noise, {args.aim_deg:g}° aim offset"
    )
    print(f"Accept within {args.max_angle:g}° with at least a {args.min_gap:g}° lead")
    print_summary(attempts, generator.room.lamps)
    if args.csv:
        write_csv(args.csv, attempts, generator.room.lamps, pair, settings)
    if args.save or not args.csv:
        if args.heatmap:
            from accuracy_view import show_results
        else:
            from selection_view import show_results

        show_results(attempts, generator, pair, settings, args.save)


if __name__ == "__main__":
    main()
