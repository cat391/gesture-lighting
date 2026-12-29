"""Run matched lamp-selection experiments with fresh poses in each repeat.

Run .venv/bin/python simulation/monte_carlo.py from the project root.
Use --runs 2 --count 3 --example for a quick check, or --csv for all counts.
"""

import argparse
import csv
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np

from direction import PointingRay, forearm_ray
from human_aim import AIM_LEVELS_DEG, AimVariation
from lamp_selection import Decision, SelectionRules
from landmark_noise import NOISE_LEVELS_PX, LandmarkNoise
from placement import load_camera_settings
from pointing import SIDES, UnreachableTarget, point_at
from poses import PoseGenerator, SCENARIOS
from reconstruction_errors import dresser_pairs, observe_trials
from selection_study import Attempt, Settings, capture, unavailable
from zones import load_environment


# Include the existing 15° cutoff and 5° lead as the reference setting.
CUTOFFS = (10, 15, 20, 25, 30, 40)
LEADS = (0, 3, 5, 10, 15)
RULES = tuple(SelectionRules(*values) for values in product(CUTOFFS, LEADS))
CONDITIONS = tuple(product(AIM_LEVELS_DEG, NOISE_LEVELS_PX))


@dataclass(frozen=True)
class Experiment:
    """Every run gets a disjoint block of viewer sample numbers."""

    runs: int = 5
    count: int = 20
    seed: int = 600
    aim_seed: int = 0
    noise_seed: int = 0

    def __post_init__(self):
        if self.count < 1 or self.runs < 1:
            raise ValueError("Use a positive number of runs and samples per posture")
        if min(self.seed, self.aim_seed, self.noise_seed) < 0:
            raise ValueError("Use nonnegative seeds")

    def settings(self, condition, rules):
        """The pose number also keys the independent aim and detection draws."""
        angle, sigma = condition
        return Settings(
            rules,
            AimVariation(angle, self.aim_seed),
            LandmarkNoise(sigma, self.noise_seed),
        )


def simulate_run(generator, pair, experiment, run):
    """Share the expensive pose, reach and visibility work across settings."""
    first = experiment.seed + run * experiment.count
    room = generator.room
    attempts = {key: [] for key in CONDITIONS}
    noise = [LandmarkNoise(px, experiment.noise_seed) for px in NOISE_LEVELS_PX]
    reaches = []
    for scenario, zone in SCENARIOS.items():
        if not len(generator.zones[zone].points):
            continue
        for sample in range(first, first + experiment.count):
            pose = generator.generate(scenario, seed=sample)[0]
            for lamp, side in product(room.lamps, SIDES):
                try:
                    ideal = point_at(pose, room.lamps[lamp], side, room=room)
                except UnreachableTarget as error:
                    failure = Attempt(
                        scenario,
                        sample,
                        side,
                        lamp,
                        Decision(None, "Unreachable", {}),
                        str(error),
                    )
                    reaches.append((sample, lamp, failure))
                else:
                    reaches.append((sample, lamp, ideal))
    if not reaches:
        raise ValueError("No sample positions in any scenario")

    reference = SelectionRules()
    for angle in AIM_LEVELS_DEG:
        aim = AimVariation(angle, experiment.aim_seed)
        trials = []
        # Only visible reaches need a stereo solve. Keep every failure in
        # place so both arms, all noise levels and all cutoffs stay paired.
        rows = []
        for sample, lamp, reach in reaches:
            if isinstance(reach, Attempt):
                rows.append(reach)
                continue
            trial = capture(room, pair, reach, sample, lamp, aim)
            if not trial.visible:
                rows.append(unavailable(trial))
                continue
            rows.append(len(trials))
            trials.append(trial)

        observations = observe_trials(trials, noise)
        recovered = observations.reconstruct(pair)
        rays = forearm_ray(recovered.points_in)
        for level, sigma in enumerate(NOISE_LEVELS_PX):
            output = attempts[angle, sigma]
            for row in rows:
                if isinstance(row, Attempt):
                    output.append(row)
                    continue
                trial = trials[row]
                ray = PointingRay(
                    rays.origin_in[level, row], rays.direction[level, row]
                )
                decision = reference.select(ray, room.lamps)
                detail = (
                    "" if ray.valid else " / ".join(recovered.status[level, row, 1:3])
                )
                output.append(
                    Attempt(
                        trial.scenario,
                        trial.seed,
                        trial.side,
                        trial.lamp,
                        decision,
                        detail,
                    )
                )
    return attempts


@dataclass
class Results:
    """Keep the individual decisions for replay and per-run totals for analysis."""

    experiment: Experiment
    attempts: dict
    counts: dict

    def totals(self, condition, rules):
        """Return correct, wrong and no-selection counts across all runs."""
        return self.counts[condition, rules].sum(axis=0)

    def replay(self, condition, rules):
        """Reapply only the decision thresholds to the original measured angles."""
        output = []
        for trial in self.attempts[condition]:
            scores = trial.decision.angles_deg
            if scores:
                trial = replace(trial, decision=rules.choose(scores))
            output.append(trial)
        return output


def count_outcomes(attempts, runs):
    """Score every rule on identical angles, including trials without a ray."""
    # A single forward lamp has an infinite lead. A missing candidate
    # has an infinite best angle, so it cannot pass any finite cutoff.
    best = np.full(len(attempts), np.inf)
    gap = np.full(len(attempts), np.inf)
    right_lamp = np.zeros(len(attempts), dtype=bool)
    for row, trial in enumerate(attempts):
        scores = trial.decision.angles_deg
        if not scores:
            continue
        order = sorted(scores, key=scores.get)
        best[row] = scores[order[0]]
        right_lamp[row] = order[0] == trial.intended
        if len(order) > 1:
            gap[row] = scores[order[1]] - best[row]

    counts = {}
    for rules in RULES:
        accepted = rules.within_angle(best) & rules.clear_lead(gap)
        outcomes = (accepted & right_lamp, accepted & ~right_lamp, ~accepted)
        counts[rules] = np.array(
            [mask.reshape(runs, -1).sum(axis=1) for mask in outcomes]
        ).T
    return counts


def simulate(generator, pair, experiment, *, progress=False):
    """Use the same trials for the two isolated error sweeps and their combinations."""
    attempts = {key: [] for key in CONDITIONS}
    for run in range(experiment.runs):
        samples = simulate_run(generator, pair, experiment, run)
        for key, trials in samples.items():
            attempts[key].extend(trials)
        if progress:
            print(f"Finished run {run + 1} of {experiment.runs}", flush=True)

    counts = {}
    for key, trials in attempts.items():
        for rules, totals in count_outcomes(trials, experiment.runs).items():
            counts[key, rules] = totals
    return Results(experiment, attempts, counts)


def write_csv(path, results, pair):
    """Record each repeat separately so run-to-run variation stays visible."""
    exp = results.experiment
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(
            "run first_sample count_per_posture aim_seed noise_seed spacing_in height_in "
            "aim_deg noise_px max_angle_deg min_gap_deg attempts correct wrong no_selection".split()
        )
        for (condition, rules), rows in results.counts.items():
            for run, counts in enumerate(rows):
                writer.writerow(
                    [
                        run + 1,
                        exp.seed + run * exp.count,
                        exp.count,
                        exp.aim_seed,
                        exp.noise_seed,
                        round(pair.baseline, 6),
                        pair.left.position[2],
                        *condition,
                        rules.max_angle_deg,
                        rules.min_gap_deg,
                        counts.sum(),
                        *counts,
                    ]
                )


def print_summary(results):
    print("Aim    Noise    Cutoff    Lead    Correct    Wrong    No selection")
    for condition in ((0, 0), (0, 2), (3, 0), (3, 2)):
        cutoffs = CUTOFFS if condition == (3, 2) else (15,)
        for cutoff in cutoffs:
            rules = SelectionRules(cutoff, 5)
            counts = results.totals(condition, rules)
            print(
                f"{condition[0]:>2}°    {condition[1]:>2} px    {cutoff:>3}°     5°    "
                f"{counts[0]:>6,}   {counts[1]:>6,}    {counts[2]:>8,}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--example", action="store_true", help="Use synthetic measurements"
    )
    parser.add_argument("--spacing", type=int, choices=(12, 18), default=18)
    parser.add_argument("--height", type=float, default=90, help="Bar height in inches")
    parser.add_argument(
        "--runs", type=int, default=5, help="Independent batches of poses"
    )
    parser.add_argument(
        "--count", type=int, default=20, help="Samples per posture in each run"
    )
    parser.add_argument(
        "--seed", type=int, default=600, help="First viewer sample number"
    )
    parser.add_argument("--aim-seed", type=int, default=0)
    parser.add_argument("--noise-seed", type=int, default=0)
    parser.add_argument("--save", type=Path, help="Save the default comparison chart")
    parser.add_argument(
        "--csv", type=Path, help="Export counts per run and combination"
    )
    args = parser.parse_args()

    try:
        experiment = Experiment(
            args.runs, args.count, args.seed, args.aim_seed, args.noise_seed
        )
        generator = PoseGenerator(*load_environment(args.example))
        pairs = dresser_pairs(
            generator.room, load_camera_settings(args.example), args.height
        )
        pair = next(pair for pair in pairs if round(pair.baseline) == args.spacing)
        results = simulate(generator, pair, experiment, progress=True)
    except ValueError as error:
        parser.error(str(error))

    print_summary(results)
    if args.csv:
        write_csv(args.csv, results, pair)
    if args.save or not args.csv:
        from monte_carlo_view import show_results

        show_results(results, generator, pair, args.save)


if __name__ == "__main__":
    main()
