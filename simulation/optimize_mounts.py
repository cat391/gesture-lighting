"""Compare the seven room placements and refine the dresser bar on matched poses.

Run .venv/bin/python simulation/optimize_mounts.py from the project root.
Use --save comparison.png and --csv scores.csv to export a noninteractive run.
"""

import argparse
import csv
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from mount_view import comparison_mounts
from occlusion import build_obstacles, intersection_fractions
from placement import StereoPair, load_camera_settings, place_cameras
from pointing import SIDES, UnreachableTarget, point_at
from poses import PoseGenerator, SCENARIOS
from zones import load_environment


@dataclass(frozen=True)
class Mount:
    """Keep the exact lenses with the result so replay never uses a different bar."""

    name: str
    pair: StereoPair

    @property
    def dimensions(self):
        """Return height, spacing, horizontal aim from +Y and downward tilt."""
        forward = self.pair.left.rotation[2]
        yaw = np.degrees(np.arctan2(forward[0], forward[1]))
        return tuple(
            round(float(v), 6)
            for v in (
                self.pair.left.position[2],
                self.pair.baseline,
                yaw,
                self.pair.tilt_deg,
            )
        )


def dresser_grid(room, settings, experiment):
    """Keep the selected midpoint in plan and sweep around its height and aim."""
    base = settings["dresser"]
    x, y, height = base["midpoint_in"]
    current = place_cameras(room, "dresser", settings)
    mounts = [Mount("Dresser corner", current)]
    rejected = []

    # Include the original first so an exact tie never displaces it. The
    # grid includes single-variable changes as well as their combinations.
    heights = sorted(set(experiment["height_in"]) | {height})
    spacings = sorted(set(experiment["baseline_in"]) | {base["baseline_in"]})
    yaws = [base["yaw_deg"] + offset for offset in (-10, 0, 10)]
    tilts = [base["tilt_deg"] + offset for offset in (-10, -5, 0, 5)]
    for z, spacing, yaw, tilt in product(heights, spacings, yaws, tilts):
        dimensions = (z, spacing, yaw, tilt)
        if dimensions == mounts[0].dimensions:
            continue
        candidate = dict(
            base, midpoint_in=[x, y, z], baseline_in=spacing, yaw_deg=yaw, tilt_deg=tilt
        )
        try:
            pair = place_cameras(room, "dresser", {**settings, "dresser": candidate})
        except ValueError as error:
            # An overhanging bar is an invalid experiment, not a zero score.
            rejected.append((dimensions, str(error)))
            continue
        mounts.append(Mount("Dresser variant", pair))
    return mounts, rejected


@dataclass
class Score:
    """One row per starting pose and lamp. Columns are separate left/right attempts."""

    mount: Mount
    samples: list[tuple[str, int, str]]
    reachable: np.ndarray
    visible: np.ndarray

    @property
    def both(self):
        """Either hand can be chosen freely for this pose and lamp."""
        return self.visible.all(axis=1)

    @property
    def either(self):
        """At least one hand works, even if the user has to switch arms."""
        return self.visible.any(axis=1)

    @property
    def rank(self):
        """Favor independent arm choice, then total coverage."""
        return self.both.sum(), self.either.sum()

    def rates(self, rows=slice(None)):
        """Keep unreachable gestures in the denominator of every coverage rate."""
        left, right = self.visible[rows].mean(axis=0)
        return left, right, self.both[rows].mean(), self.either[rows].mean()


def clear_sightlines(mesh, arm, positions):
    """Test each distinct lens location once, even if several tilts share it."""
    # Obstruction is symmetric along a segment. Starting at a joint lets us
    # trace to every candidate lens using the same triangles in one batch.
    clear = np.ones(len(positions), dtype=bool)
    for joint in (1, 2):
        # Match Obstacles.blockers: a joint's own adjacent segments don't hide it.
        keep = ~np.isin(mesh.arm_segments, [joint - 1, joint])
        hits = intersection_fractions(
            arm.points[joint], positions, mesh.triangles[keep]
        )
        clear &= ~np.isfinite(hits).any(axis=1)
    return clear


def compare(generator, mounts, *, seed, count):
    """Generate and turn each person once. Change only the stereo camera geometry."""
    if seed < 0 or count < 1 or not mounts:
        raise ValueError(
            "Use a nonnegative seed, a positive count and at least one mount"
        )

    room = generator.room
    lenses = [(mount.pair.left, mount.pair.right) for mount in mounts]
    positions = list(dict.fromkeys(lens.position for pair in lenses for lens in pair))
    index = {position: i for i, position in enumerate(positions)}
    samples, points, reachable, clear = [], [], [], []

    for scenario, zone in SCENARIOS.items():
        if not len(generator.zones[zone].points):
            continue
        for sample in range(seed, seed + count):
            pose = generator.generate(scenario, seed=sample)[0]
            for lamp, target in room.lamps.items():
                samples.append((scenario, sample, lamp))
                for side in SIDES:
                    try:
                        gesture = point_at(pose, target, side, room=room)
                    except UnreachableTarget:
                        reachable.append(False)
                        continue
                    reachable.append(True)
                    points.append(gesture.arm.points[1:3])
                    mesh = build_obstacles(room, gesture)
                    clear.append(clear_sightlines(mesh, gesture.arm, positions))

    if not samples:
        raise ValueError("No available poses in this room")
    # Project all reachable elbows and wrists together. Scatter back into
    # the original order before pairing the two arms of each starting pose.
    reachable = np.array(reachable).reshape(-1, 2)
    points = np.array(points).reshape(-1, 2, 3)
    clear = np.array(clear, dtype=bool).reshape(-1, len(positions))
    scores = []
    for mount, pair in zip(mounts, lenses):
        shared = np.ones(len(points), dtype=bool)
        for lens in pair:
            framed = lens.project(points).in_frame.all(axis=1)
            shared &= framed & clear[:, index[lens.position]]
        visible = np.zeros_like(reachable)
        visible[reachable] = shared
        scores.append(Score(mount, samples, reachable, visible))
    return scores


def select_dresser(search):
    """On tied scores, prefer the fewest changes to the chosen mount."""
    original = search[0].mount.dimensions

    def priority(score):
        changes = sum(a != b for a, b in zip(original, score.mount.dimensions))
        return (*score.rank, -changes)

    return max(search, key=priority)


def optimize(generator, settings, experiment, *, seed=400, count=100, check_count=100):
    """Select the dresser settings once, then test on new, disjoint viewer seeds."""
    if min(count, check_count) < 1 or seed < 0:
        raise ValueError("Use positive sample counts and a nonnegative seed")
    grid, rejected = dresser_grid(generator.room, settings, experiment)
    print(
        f"Comparing {len(grid)} dresser settings on samples {seed}–{seed+count-1}",
        flush=True,
    )
    search = compare(generator, grid, seed=seed, count=count)
    winner = select_dresser(search)
    finalists = [
        Mount(name, pair) for name, pair in comparison_mounts(generator.room, settings)
    ]
    if winner.mount != grid[0]:
        finalists.insert(1, winner.mount)
    start = seed + count
    print(
        f"Checking {len(finalists)} placements on samples {start}–{start+check_count-1}",
        flush=True,
    )
    checked = compare(generator, finalists, seed=start, count=check_count)
    return search, rejected, checked


def write_csv(path, search, rejected, checked):
    """Include failed fits and preserve counts for each posture and lamp."""
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(
            [
                "stage",
                "mount",
                "height_in",
                "spacing_in",
                "yaw_deg",
                "tilt_deg",
                "scenario",
                "lamp",
                "first_seed",
                "last_seed",
                "samples",
                "left_visible",
                "right_visible",
                "both_visible",
                "either_visible",
                "both_reachable",
                "either_reachable",
                "fit_error",
            ]
        )
        for dimensions, reason in rejected:
            writer.writerow(
                ["search", "Dresser variant", *dimensions, *[""] * 11, reason]
            )

        for stage, scores in (("search", search), ("check", checked)):
            # Every mount in one pass has exactly the same sample order.
            groups = {("all", "all"): slice(None)}
            for index, (scenario, _, lamp) in enumerate(scores[0].samples):
                groups.setdefault((scenario, lamp), []).append(index)

            for score in scores:
                first = score.samples[0][1]
                last = score.samples[-1][1]
                for (scenario, lamp), rows in groups.items():
                    visible = score.visible[rows]
                    reachable = score.reachable[rows]
                    writer.writerow(
                        [
                            stage,
                            score.mount.name,
                            *score.mount.dimensions,
                            scenario,
                            lamp,
                            first,
                            last,
                            len(visible),
                            *visible.sum(axis=0),
                            visible.all(axis=1).sum(),
                            visible.any(axis=1).sum(),
                            reachable.all(axis=1).sum(),
                            reachable.any(axis=1).sum(),
                            "",
                        ]
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--example", action="store_true", help="Use synthetic measurements"
    )
    parser.add_argument("--seed", type=int, default=400, help="First search sample")
    parser.add_argument(
        "--count", type=int, default=100, help="Search samples per posture"
    )
    parser.add_argument(
        "--check-count",
        type=int,
        default=100,
        help="New samples per posture for the final comparison",
    )
    parser.add_argument("--csv", type=Path, help="Export counts and invalid settings")
    parser.add_argument(
        "--save", type=Path, help="Save a chart instead of opening a window"
    )
    args = parser.parse_args()

    try:
        room, body, experiment = load_environment(args.example)
        generator = PoseGenerator(room, body, experiment)
        results = optimize(
            generator,
            load_camera_settings(args.example),
            experiment,
            seed=args.seed,
            count=args.count,
            check_count=args.check_count,
        )
    except ValueError as error:
        parser.error(str(error))

    search, rejected, checked = results
    print(f"{len(rejected)} settings excluded because the bar did not fit")
    print(
        "Mount                Height  Spacing    Yaw   Tilt     Left   Right    Both   Either"
    )
    for score in sorted(checked, key=lambda item: item.rank, reverse=True):
        height, spacing, yaw, tilt = score.mount.dimensions
        rates = "".join(f"{value:8.1%}" for value in score.rates())
        print(
            f"{score.mount.name:<21}{height:5g}in {spacing:5g}in {yaw:6.1f}° {tilt:4g}° {rates}"
        )

    if args.csv:
        write_csv(args.csv, *results)
    if args.save or not args.csv:
        from optimization_view import show_comparison

        show_comparison(generator, checked, args.save)


if __name__ == "__main__":
    main()
