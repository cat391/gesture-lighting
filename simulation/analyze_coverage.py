"""Compare stereo framing across the same room locations for each camera pair."""

import argparse
from copy import deepcopy
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from placement import WALLS, load_camera_settings, place_cameras
from zones import load_environment, sample_zones


def frame_counts(pair, points):
    """Count how many cameras include each point, ignoring physical obstructions."""
    left = pair.left.project(points).in_frame
    right = pair.right.project(points).in_frame
    return left.astype(np.uint8) + right


@dataclass
class Trial:
    """One mount and one set of lens settings, including any placement failure."""

    wall: str
    variable: str
    value: float | None
    settings: dict
    counts: dict
    error: str = ""

    def shared(self, zone):
        """Missing geometry has no percentage. Zero means every sample missed."""
        if self.error or len(zone.points) == 0:
            return np.nan
        return np.mean(self.counts[zone.name] == 2)


def run_trials(room, zones, cameras, experiment):
    """Vary one input at a time, preserving the original configuration."""
    results = []
    mounts = ("corner", *WALLS) if room.closet else WALLS

    def evaluate(wall, variable, value, settings):
        """Record invalid placements separately from valid views with no overlap."""
        try:
            pair = place_cameras(room, wall, settings)
        except ValueError as error:
            return Trial(wall, variable, value, settings, {}, str(error))

        counts = {zone.name: frame_counts(pair, zone.points) for zone in zones}
        return Trial(wall, variable, value, settings, counts)

    for wall in mounts:
        results.append(evaluate(wall, "default", None, cameras))

        for variable in ("horizontal_fov_deg", "baseline_in", "height_in"):
            for value in experiment[variable]:
                settings = deepcopy(cameras)
                if wall == "corner" and variable == "height_in":
                    # Corner mounts specify clearance relative to the door top.
                    settings["corner"]["height_above_doors_in"] = (
                        value - room.closet.height
                    )
                elif wall == "corner" and variable == "baseline_in":
                    settings["corner"][variable] = value
                else:
                    settings[variable] = value

                results.append(evaluate(wall, variable, value, settings))

    return results


def write_csv(path, room, zones, trials):
    """Export counts, actual lens geometry and skipped settings for reproducibility."""
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(
            [
                "mount",
                "variable",
                "value",
                "baseline_in",
                "height_in",
                "horizontal_fov_deg",
                "tilt_deg",
                "zone",
                "sample_height_in",
                "samples",
                "neither",
                "one",
                "both",
                "both_pct",
                "note",
            ]
        )

        for trial in trials:
            if trial.error:
                writer.writerow(
                    [trial.wall, trial.variable, trial.value]
                    + [""] * 11
                    + [trial.error]
                )
                continue

            pair = place_cameras(room, trial.wall, trial.settings)
            for zone in zones:
                counts = np.bincount(trial.counts[zone.name], minlength=3)
                shared = trial.shared(zone)
                writer.writerow(
                    [
                        trial.wall,
                        trial.variable,
                        trial.value,
                        round(pair.baseline, 4),
                        pair.left.position[2],
                        pair.left.horizontal_fov_deg,
                        round(pair.tilt_deg, 3),
                        zone.name,
                        zone.height,
                        len(zone.points),
                        *counts,
                        "" if np.isnan(shared) else round(100 * shared, 4),
                        "No samples in this zone" if np.isnan(shared) else "",
                    ]
                )


def load_analysis(example=False):
    """Add the camera settings to the environment shared with pose generation."""
    room, body, experiment = load_environment(example)
    return room, body, load_camera_settings(example), experiment


def main():
    """Run all comparisons and optionally save the table or underlying data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", action="store_true")
    parser.add_argument("--step", type=float, help="Grid spacing in inches")
    parser.add_argument("--csv", type=Path, help="Write sample counts for every trial")
    parser.add_argument(
        "--save", type=Path, help="Export the comparison instead of opening a window"
    )
    args = parser.parse_args()

    room, body, cameras, experiment = load_analysis(args.example)
    if args.step is not None:
        experiment["grid_step_in"] = args.step

    try:
        zones = sample_zones(room, body, experiment)
        trials = run_trials(room, zones, cameras, experiment)
    except ValueError as error:
        parser.error(str(error))

    if args.csv:
        write_csv(args.csv, room, zones, trials)

    if args.csv and not args.save:
        return

    import matplotlib.pyplot as plt
    from coverage_view import create_comparison

    figure = create_comparison(
        room, zones, trials, experiment["grid_step_in"], interactive=args.save is None
    )
    if args.save:
        figure.savefig(args.save, dpi=160)
        plt.close(figure)
    else:
        plt.show()


if __name__ == "__main__":
    main()
