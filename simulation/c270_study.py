"""Run the same pointing trials with a Logitech C270 at each camera position.

From the project root, run .venv/bin/python simulation/c270_study.py
Add --setup split to try two independent brackets or --setup reference to
repeat the original 1080p experiment. Use --save chart.png or --csv trials.csv.
"""

import argparse
from math import atan, degrees, hypot, radians, tan
from pathlib import Path

import numpy as np

from camera import Camera
from human_aim import AimVariation
from lamp_selection import SelectionRules, add_selection_arguments
from landmark_noise import LandmarkNoise
from placement import StereoPair, load_camera_settings, place_cameras
from poses import PoseGenerator
from selection_study import Settings, print_summary, run_study, write_csv
from zones import load_environment


# https://www.logitech.com/en-us/shop/p/c270-hd-webcam
# 30 fps describes the stream. Each attempt here scores a single synchronized
# image pair, so a 1.5 second hold does not yield 45 independent predictions.
WIDTH, HEIGHT = 1280, 720
DIAGONAL_DEG = 55
SETUPS = ("dresser", "split", "reference", "wide720")


def horizontal_angle(diagonal_deg):
    """Convert a diagonal pinhole angle to horizontal using square pixels."""
    if not 0 < diagonal_deg < 180:
        raise ValueError("Diagonal field of view must be between 0 and 180 degrees")

    width_fraction = WIDTH / hypot(WIDTH, HEIGHT)
    return degrees(2 * atan(width_fraction * tan(radians(diagonal_deg) / 2)))


def separate_brackets(room, horizontal_deg):
    """Aim each lens into the room independently at a height of 90 inches."""

    def lens(x, y, yaw_deg, tilt_deg):
        center = np.array([x, y, 90.0])
        if not room.contains(center) or center[2] >= room.height:
            raise ValueError("Check the bracket positions against this room")

        # Yaw starts at +Y. Turning toward the dresser gives negative yaw.
        yaw, tilt = np.radians([yaw_deg, tilt_deg])
        forward = np.array([np.sin(yaw), np.cos(yaw), -np.tan(tilt)])
        return Camera(
            tuple(center), tuple(center + 12 * forward), WIDTH, HEIGHT, horizontal_deg
        )

    # Treat these as candidate optical centers, not measured bracket locations.
    # Both sit three inches inside their respective sections of the left wall.
    entrance_x, back_y = room.floor[:, :2].max(axis=0)
    closet_x = room.floor[1, 0]
    return StereoPair(
        lens(entrance_x - 3, back_y - 17, -105, 20),
        lens(closet_x - 3, 5, -60, 25),
    )


def make_pair(room, setup, diagonal_deg=DIAGONAL_DEG):
    """Change resolution and field of view separately at the original mount."""
    if setup not in SETUPS:
        raise ValueError(f"Unknown camera setup {setup}")

    if setup == "split":
        return separate_brackets(room, horizontal_angle(diagonal_deg))

    # Preserve the original dresser trial even if local camera defaults change.
    settings = load_camera_settings(example=True)
    settings["dresser"].update(
        midpoint_in=[10, 10, 90], baseline_in=18, yaw_deg=40, tilt_deg=35
    )
    width, height = (1920, 1080) if setup == "reference" else (WIDTH, HEIGHT)
    angle = horizontal_angle(diagonal_deg) if setup == "dresser" else 90
    settings.update(width_px=width, height_px=height, horizontal_fov_deg=angle)
    return place_cameras(room, "dresser", settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", choices=SETUPS, default="dresser")
    parser.add_argument(
        "--diagonal-deg",
        type=float,
        default=DIAGONAL_DEG,
        help="C270 diagonal field of view",
    )
    parser.add_argument(
        "--example", action="store_true", help="Use synthetic room measurements"
    )
    parser.add_argument("--seed", type=int, default=700, help="First pose sample")
    parser.add_argument("--count", type=int, default=100, help="Poses per posture")
    parser.add_argument("--aim-deg", type=float, default=3)
    parser.add_argument("--noise-px", type=float, default=2)
    parser.add_argument(
        "--error-seed", type=int, default=1, help="Seed for both error models"
    )
    parser.add_argument("--save", type=Path)
    parser.add_argument("--csv", type=Path)
    add_selection_arguments(parser)
    args = parser.parse_args()

    try:
        generator = PoseGenerator(*load_environment(args.example))
        pair = make_pair(generator.room, args.setup, args.diagonal_deg)
        settings = Settings(
            SelectionRules(args.max_angle, args.min_gap),
            AimVariation(args.aim_deg, args.error_seed),
            LandmarkNoise(args.noise_px, args.error_seed),
        )
        trials = run_study(generator, pair, settings, seed=args.seed, count=args.count)
    except ValueError as error:
        parser.error(str(error))

    camera = pair.left
    print(
        f"{args.setup} · {camera.width_px} × {camera.height_px} · "
        f"{camera.horizontal_fov_deg:.2f}° horizontal · {camera.vertical_fov_deg:.2f}° vertical"
    )
    print_summary(trials, generator.room.lamps)
    if args.csv:
        write_csv(args.csv, trials, generator.room.lamps, pair, settings)
    if args.save or not args.csv:
        from accuracy_view import show_results

        name = "C270" if args.setup in ("dresser", "split") else "Control"
        title = f"{name} · {args.setup} · {camera.horizontal_fov_deg:.1f}° horizontal"
        show_results(trials, generator, pair, settings, args.save, heading=title)


if __name__ == "__main__":
    main()
