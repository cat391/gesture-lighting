"""Simulate detector error after visibility checks and before triangulation."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from triangulation import triangulate
from visibility import StereoVisibility, VISIBLE


NOISE_LEVELS_PX = (0, 2, 5, 10, 20)


@dataclass(frozen=True)
class Observations:
    """One row per joint in each image. A hidden joint has no measured pixel."""

    left: np.ndarray
    right: np.ndarray

    def reconstruct(self, pair):
        """Triangulation rejects missing rows and measurements outside the sensor."""
        return triangulate(pair, self.left, self.right)


@dataclass(frozen=True)
class LandmarkNoise:
    """Model independent Gaussian errors in horizontal and vertical pixels.

    Sigma is the standard deviation along each axis. These are simulated
    error levels until we can measure a real detector on the installed pair.
    """

    sigma_px: float = 0
    seed: int = 0

    def __post_init__(self):
        if not isfinite(self.sigma_px) or self.sigma_px < 0:
            raise ValueError("Use a finite, nonnegative pixel noise level")
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("Use a nonnegative integer noise seed")

    def observe(
        self, report: StereoVisibility, *, scenario, sample, side, lamp
    ) -> Observations:
        """Repeat a trial even when the viewer or a batch visits it out of order."""
        views = (report.left, report.right)
        pixels = np.stack([view.pixels for view in views]).astype(float, copy=False)

        if self.sigma_px:
            # Leave the camera placement and sigma out of the key. Comparing
            # mounts reuses the same errors, and doubling sigma doubles each
            # offset without moving the person or changing the pointing ray.
            trial = f"{self.seed}/{sample}/{scenario}/{side}/{lamp}"
            rng = np.random.default_rng(list(trial.encode("utf-8")))
            pixels += self.sigma_px * rng.standard_normal(pixels.shape)

        # Mask after drawing every offset so hiding a shoulder cannot change
        # the wrist's error. Keep off-sensor estimates unclipped so the solver
        # can reject them instead of manufacturing a point on the image edge.
        visible = np.array([view.status for view in views]) == VISIBLE
        pixels[~visible] = np.nan
        return Observations(pixels[0], pixels[1])


def add_noise_arguments(parser):
    """Give the text report and camera viewer the same detector settings."""
    parser.add_argument(
        "--noise-px",
        type=float,
        help="Show stereo results with Gaussian error per axis in pixels (0 for ideal)",
    )
    parser.add_argument(
        "--noise-seed",
        type=int,
        default=0,
        help="Change the detector errors while keeping the same pose",
    )
