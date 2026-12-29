"""Estimate the pointing ray from reconstructed joints in room coordinates."""

from dataclasses import dataclass

import numpy as np

from visibility import LANDMARKS


ELBOW = LANDMARKS.index("Elbow")
WRIST = LANDMARKS.index("Wrist")


@dataclass(frozen=True)
class PointingRay:
    """One wrist origin and unit direction per arm, with NaNs for missing rays."""

    origin_in: np.ndarray
    direction: np.ndarray

    @property
    def valid(self):
        return np.isfinite(self.direction).all(axis=-1)


def forearm_ray(points_in) -> PointingRay:
    """Use only the elbow and wrist of a single arm or a batch of arms.

    The shoulder can point elsewhere when the elbow bends. Starting the ray
    at the wrist also lets us use a gesture when the fingertip is hidden.
    """
    points = np.asarray(points_in, dtype=float)
    if points.shape[-2:] != (len(LANDMARKS), 3):
        raise ValueError("Expected arm landmarks with shape (..., 4, 3)")

    elbow = points[..., ELBOW, :]
    wrist = points[..., WRIST, :]
    seen = np.isfinite(elbow).all(axis=-1) & np.isfinite(wrist).all(axis=-1)
    forearm = np.zeros_like(wrist)
    np.subtract(wrist, elbow, out=forearm, where=seen[..., None])
    length = np.linalg.norm(forearm, axis=-1, keepdims=True)

    # Coincident joints have no direction. Leave the entire ray missing
    # instead of normalizing a zero vector or substituting a model joint.
    usable = length > 1e-10
    direction = np.full_like(wrist, np.nan)
    np.divide(forearm, length, out=direction, where=usable)
    return PointingRay(np.where(usable, wrist, np.nan), direction)


def angular_error_deg(estimate, reference):
    """Measure the angle between two unit directions, independent of origin."""
    # atan2 retains precision near zero and counts a reversed ray as 180°.
    sine = np.linalg.norm(np.cross(estimate, reference), axis=-1)
    cosine = np.sum(np.multiply(estimate, reference), axis=-1)
    return np.degrees(np.arctan2(sine, cosine))
