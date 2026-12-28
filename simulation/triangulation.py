"""Recover room coordinates from corresponding pixels in two calibrated views."""

from dataclasses import dataclass

import numpy as np

from placement import StereoPair
from visibility import StereoVisibility


@dataclass(frozen=True)
class Reconstruction:
    """Keep the input order, including missing landmarks.

    points_in holds room XYZ in inches. reprojection_error_px holds the left
    and right pixel distances after projecting the recovered point back into
    each camera. Missing or unsolvable rows contain NaNs in both arrays.
    """

    points_in: np.ndarray
    reprojection_error_px: np.ndarray
    status: np.ndarray

    @property
    def valid(self):
        """True only for a finite 3D solution in front of both cameras."""
        return self.status == "Recovered"


def _solve(pair, left, right):
    """Solve the four projection equations for each pair of observed pixels."""
    equations = []
    for camera, pixels in ((pair.left, left), (pair.right, right)):
        # Projection gives [u * depth, v * depth, depth]. Multiplying the
        # last row by u or v and subtracting eliminates the unknown depth.
        projection = camera.projection_matrix
        equations.append(projection[:2] - pixels[:, :, None] * projection[2])

    # Each 4 x 4 system has a homogeneous solution [x, y, z, w]. The last
    # right singular vector minimizes the residual across the two views.
    system = np.concatenate(equations, axis=1)
    _, singular_values, vectors = np.linalg.svd(system)
    solution = vectors[:, -1]
    scale = solution[:, 3]

    # We need three independent constraints for a unique finite point.
    # Parallel rays can produce a solution at infinity with w near zero.
    independent = singular_values[:, 2] > singular_values[:, 0] * 1e-12
    finite = independent & (np.abs(scale) > 1e-12)
    return finite, solution[finite, :3] / scale[finite, None]


def triangulate(
    pair: StereoPair, left_pixels, right_pixels, *, shared=None
) -> Reconstruction:
    """Reconstruct a pixel pair or matching arrays shaped (..., 2).

    The optional boolean mask has shape (...) and tells us which points
    were actually observed in both images. Reject bad observations one at
    a time so a hidden wrist never shifts the indices of the other joints.
    """
    left = np.asarray(left_pixels, dtype=float)
    right = np.asarray(right_pixels, dtype=float)
    if left.shape != right.shape or left.shape[-1:] != (2,):
        raise ValueError("Both pixel arrays must have the same shape ending in 2")
    if pair.baseline <= 1e-10:
        raise ValueError("Triangulation needs two distinct camera centers")

    shape = left.shape[:-1]
    if shared is None:
        shared = np.ones(shape, dtype=bool)
    shared = np.asarray(shared)
    if shared.shape != shape or shared.dtype != bool:
        raise ValueError("Use one boolean visibility flag per pixel pair")

    left = left.reshape(-1, 2)
    right = right.reshape(-1, 2)
    points = np.full((len(left), 3), np.nan)
    errors = np.full((len(left), 2), np.nan)
    status = np.full(len(left), "Missing", dtype=object)

    # A simulation can project an occluded point even though a real lens
    # would never see it. Exclude it before solving, along with NaNs.
    observed = (
        shared.ravel() & np.isfinite(left).all(axis=1) & np.isfinite(right).all(axis=1)
    )
    in_frame = observed.copy()
    for camera, pixels in ((pair.left, left), (pair.right, right)):
        size = [camera.width_px, camera.height_px]
        in_frame &= ((pixels >= 0) & (pixels < size)).all(axis=1)
    status[observed & ~in_frame] = "Out of frame"

    rows = np.flatnonzero(in_frame)
    if rows.size:
        status[rows] = "Degenerate"
        finite, recovered = _solve(pair, left[rows], right[rows])
        rows = rows[finite]

        # Reversed correspondences can intersect behind a lens. Check both
        # depths, even when the algebraic solution has a tiny residual.
        images = (pair.left.project(recovered), pair.right.project(recovered))
        forward = (images[0].depth_in > 1e-10) & (images[1].depth_in > 1e-10)
        status[rows[~forward]] = "Behind camera"
        rows = rows[forward]
        status[rows] = "Recovered"
        points[rows] = recovered[forward]
        for column, (image, pixels) in enumerate(zip(images, (left, right))):
            difference = image.pixels[forward] - pixels[rows]
            errors[rows, column] = np.linalg.norm(difference, axis=1)

    return Reconstruction(
        points.reshape(*shape, 3), errors.reshape(*shape, 2), status.reshape(shape)
    )


def triangulate_landmarks(pair: StereoPair, report: StereoVisibility) -> Reconstruction:
    """Recover the shoulder, elbow, wrist and fingertip from a visibility report."""
    return triangulate(
        pair, report.left.pixels, report.right.pixels, shared=report.shared
    )
