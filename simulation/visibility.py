"""Evaluate one pointing gesture from both cameras without assuming detection."""

from dataclasses import dataclass

import numpy as np

from occlusion import build_obstacles


LANDMARKS = ("Shoulder", "Elbow", "Wrist", "Fingertip")
VISIBLE = "Visible"
# A visual warning for nearly end-on forearms, not a measured detector cutoff.
END_ON_DEG = 20


@dataclass(frozen=True)
class CameraView:
    """Image coordinates and a separate line-of-sight result for each joint."""

    pixels: np.ndarray
    status: tuple[str, ...]
    forearm_px: float | None
    angle_deg: float | None

    @property
    def foreshortened(self):
        """A small viewing angle compresses the forearm in the image."""
        return self.angle_deg is not None and self.angle_deg < END_ON_DEG


@dataclass(frozen=True)
class StereoVisibility:
    """Keep monocular observations separate from the shared stereo landmarks."""

    left: CameraView
    right: CameraView

    @property
    def shared(self):
        """Both cameras must see the same point to triangulate it."""
        return tuple(
            a == b == VISIBLE for a, b in zip(self.left.status, self.right.status)
        )

    @property
    def summary(self):
        """Explain which of the two points needed for aiming is missing."""
        missing = [
            name.lower()
            for name, seen in zip(LANDMARKS[1:3], self.shared[1:3])
            if not seen
        ]
        if not missing:
            return "Elbow and wrist visible to both cameras"
        return "Missing from stereo view    /    " + " and ".join(missing)

    @property
    def forearm_visible(self):
        """The current pointing direction uses the elbow and wrist."""
        return self.shared[1] and self.shared[2]


def camera_view(camera, arm, obstacles):
    """Separate framing, obstruction and geometric foreshortening for one lens."""
    points = arm.points
    image = camera.project(points)
    blockers = obstacles.blockers(camera.position, points)
    status = []
    for depth, framed, blocker in zip(image.depth_in, image.in_frame, blockers):
        if depth <= 1e-10:
            status.append("Behind camera")
        elif not framed:
            status.append("Out of frame")
        else:
            status.append(blocker or VISIBLE)

    # Even an occluded joint has a geometric projection. Only report a
    # pixel span when both ends lie inside the image, and keep their status.
    pixels = angle = None
    if image.in_frame[1:3].all():
        pixels = float(np.linalg.norm(image.pixels[2] - image.pixels[1]))
        forearm = points[2] - points[1]
        sightline = points[1:3].mean(axis=0) - camera.position
        # Use the acute angle so reaching toward and away from the lens
        # give the same warning. A broadside view is 90 degrees.
        sine = np.linalg.norm(np.cross(forearm, sightline))
        cosine = abs(forearm @ sightline)
        angle = float(np.degrees(np.arctan2(sine, cosine)))

    return CameraView(image.pixels, tuple(status), pixels, angle)


def assess_visibility(room, pair, gesture, *, mesh=None):
    """Trace both lenses after the person has turned toward the selected lamp."""
    obstacles = mesh if mesh is not None else build_obstacles(room, gesture)
    return StereoVisibility(
        camera_view(pair.left, gesture.arm, obstacles),
        camera_view(pair.right, gesture.arm, obstacles),
    )
