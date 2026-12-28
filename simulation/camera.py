"""Ideal pinhole camera with room coordinates in inches and image coordinates in pixels."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Camera:
    """Describe a camera by its optical center, aim point and image settings.

    The camera looks along its local +Z axis. Local +X points right in the
    image and +Y points down. The room uses +Z for height above the floor.
    """

    position: tuple[float, float, float]
    target: tuple[float, float, float]
    width_px: int = 1920
    height_px: int = 1080
    horizontal_fov_deg: float = 90.0
    up: tuple[float, float, float] = (0, 0, 1)

    def __post_init__(self):
        """Reject impossible lenses and poses that cannot define an image plane."""
        for size in (self.width_px, self.height_px):
            if not isinstance(size, int) or size <= 0:
                raise ValueError("Image dimensions must be positive integers")

        if not 0 < self.horizontal_fov_deg < 180:
            raise ValueError(
                "Horizontal field of view must be between 0 and 180 degrees"
            )

        for vector in (self.position, self.target, self.up):
            if np.shape(vector) != (3,) or not np.isfinite(vector).all():
                raise ValueError("Camera vectors need three finite coordinates")

        direction = np.subtract(self.target, self.position)
        if np.linalg.norm(direction) == 0:
            raise ValueError("The target must differ from the camera position")

        # A camera looking straight down needs a horizontal reference for
        # image up. Otherwise rotating it about its optical axis is ambiguous.
        if np.linalg.norm(np.cross(direction, self.up)) == 0:
            raise ValueError(
                "Choose a nonzero up vector that is not parallel to the viewing direction"
            )

    @property
    def focal_length_px(self):
        """Use the right triangle from the optical axis to the image edge."""
        half_angle = np.deg2rad(self.horizontal_fov_deg) / 2
        return (self.width_px / 2) / np.tan(half_angle)

    @property
    def vertical_fov_deg(self):
        """Square pixels give both axes the same focal length in pixels."""
        half_angle = np.arctan((self.height_px / 2) / self.focal_length_px)
        return np.rad2deg(2 * half_angle)

    @property
    def intrinsic_matrix(self):
        """Return K, which scales and centers a normalized image point."""
        focal_length = self.focal_length_px

        # Use continuous coordinates starting at the upper-left image edge.
        # Calibration can later replace this ideal center with a measured one.
        center_x = self.width_px / 2
        center_y = self.height_px / 2

        return np.array(
            [
                [focal_length, 0, center_x],
                [0, focal_length, center_y],
                [0, 0, 1],
            ]
        )

    @property
    def rotation(self):
        """Express the camera's right, down and forward axes in room coordinates."""
        forward = np.subtract(self.target, self.position)
        forward = forward / np.linalg.norm(forward)

        # Cross products give perpendicular axes even when the camera tilts.
        # Their order sets the signs, so reversing one would mirror the image.
        right = np.cross(forward, self.up)
        right = right / np.linalg.norm(right)
        down = np.cross(forward, right)

        # Each row takes a dot product with a room vector to find how much
        # of that vector points right, down or forward relative to the lens.
        return np.vstack([right, down, forward])

    @property
    def extrinsic_matrix(self):
        """Return [R | t], the transform from the room to the camera."""
        rotation = self.rotation

        # A room point P becomes R @ (P - position). Expanding the brackets
        # gives R @ P + t, so the last column must be -R @ position.
        translation = -(rotation @ self.position)

        return np.column_stack([rotation, translation])

    @property
    def projection_matrix(self):
        """Combine the pose and lens into a 3 by 4 projection matrix.

        Multiply by [x, y, z, 1] to get [u * depth, v * depth, depth].
        Only points with positive depth are in front of the camera.
        """
        return self.intrinsic_matrix @ self.extrinsic_matrix


def main():
    """Trace two points through a level camera to show how depth is lost."""
    # These round numbers make the arithmetic easy to check by hand.
    # They are an example pose, separate from the bedroom mounting options.
    camera = Camera(position=(40, 10, 60), target=(40, 90, 60))

    print(f"Focal length: {camera.focal_length_px:.1f} px")
    print(f"Vertical field of view: {camera.vertical_fov_deg:.2f} degrees")

    for point in [(60, 90, 50), (50, 50, 55)]:
        # The final 1 lets the last matrix column apply the translation.
        room_point = [*point, 1]
        camera_point = camera.extrinsic_matrix @ room_point
        scaled_x, scaled_y, depth = camera.projection_matrix @ room_point

        print(f"\nRoom coordinates (in): {point}")
        print(f"Right, down, forward (in): {tuple(camera_point.tolist())}")

        if depth <= 0:
            print("Point is on or behind the camera plane.")
            continue

        # Only the ratios of the offsets to depth survive this division.
        print(
            f"Image coordinates (px): ({scaled_x / depth:.1f}, {scaled_y / depth:.1f})"
        )


if __name__ == "__main__":
    main()
