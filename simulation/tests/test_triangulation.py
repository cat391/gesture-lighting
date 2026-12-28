"""Check stereo geometry independently of the simulated skeleton."""

from dataclasses import replace

import numpy as np
import pytest

from camera import Camera
from placement import StereoPair, load_camera_settings, place_cameras
from pointing import point_at
from poses import PoseGenerator
from triangulation import triangulate, triangulate_landmarks
from visibility import assess_visibility
from zones import load_environment


@pytest.fixture
def level_pair():
    """Place two level cameras 12 inches apart, looking along room +Y."""
    return StereoPair(
        Camera((0, 0, 50), (0, 1, 50)),
        Camera((12, 0, 50), (12, 1, 50)),
    )


def test_hand_calculated_pixels(level_pair):
    """A 144 px disparity gives 960 * 12 / 144 = 80 inches of forward depth."""
    # From the left lens, 240 px right means 20 inches along X. A point
    # 120 px below the image center lies 10 inches below the lens.
    result = triangulate(level_pair, [1200, 660], [1056, 660])
    assert result.valid
    np.testing.assert_allclose(result.points_in, [20, 80, 40], atol=1e-9)
    np.testing.assert_allclose(result.reprojection_error_px, [0, 0], atol=1e-9)


@pytest.mark.parametrize("height, spacing", [(89, 18), (90, 12)])
def test_dresser_round_trip_with_multiple_arms(height, spacing):
    """The recovered axes must stay in the room frame as the bar turns and tilts."""
    room, _, _ = load_environment(example=True)
    settings = load_camera_settings(example=True)
    settings["dresser"].update(midpoint_in=[10, 10, height], baseline_in=spacing)
    pair = place_cameras(room, "dresser", settings)
    points = np.array(
        [
            [[66.3, 73.1, 50.8], [63.5, 70.9, 43.7], [57, 72, 41], [48, 71, 42]],
            [[48, 82, 52], [47, 81.7, 45], [40, 79, 40], [33, 76, 39]],
        ]
    )
    left = pair.left.project(points)
    right = pair.right.project(points)
    result = triangulate(pair, left.pixels, right.pixels)
    assert result.valid.shape == (2, 4)
    assert result.valid.all()
    np.testing.assert_allclose(result.points_in, points, rtol=0, atol=1e-8)
    np.testing.assert_allclose(result.reprojection_error_px, 0, atol=1e-8)


def test_invalid_rows_do_not_shift_the_other_landmarks(level_pair):
    """Isolate hidden, missing, out-of-frame and impossible correspondences."""
    left = np.tile([1200.0, 660.0], (8, 1))
    right = np.tile([1056.0, 660.0], (8, 1))
    shared = np.ones(8, dtype=bool)
    shared[1] = False
    left[2, 1] = np.nan
    right[3, 0] = np.inf
    left[4, 0] = 1920
    right[5] = left[5]
    right[6, 0] = 1300

    with np.errstate(all="raise"):
        result = triangulate(level_pair, left, right, shared=shared)

    assert result.status.tolist() == [
        "Recovered",
        "Missing",
        "Missing",
        "Missing",
        "Out of frame",
        "Degenerate",
        "Behind camera",
        "Recovered",
    ]
    assert np.isnan(result.points_in[~result.valid]).all()
    assert np.isnan(result.reprojection_error_px[~result.valid]).all()
    np.testing.assert_allclose(result.points_in[result.valid], [[20, 80, 40]] * 2)


def test_unmatched_image_rows_have_a_measurable_residual(level_pair):
    """The residual is a pixel measurement and needs no known 3D point."""
    left = [1200, 660]
    right = [1056, 662]
    result = triangulate(level_pair, left, right)
    assert result.valid
    for i, (camera, observed) in enumerate(
        ((level_pair.left, left), (level_pair.right, right))
    ):
        projected = camera.project(result.points_in).pixels
        error = np.linalg.norm(projected - observed)
        assert error > 0
        assert result.reprojection_error_px[i] == pytest.approx(error)


def test_hidden_wrist_cannot_leak_from_the_model():
    """A finite pixel on an occluded joint must never be treated as a detection."""
    generator = PoseGenerator(*load_environment(example=True))
    room = generator.room
    pose = generator.generate("desk", seed=8)[0]
    gesture = point_at(pose, room.lamps["dresser"], "right", room=room)
    pair = place_cameras(room, "dresser", load_camera_settings(example=True))
    report = assess_visibility(room, pair, gesture)
    assert report.forearm_visible
    status = list(report.right.status)
    status[2] = "Torso"
    hidden = replace(report, right=replace(report.right, status=tuple(status)))
    result = triangulate_landmarks(pair, hidden)
    np.testing.assert_array_equal(result.valid, hidden.shared)
    assert np.isnan(result.points_in[2]).all()
    np.testing.assert_allclose(result.points_in[1], gesture.arm.elbow, atol=1e-8)


def test_no_usable_observations(level_pair):
    pixels = np.zeros((4, 2))
    hidden = triangulate(level_pair, pixels, pixels, shared=[False] * 4)
    assert not hidden.valid.any()
    empty = triangulate(level_pair, pixels[:0], pixels[:0])
    assert empty.points_in.shape == (0, 3)

    # Equal pixels for parallel cameras place the point at infinity.
    parallel = triangulate(level_pair, [960, 540], [960, 540])
    assert parallel.status == "Degenerate"
    assert not parallel.valid


def test_invalid_camera_geometry_and_input_shapes(level_pair):
    with pytest.raises(ValueError, match="distinct"):
        triangulate(StereoPair(level_pair.left, level_pair.left), [1, 2], [3, 4])
    with pytest.raises(ValueError, match="same shape"):
        triangulate(level_pair, [[1, 2]], [3, 4])
    with pytest.raises(ValueError, match="ending in 2"):
        triangulate(level_pair, [1, 2, 3], [4, 5, 6])
    with pytest.raises(ValueError, match="boolean"):
        triangulate(level_pair, [[1, 2]], [[3, 4]], shared=[1])
