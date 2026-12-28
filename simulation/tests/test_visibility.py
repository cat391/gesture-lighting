"""Verify sightlines and projected lengths with controlled camera geometry."""

from dataclasses import replace

import numpy as np
import pytest

from camera import Camera
from kinematics import RESTING_ARM
from occlusion import Obstacles, build_obstacles, chair_surfaces, intersection_fractions
from placement import StereoPair, load_camera_settings, place_cameras
from pointing import point_at
from poses import Pose, PoseGenerator
from room import Box, build_room
from skeleton import Arm, BodyMeasurements
from visibility import VISIBLE, assess_visibility, camera_view
from zones import load_environment


def plane(y):
    """One triangular screen across the positive Y axis."""
    return [[-25, y, -25], [25, y, -25], [0, y, 25]]


def screens(*depths):
    """Create test blockers whose names identify distance from the lens."""
    return Obstacles(
        np.array([plane(y) for y in depths]),
        np.array([str(y) for y in depths]),
        np.full(len(depths), -2),
    )


def test_finite_segments_and_nearest_hit():
    """Ignore objects behind the point and behind or touching the lens."""
    mesh = screens(15, 10, -5, 0, 5)
    lens = (0, 0, 0)
    points = [[0, 5, 0], [0, 10, 0], [0, 20, 0], [0, 0, 10]]
    assert mesh.blockers(lens, points) == (None, "5", "5", None)
    # Winding order cannot change visibility and parallel rays must not divide by zero.
    with np.errstate(all="raise"):
        hits = intersection_fractions(lens, points, mesh.triangles[:, ::-1])
    assert hits[2, 4] == pytest.approx(0.25)
    assert np.isinf(hits[3]).all()


def test_framing_before_blockers():
    """The camera's image boundary rules also apply to partially visible arms."""
    camera = Camera((0, 0, 0), (0, 1, 0))
    arm = Arm((-40, 40, 0), (0, 40, 0), (40, 40, 0), (0, -2, 0))
    view = camera_view(camera, arm, screens(20))
    assert view.status == (VISIBLE, "20", "Out of frame", "Behind camera")
    assert view.forearm_px is None and view.angle_deg is None
    assert not view.foreshortened


def test_foreshortening_is_independent_of_visibility():
    """Equal elbow-to-wrist lengths can project to zero or 120 pixels."""
    camera = Camera((0, 0, 0), (0, 1, 0))
    clear = screens(150)
    sideways = Arm((-15, 80, 0), (-5, 80, 0), (5, 80, 0), (15, 80, 0))
    end_on = Arm((0, 65, 0), (0, 75, 0), (0, 85, 0), (0, 95, 0))

    broadside = camera_view(camera, sideways, clear)
    compressed = camera_view(camera, end_on, clear)
    assert broadside.status == compressed.status == (VISIBLE,) * 4
    assert broadside.forearm_px == pytest.approx(120)
    assert broadside.angle_deg == pytest.approx(90)
    assert not broadside.foreshortened
    assert compressed.forearm_px == pytest.approx(0)
    assert compressed.angle_deg == pytest.approx(0)
    assert compressed.foreshortened


@pytest.fixture
def scene():
    """Use an open room and a level left arm facing the desk wall."""
    room, config, _ = load_environment(True)
    body = BodyMeasurements.from_config(config)
    pose = Pose("standing", body, (80, 70, 50), 0, 0, RESTING_ARM)
    shoulder = pose.skeleton().left.shoulder
    gesture = point_at(pose, np.add(shoulder, [0, -60, 0]), "left")
    return replace(room, furniture={}), gesture


def test_one_lens_blocked_by_furniture(scene):
    """Only the left lens has a shelf directly between it and the wrist."""
    room, gesture = scene
    x, y, z = gesture.arm.wrist
    left = Camera((x + 50, y, z), gesture.arm.wrist)
    right = Camera((x + 50, y + 20, z), gesture.arm.wrist)
    shelf = Box((x + 23, y - 1, z - 1), (4, 2, 2))
    room.furniture["shelf"] = shelf

    report = assess_visibility(room, StereoPair(left, right), gesture)
    assert report.left.status == (VISIBLE, VISIBLE, "Shelf", VISIBLE)
    assert report.right.status == (VISIBLE,) * 4
    assert report.shared == (True, True, False, True)
    assert not report.forearm_visible
    assert "wrist" in report.summary


def test_body_surfaces_and_active_arm(scene):
    """Trace from opposite sides of the person to isolate the modeled blockers."""
    room, gesture = scene
    obstacles = build_obstacles(room, gesture)
    # Cast across the chest and above the shoulders. The end of each
    # sightline is beyond the body, with no other arm on the near side.
    assert obstacles.blockers((80, 10, 45), [[80, 90, 45]]) == ("Torso",)
    assert obstacles.blockers((80, 10, 58), [[80, 90, 58]]) == ("Head",)
    assert obstacles.blockers((80, 10, 52), [[80, 90, 52]]) == ("Neck",)

    # A view directly along the arm hides the wrist behind the upper arm.
    x, y, z = gesture.arm.shoulder
    states = obstacles.blockers((x, y + 40, z), gesture.arm.points)
    assert states[:2] == (None, None)
    assert states[2:] == ("Upper arm", "Upper arm")


def test_chair_has_open_space_and_turning_backrest(scene):
    """Avoid treating the volume directly above the chair seat as solid."""
    room, gesture = scene
    room.furniture["desk_chair"] = Box((20, 20, 0), (24, 24, 40))
    pose = replace(gesture.pose, scenario="desk")
    mesh = build_obstacles(room, replace(gesture, pose=pose))
    assert mesh.blockers((32, 32, 60), [[32, 32, 25], [32, 32, 5]]) == (
        None,
        "Chair seat",
    )
    assert mesh.blockers((32, 60, 35), [[32, 32, 35]]) == ("Chair back",)
    _, _, back = chair_surfaces(room, replace(pose, yaw_deg=90))
    assert np.ptp(back[:, 0]) == pytest.approx(0, abs=1e-10)


def test_wall_across_an_entrance_recess(scene):
    """A point inside a concave room may have a wall between it and the lens."""
    room, gesture = scene
    room.floor = np.array(
        [
            [0, 0, 0],
            [100, 0, 0],
            [100, 90, 0],
            [140, 90, 0],
            [140, 120, 0],
            [125, 140, 0],
            [0, 140, 0],
        ],
        dtype=float,
    )
    mesh = build_obstacles(room, gesture)
    assert mesh.blockers((98, 5, 85), [[125, 105, 55]]) == ("Wall",)


def test_real_scenarios_use_the_final_pose(measurements):
    """Project the adjusted arm, including the two reported sample numbers."""
    room = build_room(measurements["room"])
    _, _, settings = load_environment(True)
    generator = PoseGenerator(room, measurements["body"], settings)
    pair = place_cameras(room, "corner", load_camera_settings(example=True))
    for scenario, seed, side, lamp in [
        ("standing", 87, "left", "bedside"),
        ("desk", 75, "right", "standing"),
    ]:
        start = generator.generate(scenario, seed=seed)[0]
        gesture = point_at(start, room.lamps[lamp], side, room=room)
        result = assess_visibility(room, pair, gesture)
        for camera, view in [(pair.left, result.left), (pair.right, result.right)]:
            projected = camera.project(gesture.arm.points)
            np.testing.assert_allclose(view.pixels, projected.pixels)
            assert len(view.status) == 4
            if projected.in_frame[1:3].all():
                assert view.forearm_px == pytest.approx(
                    np.linalg.norm(projected.pixels[2] - projected.pixels[1])
                )
