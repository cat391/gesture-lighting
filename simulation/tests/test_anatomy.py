"""Regression checks for bounded turns, body proportions and unreachable lamps."""

from dataclasses import replace

import numpy as np
import pytest

from anatomy import DEFAULT_LIMITS, MovementLimits, Torso
from kinematics import RESTING_ARM
from pointing import UnreachableTarget, ideal_point_at, point_at
from poses import Pose, PoseGenerator, SCENARIOS
from room import Box, build_room
from skeleton import BodyMeasurements
from zones import load_environment


@pytest.fixture
def generator(measurements):
    """Use the available bedroom and its own body measurements."""
    _, _, experiment = load_environment(example=True)
    return PoseGenerator(
        build_room(measurements["room"]), measurements["body"], experiment
    )


def test_torso_uses_measured_circumference(generator):
    """Measure the drawn middle ring after turning and reclining the body."""
    pose = generator.generate("lying")[0]
    body = replace(pose.body, mid_torso_circumference=36)
    pose = replace(pose, body=body, twist_deg=12)
    torso = Torso.from_body(body)
    chest, middle = torso.surface(pose)
    circumference = np.linalg.norm(np.diff(middle, axis=0), axis=1).sum()
    assert circumference == pytest.approx(36, abs=0.05)
    assert torso.middle_radius > torso.depth_radius

    # The displayed surface and the arm clearance check share the same axes.
    delta = chest - middle
    assert np.allclose(delta @ pose.axes[2], torso.length)
    center = np.array(pose.shoulder_center) - torso.length * pose.axes[2]
    assert torso.intersects_arm(pose, np.array([center + pose.axes[2] * 0.1]))
    assert not torso.intersects_arm(
        pose, np.array([center + 2 * torso.depth_radius * pose.axes[0]])
    )


def test_circumference_is_optional_and_positive(measurements):
    """Existing local body files must keep working without the new field."""
    config = measurements["body"].copy()
    config.pop("mid_torso_circumference", None)
    body = BodyMeasurements.from_config(config)
    assert body.mid_torso_circumference is None
    assert Torso.from_body(body).depth_radius > 0
    with pytest.raises(ValueError, match="mid_torso_circumference"):
        replace(body, mid_torso_circumference=-1)


def test_desk_turn_requires_a_swivel(generator):
    """A right-arm reach behind the left shoulder needs more than a twist."""
    start = generator.generate("desk", seed=75)[0]
    # Use the same relative direction even if the room layout changes.
    forward, left, up = start.axes
    target = start.shoulder_center - 86 * forward + 50 * left + 15 * up
    assert ideal_point_at(start, target, "right").angles.outward_deg < -120

    fixed = replace(DEFAULT_LIMITS, chair_swivel=0)
    with pytest.raises(UnreachableTarget, match="shoulder"):
        point_at(start, target, "right", limits=fixed)

    reach = point_at(start, target, "right")
    assert 0 < reach.pivot_deg <= DEFAULT_LIMITS.chair_swivel
    assert 0 < reach.pose.twist_deg <= DEFAULT_LIMITS.seated_twist
    assert reach.skeleton.left == reach.pose.skeleton().left
    assert reach.skeleton.left.shoulder != start.skeleton().left.shoulder
    assert not reach.warnings


def test_standing_pivots_in_place(generator):
    """A lamp almost directly behind the person requires a whole-body turn."""
    start = generator.generate("standing", seed=87)[0]
    forward, left, _ = start.axes
    target = start.shoulder_center - 60 * forward + 20 * left
    reach = point_at(start, target, "left")
    assert 90 < reach.pivot_deg <= 180
    assert reach.pose.twist_deg == 0
    assert start.shoulder_center == reach.pose.shoulder_center
    assert reach.direction @ reach.pose.axes[0] > 0.9


def test_reclining_rolls_around_spine(generator):
    """Reaching to the side in bed must leave the head-to-foot direction fixed."""
    start = generator.generate("lying", seed=4)[0]
    forward, left, up = start.axes
    target = start.shoulder_center + 40 * forward + 60 * left
    reach = point_at(start, target, "left")
    assert reach.pivot_deg == 0
    assert 0 < reach.pose.twist_deg <= DEFAULT_LIMITS.lying_roll
    np.testing.assert_allclose(reach.pose.axes[2], up)
    assert reach.pose.axes[0] @ left > 0

    with pytest.raises(UnreachableTarget):
        point_at(start, start.shoulder_center - 60 * forward, "left")


def test_no_straight_reach_through_obstacle(generator):
    """An obstruction between joints still blocks a reach."""
    body = generator.body
    pose = Pose("entering", body, (75, 70, 55), 0, 0, RESTING_ARM)
    target = np.add(pose.skeleton().left.shoulder, [0, -50, 0])
    box = Box((target[0] - 2, 65, 53), (4, 1, 4))
    room = replace(generator.room, furniture={"shelf": box})
    with pytest.raises(UnreachableTarget, match="shelf"):
        point_at(
            pose, target, "left", room=room, limits=MovementLimits(entering_twist=0)
        )


def test_screenshot_samples_and_lamps(generator):
    """Every accepted reach must align exactly and stay within the modeled limits."""
    limits = DEFAULT_LIMITS
    attempts = 0
    for scenario, zone_name in SCENARIOS.items():
        if not len(generator.zones[zone_name].points):
            continue
        for seed in (75, 87):
            start = generator.generate(scenario, seed=seed)[0]
            for lamp, target in generator.room.lamps.items():
                for side in ("left", "right"):
                    try:
                        reach = point_at(start, target, side, room=generator.room)
                    except UnreachableTarget:
                        continue
                    attempts += 1
                    assert (
                        -limits.cross_body <= reach.angles.outward_deg <= limits.outward
                    )
                    assert abs(reach.angles.elevation_deg) <= limits.elevation
                    assert not reach.warnings
                    if scenario not in ("standing", "desk"):
                        assert reach.pivot_deg == 0
                    tip = np.array(reach.arm.index_tip)
                    np.testing.assert_allclose(
                        tip + reach.beyond_tip_in * reach.direction, target
                    )
    assert attempts > 0


@pytest.mark.parametrize(
    "scenario,seed,side,lamp",
    [
        ("desk", 75, "right", "standing"),
        ("standing", 87, "left", "bedside"),
    ],
)
def test_rear_lamp_replays(generator, scenario, seed, side, lamp):
    """Replay the reported lamp requests from the measured and example rooms."""
    start = generator.generate(scenario, seed=seed)[0]
    target = generator.room.lamps[lamp]
    original = ideal_point_at(start, target, side)
    reach = point_at(start, target, side, room=generator.room)
    if "behind torso" in original.warnings:
        assert abs(reach.pivot_deg) > 0
    assert not reach.warnings
    assert reach.direction @ reach.pose.axes[0] > 0
    assert reach.pose.shoulder_center == start.shoulder_center
    np.testing.assert_allclose(reach.arm.segment_lengths, original.arm.segment_lengths)


def test_invalid_swivel_limit():
    """A negative swivel limit cannot describe a chair."""
    with pytest.raises(ValueError, match="chair_swivel"):
        MovementLimits(chair_swivel=-1)
