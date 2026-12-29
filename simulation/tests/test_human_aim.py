"""Verify that aim errors move a legal arm before the cameras measure it."""

import csv
from dataclasses import replace
from unittest.mock import Mock

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backend_bases import KeyEvent, MouseEvent
import numpy as np
import pytest

from aim_study import matched_errors, run_study, write_csv
from aim_view import draw_results
from anatomy import DEFAULT_LIMITS
from direction import angular_error_deg
from human_aim import AIM_LEVELS_DEG, AimVariation, closest_aim_point, miss_distance
from placement import load_camera_settings
from pointing import UnreachableTarget, point_at
from pose_view import Selection, create_pose_viewer
from poses import PoseGenerator
from reconstruction_errors import dresser_pairs
from zones import load_environment


@pytest.fixture(scope="module")
def generator():
    return PoseGenerator(*load_environment(example=True))


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize(
    "scenario, lamp, sample, bent",
    [
        ("desk", "dresser", 500, False),
        ("lying", "bedside", 502, True),
    ],
)
def test_exact_offset_preserves_body_and_arm_lengths(
    generator, side, scenario, lamp, sample, bent
):
    room = generator.room
    pose = generator.generate(scenario, seed=sample)[0]
    ideal = point_at(pose, room.lamps[lamp], side, room=room)
    assert bool(ideal.angles.elbow_deg) == bent
    pivot = ideal.arm.elbow if bent else ideal.arm.shoulder
    distance = np.linalg.norm(np.subtract(ideal.target, pivot))
    for angle in AIM_LEVELS_DEG:
        varied = AimVariation(angle).apply(ideal, sample=sample, lamp=lamp, room=room)
        if angle == 0:
            assert varied is ideal
        assert varied.pose == ideal.pose
        assert varied.target == ideal.target
        assert varied.resting_arm == ideal.resting_arm
        assert varied.arm.shoulder == ideal.arm.shoulder
        if bent:
            np.testing.assert_allclose(varied.arm.elbow, ideal.arm.elbow)
        else:
            assert varied.angles.elbow_deg == 0
        np.testing.assert_allclose(
            varied.arm.segment_lengths, ideal.arm.segment_lengths
        )
        assert angular_error_deg(ideal.direction, varied.direction) == pytest.approx(
            angle, abs=1e-9
        )
        # The miss is the short leg of the right triangle at the pivot.
        expected = distance * np.sin(np.radians(angle))
        assert miss_distance(varied) == pytest.approx(expected, abs=1e-9)


def test_bearing_is_seeded_and_shared_across_levels(generator):
    room = generator.room
    pose = generator.generate("desk", seed=500)[0]
    ideal = point_at(pose, room.lamps["dresser"], "right", room=room)

    def aimed(angle, seed):
        return AimVariation(angle, seed).apply(
            ideal, sample=500, lamp="dresser", room=room
        )

    small = aimed(3, 20)
    large = aimed(10, 20)
    assert angular_error_deg(small.direction, large.direction) == pytest.approx(7)
    assert small == aimed(3, 20)
    assert small != aimed(3, 21)


def test_no_silent_fallback_for_blocked_reaches(generator, monkeypatch):
    room = generator.room
    pose = generator.generate("desk", seed=500)[0]
    ideal = point_at(pose, room.lamps["dresser"], "right", room=room)
    fixed = replace(DEFAULT_LIMITS, cross_body=0, outward=0, elevation=0)
    variation = AimVariation(5)
    with pytest.raises(UnreachableTarget, match="shoulder"):
        variation.apply(ideal, sample=500, lamp="dresser", room=room, limits=fixed)

    monkeypatch.setattr("human_aim.obstruction", lambda *args: "Arm intersects bed")
    with pytest.raises(UnreachableTarget, match="intersects bed"):
        variation.apply(ideal, sample=500, lamp="dresser", room=room)


def test_miss_uses_forward_ray_only(generator):
    room = generator.room
    pose = generator.generate("desk", seed=500)[0]
    ideal = point_at(pose, room.lamps["dresser"], "left", room=room)
    behind = replace(ideal, target=ideal.arm.elbow)
    np.testing.assert_allclose(closest_aim_point(behind), ideal.arm.wrist)
    assert miss_distance(behind) == pytest.approx(pose.body.forearm_length)


@pytest.mark.parametrize(
    "angle, seed", [(-1, 0), (np.inf, 0), (np.nan, 1), (181, 0), (5, -1)]
)
def test_invalid_settings(angle, seed):
    with pytest.raises(ValueError):
        AimVariation(angle, seed)


def test_only_matched_misses_enter_percentiles(generator, tmp_path):
    attempts = run_study(generator, count=2, aim_seed=8)
    assert len(attempts) == 48
    legal = [t.misses for t in attempts if t.matched]
    assert 0 < len(legal) < len(attempts)
    np.testing.assert_allclose(
        matched_errors(attempts, 95), np.percentile(legal, 95, axis=0)
    )
    assert np.isnan(matched_errors([], 50)).all()
    path = tmp_path / "aim.csv"
    write_csv(path, attempts, 8)
    with path.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == len(attempts) * len(AIM_LEVELS_DEG)
    assert all(bool(r["reason"]) == (r["miss_in"] == "") for r in rows)
    assert all(r["aim_seed"] == "8" for r in rows)


def test_chart_replays_physical_miss_and_zero_restores_aim(generator, monkeypatch):
    attempts = run_study(generator, count=1)
    pair = dresser_pairs(generator.room, load_camera_settings(example=True))[1]
    viewer = Mock()
    monkeypatch.setattr("aim_view.create_pose_viewer", viewer)
    figure = draw_results(attempts, generator, 0, pair)
    try:
        canvas = figure.canvas
        canvas.callbacks.process(
            "key_press_event", KeyEvent("key_press_event", canvas, key="e")
        )
        assert any("95th percentile" in t.get_text() for t in figure.texts)
        x, y = figure.axes[0].transData.transform((3, 0))
        event = MouseEvent("button_press_event", canvas, x, y, button=1)
        canvas.callbacks.process(event.name, event)
        expected = matched_errors(attempts, 95)[3]
        trial = min(
            (t for t in attempts if t.matched),
            key=lambda t: abs(t.misses[3] - expected),
        )
        selection = Selection(trial.scenario, trial.side, trial.lamp, trial.sample)
        viewer.assert_called_once_with(generator, pair, selection, aim=AimVariation(5))
    finally:
        plt.close(figure)

    figure = create_pose_viewer(generator, pair, selection, aim=AimVariation(5))
    try:
        scene = figure.axes[1]
        gap = next(line for line in scene.lines if line.get_label() == "Aim miss")
        closest, target = np.array(gap.get_data_3d()).T
        np.testing.assert_allclose(target, generator.room.lamps[trial.lamp])
        assert np.linalg.norm(closest - target) == pytest.approx(trial.misses[3])
        for _ in range(3):
            event = KeyEvent("key_press_event", figure.canvas, key="j")
            figure.canvas.callbacks.process(event.name, event)
        assert not any(line.get_label() == "Aim miss" for line in scene.lines)
        ideal = next(line for line in scene.lines if line.get_label() == "Pointing ray")
        np.testing.assert_allclose(np.array(ideal.get_data_3d())[:, -1], target)
    finally:
        plt.close(figure)
