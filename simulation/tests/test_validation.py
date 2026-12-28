"""Check sample pairing, ideal stereo geometry and replay from the chart."""

import csv
from dataclasses import replace
from unittest.mock import Mock

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseEvent
import numpy as np
import pytest

from anatomy import DEFAULT_LIMITS
from placement import load_camera_settings, place_cameras
from pointing import SIDES, point_at
from pose_view import Selection
from poses import PoseGenerator
from validate_poses import (
    ArmPair,
    Trial,
    all_trials,
    stereo_error,
    validate_poses,
    write_csv,
)
from validation_view import draw_results, replay_sample
from visibility import CameraView, StereoVisibility, VISIBLE, assess_visibility
from zones import load_environment


@pytest.fixture(scope="module")
def example():
    """Use the public rectangular room so the entrance is intentionally absent."""
    generator = PoseGenerator(*load_environment(example=True))
    pair = place_cameras(generator.room, "corner", load_camera_settings(example=True))
    groups = validate_poses(generator, pair, count=3, seed=7)
    return generator, pair, groups


def test_matched_samples(example):
    generator, pair, groups = example
    assert len(all_trials(groups)) == 4 * 3 * 3 * 2
    assert all(scenario != "entering" for scenario, lamp in groups)
    for (scenario, lamp), group in groups.items():
        assert [arms.left.seed for arms in group] == [7, 8, 9]
        for arms in group:
            assert [trial.side for trial in arms] == list(SIDES)
            assert arms.left.seed == arms.right.seed
            assert all(t.scenario == scenario and t.lamp == lamp for t in arms)
            assert arms.select("either").visible == any(t.visible for t in arms)
            assert arms.select("either").reachable == any(t.reachable for t in arms)

    # A single viewer seed must reproduce the same camera pixels even when
    # it appeared in the middle of a longer batch.
    trial = groups["desk", "dresser"][1].right
    pose = generator.generate("desk", seed=8)[0]
    room = generator.room
    gesture = point_at(pose, room.lamps["dresser"], "right", room=room)
    report = assess_visibility(room, pair, gesture)
    assert trial.report.shared == report.shared
    np.testing.assert_allclose(trial.report.left.pixels, report.left.pixels)


def test_stereo_error_uses_only_shared_joints(example):
    generator, pair, groups = example
    report = groups["desk", "dresser"][1].right.report
    pose = generator.generate("desk", seed=8)[0]
    room = generator.room
    points = point_at(pose, room.lamps["dresser"], "right", room=room).arm.points
    assert stereo_error(pair, report, points) < 1e-7

    # Move only the expected wrist. The recovered location must still come
    # from the two images and stop contributing if one camera loses it.
    points[2, 0] += 10
    assert stereo_error(pair, report, points) == pytest.approx(10)
    hidden = replace(report.left, status=(VISIBLE, VISIBLE, "Head", VISIBLE))
    assert stereo_error(pair, replace(report, left=hidden), points) < 1e-7
    blocked = replace(hidden, status=("Torso",) * 4)
    assert stereo_error(pair, replace(report, left=blocked), points) is None


def test_either_and_failure_categories():
    """A warning, a blocked view and an impossible pose have different meanings."""
    view = CameraView(np.zeros((4, 2)), ("Head", VISIBLE, VISIBLE, "Wall"), 20, 10)
    clear = Trial("desk", 2, "standing", "left", StereoVisibility(view, view))
    unreachable = Trial("desk", 2, "standing", "right", None, "Outside shoulder range")
    blocked = replace(view, status=(VISIBLE, "Torso", VISIBLE, VISIBLE))
    outside = replace(view, status=(VISIBLE, VISIBLE, "Out of frame", VISIBLE))
    missed = replace(clear, report=StereoVisibility(blocked, view))

    assert clear.visible and clear.end_on
    assert missed.outcome == "Occluded"
    assert not missed.end_on
    assert (
        replace(clear, report=StereoVisibility(outside, view)).outcome
        == "Outside frame"
    )
    mixed = replace(clear, report=StereoVisibility(outside, blocked))
    assert mixed.outcome == "Outside frame and occluded"
    assert ArmPair(missed, unreachable).select("either") is missed
    assert ArmPair(clear, unreachable).select("either") is clear
    assert replay_sample([clear, unreachable, missed]) is missed


def test_export_preserves_unreachable_samples(example, tmp_path):
    _, _, groups = example
    path = tmp_path / "trials.csv"
    trials = all_trials(groups)
    write_csv(path, trials)
    with path.open(newline="", encoding="utf-8") as output:
        rows = list(csv.DictReader(output))

    assert len(rows) == len(trials)
    skipped = next(row for row in rows if row["outcome"] == "Unreachable")
    assert skipped["reason"]
    assert skipped["left_elbow"] == skipped["right_wrist"] == ""
    visible = next(row for row in rows if row["outcome"] == "Visible")
    assert visible["left_elbow"] == visible["right_wrist"] == VISIBLE
    assert float(visible["max_error_in"]) < 1e-7


def test_click_replays_the_selected_cell(example, monkeypatch):
    generator, pair, groups = example
    viewer = Mock()
    monkeypatch.setattr("validation_view.create_pose_viewer", viewer)
    figure = draw_results(groups, generator, pair, DEFAULT_LIMITS)
    try:
        panel = figure.axes[0]
        assert len(panel.patches) == 4 * 3 * 3
        # The first cell is the left arm pointing at the dresser while standing.
        x, y = panel.patches[0].get_transform().transform((0.5, 0.5))
        event = MouseEvent("button_press_event", figure.canvas, x, y, button=1)
        figure.canvas.callbacks.process(event.name, event)

        trial = replay_sample([arms.left for arms in groups["standing", "dresser"]])
        viewer.assert_called_once_with(
            generator,
            pair,
            Selection("standing", "left", "dresser", trial.seed),
            limits=DEFAULT_LIMITS,
            cameras=trial.reachable,
        )
        viewer.return_value.show.assert_called_once()
    finally:
        plt.close(figure)


@pytest.mark.parametrize("count, seed", [(0, 0), (1, -1)])
def test_invalid_sample_range(example, count, seed):
    generator, pair, _ = example
    with pytest.raises(ValueError, match="positive count"):
        validate_poses(generator, pair, count=count, seed=seed)


def test_mount_preview_uses_the_same_dresser_pair(example):
    """The floor plan and the pointing validator must use identical lens positions."""
    from mount_view import comparison_mounts, create_mount_view
    from placement import DEFAULT_MOUNT
    from matplotlib.backend_bases import KeyEvent

    generator, _, _ = example
    room = generator.room
    settings = load_camera_settings(example=True)
    mounts = comparison_mounts(room, settings)
    assert mounts[0][1] == place_cameras(room, DEFAULT_MOUNT, settings)
    figure = create_mount_view(room, settings)
    try:
        for key in ("2", "f", "c", "1"):
            event = KeyEvent("key_press_event", figure.canvas, key=key)
            figure.canvas.callbacks.process(event.name, event)
        assert any("Dresser corner" in text.get_text() for text in figure.texts)
    finally:
        plt.close(figure)
