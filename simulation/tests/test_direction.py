"""Check ray orientation, angular errors and matched replay from the chart."""

import csv
from unittest.mock import Mock

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backend_bases import KeyEvent, MouseEvent
import numpy as np
import pytest

from direction import angular_error_deg, forearm_ray
from landmark_noise import LandmarkNoise, NOISE_LEVELS_PX
from placement import load_camera_settings
from pose_view import Selection, create_pose_viewer
from poses import PoseGenerator
from reconstruction_errors import (
    dresser_pairs,
    matched_directions,
    matched_landmarks,
    measure,
    write_directions,
)
from reconstruction_view import draw_results, summarize
from validate_poses import all_trials, validate_poses
from zones import load_environment


def test_ray_starts_at_wrist_with_no_shoulder_or_fingertip():
    points = np.full((4, 3), np.nan)
    points[1] = [7, 8, 9]
    points[2] = [10, 8, 13]
    ray = forearm_ray(points)
    assert ray.valid
    np.testing.assert_array_equal(ray.origin_in, points[2])
    np.testing.assert_allclose(ray.direction, [0.6, 0, 0.8])

    # Bending the upper arm must not redirect the ray through the shoulder.
    points[0] = [7, -2, 9]
    np.testing.assert_array_equal(forearm_ray(points).direction, ray.direction)


def test_missing_and_coincident_joints_do_not_create_rays():
    arms = np.zeros((4, 4, 3))
    arms[:, 2, 0] = 1
    arms[0, 1] = np.nan
    arms[1, 2] = np.inf
    arms[2, 1] = arms[2, 2]
    with np.errstate(all="raise"):
        rays = forearm_ray(arms)
    np.testing.assert_array_equal(rays.valid, [False, False, False, True])
    assert np.isnan(rays.origin_in[:3]).all()
    assert np.isnan(rays.direction[:3]).all()
    with pytest.raises(ValueError, match="shape"):
        forearm_ray(np.zeros((2, 3)))


def test_reversed_directions_count_as_180_degrees():
    angles = [0, 0.000001, 45, 90, 135, 180]
    radians = np.radians(angles)
    vectors = np.column_stack([np.cos(radians), np.sin(radians), np.zeros(len(angles))])
    np.testing.assert_allclose(
        angular_error_deg(vectors, [1, 0, 0]), angles, atol=1e-12
    )


@pytest.fixture(scope="module")
def study():
    generator = PoseGenerator(*load_environment(example=True))
    results = []
    for pair in dresser_pairs(generator.room, load_camera_settings(example=True)):
        groups = validate_poses(generator, pair, count=2, seed=500)
        results.append(measure(pair, all_trials(groups), noise_seed=17))
    return generator, results, matched_landmarks(*results)


def test_directions_require_both_joints_in_each_setup(study):
    _, results, matched = study
    keep = matched_directions(results, matched)
    np.testing.assert_array_equal(keep, matched[..., 1] & matched[..., 2])
    assert keep.any() and not keep.all()
    for run in results:
        assert np.nanmax(run.error_deg[0]) < 1e-7
        assert np.isnan(run.error_deg[~run.rays.valid]).all()

        # Compare to the known lamp only after reconstructing the ray.
        row = np.flatnonzero(keep[2])[0]
        trial = run.trials[row]
        target = study[0].room.lamps[trial.lamp]
        expected = np.subtract(target, trial.arm.wrist)
        expected /= np.linalg.norm(expected)
        actual = run.rays.direction[2, row]
        angle = np.degrees(np.arccos(np.clip(actual @ expected, -1, 1)))
        assert run.error_deg[2, row] == pytest.approx(angle)
        np.testing.assert_allclose(np.linalg.norm(actual), 1)


def test_csv_keeps_unavailable_attempts(study, tmp_path):
    _, results, matched = study
    path = tmp_path / "directions.csv"
    write_directions(path, results, matched)
    with path.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == len(results) * len(NOISE_LEVELS_PX) * len(results[0].trials)
    assert (
        sum(r["matched"] == "True" for r in rows)
        == 2 * matched_directions(results, matched).sum()
    )
    for row in rows:
        if row["usable"] == "False":
            assert row["direction_x"] == row["error_deg"] == row["wrist_z_in"] == ""
            assert row["matched"] == "False"
        else:
            assert 0 <= float(row["error_deg"]) <= 180


def test_direction_chart_and_room_replay(study, monkeypatch):
    generator, results, matched = study
    run = results[1]
    keep = matched_directions(results, matched)
    values, examples = summarize(run, keep, 95, direction=True)
    assert values[0, 2] == pytest.approx(np.percentile(run.error_deg[2, keep[2]], 95))
    assert np.isnan(values[-1]).all()
    trial, _, error = examples[0, 2]
    selection = Selection(trial.scenario, trial.side, trial.lamp, trial.seed)
    viewer = Mock()
    monkeypatch.setattr("reconstruction_view.create_pose_viewer", viewer)
    figure = draw_results(results, matched, generator)
    try:
        canvas = figure.canvas
        for key in ("d", "e"):
            canvas.callbacks.process(
                "key_press_event", KeyEvent("key_press_event", canvas, key=key)
            )
        assert any(
            "95th percentile pointing error" in t.get_text() for t in figure.texts
        )
        x, y = figure.axes[1].transData.transform((2, 0))
        event = MouseEvent("button_press_event", canvas, x, y, button=1)
        canvas.callbacks.process(event.name, event)
        viewer.assert_called_once_with(
            generator, run.pair, selection, cameras=False, noise=LandmarkNoise(5, 17)
        )
    finally:
        plt.close(figure)

    figure = create_pose_viewer(
        generator, run.pair, selection, noise=LandmarkNoise(5, 17)
    )
    try:
        assert any(
            f"Direction error {error:.1f}°" in t.get_text() for t in figure.texts
        )
        scene = figure.axes[1]
        ray = next(line for line in scene.lines if line.get_label() == "Estimated ray")
        start, end = np.array(ray.get_data_3d()).T
        row = next(i for i, t in enumerate(run.trials) if t is trial)
        np.testing.assert_allclose(start, run.rays.origin_in[2, row])
        np.testing.assert_allclose(
            (end - start) / np.linalg.norm(end - start), run.rays.direction[2, row]
        )
        event = KeyEvent("key_press_event", figure.canvas, key=" ")
        figure.canvas.callbacks.process(event.name, event)
        assert not any(line.get_label() == "Estimated ray" for line in scene.lines)
    finally:
        plt.close(figure)
