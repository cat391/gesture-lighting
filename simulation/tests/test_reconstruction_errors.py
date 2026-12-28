"""Check physical distances, matched samples and replay from the noise study."""

import csv
from dataclasses import replace
from unittest.mock import Mock

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backend_bases import KeyEvent, MouseEvent
import numpy as np
import pytest

from landmark_noise import LandmarkNoise, NOISE_LEVELS_PX
from placement import load_camera_settings
from pose_view import Selection
from poses import PoseGenerator
from reconstruction_errors import dresser_pairs, matched_landmarks, measure, write_csv
from reconstruction_view import draw_results, summarize
from validate_poses import all_trials, validate_poses
from visibility import LANDMARKS
from zones import load_environment


@pytest.fixture(scope="module")
def study():
    """Use two samples per posture in the public room with no entrance."""
    generator = PoseGenerator(*load_environment(example=True))
    pairs = dresser_pairs(generator.room, load_camera_settings(example=True))
    results = []
    for pair in pairs:
        trials = all_trials(validate_poses(generator, pair, count=2, seed=500))
        results.append(measure(pair, trials, noise_seed=17))
    return generator, results, matched_landmarks(*results)


def test_matched_spacing_geometry(study):
    generator, results, _ = study
    first, second = [run.pair for run in results]
    assert first.baseline == pytest.approx(12)
    assert second.baseline == pytest.approx(18)
    for pair in (first, second):
        midpoint = np.mean([pair.left.position, pair.right.position], axis=0)
        np.testing.assert_allclose(midpoint, [10, 10, 90])
        np.testing.assert_allclose(pair.left.rotation, first.left.rotation)
        np.testing.assert_allclose(pair.right.rotation, first.right.rotation)

    settings = load_camera_settings(example=True)
    with pytest.raises(ValueError, match="above the dresser"):
        dresser_pairs(generator.room, settings, height=0)
    assert settings == load_camera_settings(example=True)


def test_noiseless_round_trip_and_replay(study):
    _, results, matched = study
    for run in results:
        assert run.error_in.shape == (5, 48, 4)
        assert np.max(run.error_in[0][run.valid[0]]) < 1e-7
        assert np.isnan(run.error_in[~run.valid]).all()
        assert np.isnan(run.depth_error_in[~run.valid]).all()
        assert (run.depth_error_in[run.valid] <= run.error_in[run.valid] + 1e-12).all()

        # Solve one actual camera-viewer sample independently of the batch.
        level = NOISE_LEVELS_PX.index(5)
        row, joint = np.argwhere(matched[level])[0]
        trial = run.trials[row]
        detected = LandmarkNoise(5, 17).observe(
            trial.report,
            scenario=trial.scenario,
            sample=trial.seed,
            side=trial.side,
            lamp=trial.lamp,
        )
        estimate = detected.reconstruct(run.pair).points_in[joint]
        truth = trial.arm.points[joint]
        assert run.error_in[level, row, joint] == pytest.approx(
            np.linalg.norm(estimate - truth)
        )
        camera = run.pair.left
        difference = camera.project(estimate).depth_in - camera.project(truth).depth_in
        assert run.depth_error_in[level, row, joint] == pytest.approx(abs(difference))


def test_matched_mask_excludes_losses_and_rejects_different_trials(study):
    _, (first, second), matched = study
    status = second.status.copy()
    row, joint = np.argwhere(matched[0])[0]
    status[0, row, joint] = "Missing"
    reduced = matched_landmarks(first, replace(second, status=status))
    assert not reduced[0, row, joint]
    assert reduced.sum() == matched.sum() - 1
    with pytest.raises(ValueError, match="same attempts"):
        matched_landmarks(first, replace(second, trials=second.trials[::-1]))
    with pytest.raises(ValueError, match="noise seed"):
        matched_landmarks(first, replace(second, noise_seed=99))


def test_missing_and_unreachable_are_blank_in_csv(study, tmp_path):
    _, results, _ = study
    runs = []
    for run in results:
        trial = next(t for t in run.trials if t.visible)
        report = trial.report
        hidden = replace(report.left, status=("Torso",) * 4)
        occluded = replace(trial, report=replace(report, left=hidden))
        unreachable = replace(trial, report=None, arm=None)
        runs.append(measure(run.pair, [occluded, unreachable]))
    matched = matched_landmarks(*runs)
    assert not matched.any()
    values, examples = summarize(runs[0], matched, 50)
    assert np.isnan(values).all() and not examples

    path = tmp_path / "errors.csv"
    write_csv(path, runs, matched)
    with path.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2 * 2 * len(NOISE_LEVELS_PX) * len(LANDMARKS)
    assert {row["status"] for row in rows} == {"Missing", "Unreachable"}
    assert all(row["error_in"] == row["depth_error_in"] == "" for row in rows)


def test_chart_percentile_and_click_replay(study, monkeypatch):
    generator, results, matched = study
    run = results[1]
    values, examples = summarize(run, matched, 95)
    assert values[0, 2] == pytest.approx(np.percentile(run.error_in[2][matched[2]], 95))
    assert np.isnan(values[-1]).all()  # No entrance in the example room.
    viewer = Mock()
    monkeypatch.setattr("reconstruction_view.create_pose_viewer", viewer)
    figure = draw_results(results, matched, generator)
    try:
        canvas = figure.canvas
        canvas.callbacks.process(
            "key_press_event", KeyEvent("key_press_event", canvas, key="e")
        )
        assert any("95th percentile" in label.get_text() for label in figure.texts)
        x, y = figure.axes[1].transData.transform((2, 0))
        event = MouseEvent("button_press_event", canvas, x, y, button=1)
        canvas.callbacks.process(event.name, event)
        trial, _, _ = examples[0, 2]
        selection = Selection(trial.scenario, trial.side, trial.lamp, trial.seed)
        viewer.assert_called_once_with(
            generator, run.pair, selection, cameras=True, noise=LandmarkNoise(5, 17)
        )
    finally:
        plt.close(figure)
