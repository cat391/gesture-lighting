"""Check the separation between real and assumed stereo geometry."""

import csv
from unittest.mock import Mock

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backend_bases import KeyEvent, MouseEvent
import numpy as np
import pytest

from calibration import OFFSETS, Offset, common_samples, report, statistics, sweep
from calibration_view import draw_results, replay_sample
from landmark_noise import LandmarkNoise, Observations
from placement import load_camera_settings
from pose_view import Selection, create_pose_viewer
from poses import PoseGenerator
from reconstruction_errors import dresser_pairs, measure
from validate_poses import all_trials, validate_poses
from zones import load_environment


@pytest.fixture(scope="module")
def experiment():
    generator = PoseGenerator(*load_environment(example=True))
    studies = []
    for pair in dresser_pairs(generator.room, load_camera_settings(example=True)):
        groups = validate_poses(generator, pair, count=2, seed=500)
        studies.append(sweep(pair, all_trials(groups), LandmarkNoise()))
    return generator, studies, common_samples(studies)


def test_calibration_does_not_move_the_real_cameras(experiment):
    _, studies, _ = experiment
    pair = studies[0][0].pair
    wider = Offset("Lens spacing", 0.25).apply(pair)
    assert pair.baseline == pytest.approx(12)
    assert wider.baseline == pytest.approx(12.25)
    np.testing.assert_allclose(
        np.mean([wider.left.position, wider.right.position], axis=0), [10, 10, 90]
    )
    longer = Offset("Focal length", 1).apply(pair)
    for original, shifted, zoomed in zip(
        (pair.left, pair.right), (wider.left, wider.right), (longer.left, longer.right)
    ):
        np.testing.assert_allclose(shifted.rotation, original.rotation)
        assert zoomed.position == original.position
        assert zoomed.focal_length_px == pytest.approx(original.focal_length_px * 1.01)


@pytest.mark.parametrize("name, axis", [("Right yaw", 0), ("Right pitch", 1)])
def test_right_lens_rotates_in_its_own_frame(experiment, name, axis):
    _, studies, _ = experiment
    pair = studies[1][0].pair
    rotated = Offset(name, 0.5).apply(pair)
    assert rotated.left is pair.left
    assert rotated.right.position == pair.right.position
    expected = np.zeros(3)
    expected[axis] = np.sin(np.radians(0.5))
    expected[2] = np.cos(np.radians(0.5))
    np.testing.assert_allclose(
        pair.right.rotation @ rotated.right.rotation[2], expected, atol=1e-12
    )


@pytest.mark.parametrize(
    "setting, amount",
    [("Lens spacing", -15), ("Focal length", -100), ("Bar height", np.nan)],
)
def test_impossible_calibration(experiment, setting, amount):
    _, studies, _ = experiment
    with pytest.raises(ValueError):
        Offset(setting, amount).apply(studies[0][0].pair)


def test_known_scale_and_translation_errors(experiment):
    _, studies, (joints, rays) = experiment
    assert joints.any() and rays.any()
    for runs in studies:
        reference = runs[0]
        assert np.max(reference.error_in[0][joints]) < 1e-7
        assert np.max(reference.error_deg[0][rays]) < 1e-7

        # Translating the camera bar moves all recovered joints together.
        high = runs[OFFSETS.index(Offset("Bar height", 1))]
        np.testing.assert_allclose(high.error_in[0][joints], 1, atol=1e-8)
        np.testing.assert_allclose(high.error_deg[0][rays], 0, atol=1e-8)
        np.testing.assert_allclose(
            high.rays.origin_in[0][rays], reference.rays.origin_in[0][rays] + [0, 0, 1]
        )

        # With parallel lenses, baseline bias scales about the bar midpoint.
        wide = runs[OFFSETS.index(Offset("Lens spacing", 0.25))]
        scale = 1 + 0.25 / reference.pair.baseline
        center = np.array([10, 10, 90])
        expected = center + (reference.rays.origin_in[0][rays] - center) * scale
        np.testing.assert_allclose(wide.rays.origin_in[0][rays], expected, atol=1e-8)
        np.testing.assert_allclose(wide.error_deg[0][rays], 0, atol=1e-8)


def test_detector_noise_is_reused_across_offsets(experiment, monkeypatch):
    _, studies, _ = experiment
    original = studies[0][0]
    # With noisy views the rays can be skew. Inspect the inputs directly
    # instead of assuming the fitted points translate exactly in that case.
    reconstruct = Observations.reconstruct
    images = []

    def capture(pixels, pair):
        images.append((pixels.left.copy(), pixels.right.copy()))
        return reconstruct(pixels, pair)

    monkeypatch.setattr(Observations, "reconstruct", capture)
    runs = sweep(original.pair, original.trials, LandmarkNoise(5, 42))
    assert len(images) == len(OFFSETS)
    for left, right in images[1:]:
        np.testing.assert_array_equal(left, images[0][0])
        np.testing.assert_array_equal(right, images[0][1])

    prior = measure(original.pair, original.trials, noise_seed=42)
    np.testing.assert_array_equal(runs[0].error_in[0], prior.error_in[2])


def test_summary_includes_counts_and_empty_groups(experiment, tmp_path):
    _, studies, samples = experiment
    path = tmp_path / "calibration.csv"
    report(studies, samples, LandmarkNoise(), path)
    with path.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2 * len(OFFSETS)
    assert {int(row["matched_rays"]) for row in rows} == {samples[1].sum()}
    assert {int(row["matched_joints"]) for row in rows} == {samples[0].sum()}
    assert int(rows[0]["matched_rays"]) < int(rows[0]["attempts"])
    empty = tuple(np.zeros_like(mask) for mask in samples)
    assert np.isnan(statistics(studies[0][0], empty, 95)).all()


def test_replay_can_switch_calibration_without_changing_pixels(experiment, monkeypatch):
    generator, studies, samples = experiment
    offset = Offset("Right yaw", 0.5)
    row = OFFSETS.index(offset)
    run = studies[1][row]
    value = statistics(run, samples, 95)[2]
    trial, _, error = replay_sample(run, samples, 2, value)
    selection = Selection(trial.scenario, trial.side, trial.lamp, trial.seed)
    viewer = Mock()
    monkeypatch.setattr("calibration_view.create_pose_viewer", viewer)
    figure = draw_results(studies, samples, LandmarkNoise(), generator)
    try:
        canvas = figure.canvas
        canvas.callbacks.process(
            "key_press_event", KeyEvent("key_press_event", canvas, key="e")
        )
        x, y = figure.axes[1].transData.transform((2, row))
        event = MouseEvent("button_press_event", canvas, x, y, button=1)
        canvas.callbacks.process(event.name, event)
        viewer.assert_called_once_with(
            generator,
            run.pair,
            selection,
            noise=LandmarkNoise(),
            calibration=offset,
            cameras=False,
        )
    finally:
        plt.close(figure)

    figure = create_pose_viewer(
        generator, run.pair, selection, calibration=offset, cameras=True
    )
    try:
        canvas = figure.canvas
        panel = figure.axes[2]
        pixels = [crop.lines[0].get_xydata().copy() for crop in panel.child_axes]
        for expected in (0, error):
            canvas.callbacks.process(
                "key_press_event", KeyEvent("key_press_event", canvas, key="c")
            )
            assert any(
                f"Direction error {expected:.1f}°" in t.get_text() for t in figure.texts
            )
            for crop, original in zip(panel.child_axes, pixels):
                np.testing.assert_array_equal(crop.lines[0].get_xydata(), original)
    finally:
        plt.close(figure)
