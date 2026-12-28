"""Check the simulated detector separately from reach and visibility."""

from dataclasses import replace

import numpy as np
import pytest

from camera import Camera
from landmark_noise import LandmarkNoise
from placement import StereoPair
from pointing import main
from triangulation import triangulate_landmarks
from visibility import CameraView, StereoVisibility, VISIBLE


TRIAL = dict(scenario="desk", sample=8, side="right", lamp="dresser")


@pytest.fixture
def pair():
    """Level cameras make the expected displacement easy to inspect."""
    return StereoPair(
        Camera((0, 0, 50), (0, 1, 50)),
        Camera((12, 0, 50), (12, 1, 50)),
    )


@pytest.fixture
def report():
    """Four corresponding joints with a constant horizontal disparity."""
    left = np.array([[1200, 660], [1170, 600], [1140, 540], [1110, 480]], dtype=float)
    right = left - [144, 0]
    return StereoVisibility(
        CameraView(left, (VISIBLE,) * 4, None, None),
        CameraView(right, (VISIBLE,) * 4, None, None),
    )


def test_zero_noise_preserves_ideal_reconstruction(pair, report):
    ideal = triangulate_landmarks(pair, report)
    measured = LandmarkNoise().observe(report, **TRIAL)
    np.testing.assert_array_equal(measured.left, report.left.pixels)
    np.testing.assert_array_equal(measured.right, report.right.pixels)

    recovered = measured.reconstruct(pair)
    np.testing.assert_array_equal(recovered.points_in, ideal.points_in)
    np.testing.assert_array_equal(
        recovered.reprojection_error_px, ideal.reprojection_error_px
    )


@pytest.mark.parametrize("sigma", [0, 5])
def test_hidden_joint_does_not_change_other_detections(pair, report, sigma):
    hidden = replace(
        report, right=replace(report.right, status=(VISIBLE, VISIBLE, "Torso", VISIBLE))
    )
    noise = LandmarkNoise(sigma)
    complete = noise.observe(report, **TRIAL)
    partial = noise.observe(hidden, **TRIAL)

    assert np.isnan(partial.right[2]).all()
    assert partial.reconstruct(pair).status[2] == "Missing"
    np.testing.assert_array_equal(partial.left, complete.left)
    np.testing.assert_array_equal(partial.right[[0, 1, 3]], complete.right[[0, 1, 3]])
    assert np.isfinite(report.right.pixels).all()


def test_replaying_and_rescaling_the_same_offsets(report):
    noise = LandmarkNoise(5, seed=42)
    original = report.left.pixels.copy()
    first = noise.observe(report, **TRIAL)
    for change in (
        dict(sample=9),
        dict(side="left"),
        dict(lamp="standing"),
        dict(scenario="lying"),
    ):
        other = noise.observe(report, **(TRIAL | change))
        assert not np.array_equal(first.left, other.left)

    replay = noise.observe(report, **TRIAL)
    np.testing.assert_array_equal(first.left, replay.left)
    np.testing.assert_array_equal(first.right, replay.right)
    np.testing.assert_array_equal(original, report.left.pixels)

    resampled = replace(noise, seed=43).observe(report, **TRIAL)
    assert not np.array_equal(first.left, resampled.left)
    doubled = replace(noise, sigma_px=10).observe(report, **TRIAL)
    np.testing.assert_allclose(doubled.left - original, 2 * (first.left - original))


def test_noise_scale_and_independence(report):
    """Check all sixteen channels across a fixed sequence of samples."""
    errors = []
    noise = LandmarkNoise(5)
    for sample in range(2000):
        observed = noise.observe(report, **(TRIAL | dict(sample=sample)))
        errors.append(
            [observed.left - report.left.pixels, observed.right - report.right.pixels]
        )

    channels = np.reshape(errors, (len(errors), -1))
    np.testing.assert_allclose(channels.mean(axis=0), 0, atol=0.5)
    np.testing.assert_allclose(channels.std(axis=0), 5, atol=0.4)
    np.testing.assert_allclose(np.corrcoef(channels.T), np.eye(16), atol=0.1)


def test_off_sensor_estimates_are_rejected_without_clipping(pair, report):
    measured = LandmarkNoise(100000).observe(report, **TRIAL)
    assert (measured.reconstruct(pair).status == "Out of frame").all()


@pytest.mark.parametrize(
    "sigma, seed", [(-1, 0), (np.nan, 0), (np.inf, 0), (1, -1), (1, 1.2)]
)
def test_invalid_noise_settings(sigma, seed):
    with pytest.raises(ValueError):
        LandmarkNoise(sigma, seed)


def test_cli_uses_the_same_trial_when_filtering(monkeypatch, capsys):
    """Choosing an arm in the CLI should reproduce its row from a full run."""
    command = [
        "pointing.py",
        "--example",
        "--scenario",
        "desk",
        "--lamp",
        "dresser",
        "--seed",
        "8",
        "--noise-px",
        "5",
        "--noise-seed",
        "7",
    ]
    monkeypatch.setattr("sys.argv", command)
    main()
    both = capsys.readouterr().out
    monkeypatch.setattr("sys.argv", command + ["--arm", "right"])
    main()
    single = capsys.readouterr().out
    assert "σ = 5 px per axis" in single
    assert "Seed 7" in single
    assert "Wrist" in single
    assert both.endswith(single.split("Residual L/R (px)")[-1])


def test_explicit_zero_noise_matches_the_ideal_cli(monkeypatch, capsys):
    command = ["pointing.py", "--example", "--scenario", "desk", "--seed", "8"]
    monkeypatch.setattr("sys.argv", command + ["--reconstruct"])
    main()
    ideal = capsys.readouterr().out
    monkeypatch.setattr("sys.argv", command + ["--noise-px", "0"])
    main()
    assert capsys.readouterr().out == ideal
