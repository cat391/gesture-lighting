"""Check angular selection independently of the simulated person's intent."""

import csv
from dataclasses import replace
from unittest.mock import Mock

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backend_bases import KeyEvent, MouseEvent
import numpy as np
import pytest

from direction import PointingRay
from human_aim import AimVariation
from lamp_selection import Decision, SelectionRules
from landmark_noise import LandmarkNoise
from pose_view import Selection, create_pose_viewer
from poses import PoseGenerator
from reconstruction_errors import dresser_pairs
from placement import load_camera_settings
from selection_study import Attempt, Settings, run_study, write_csv
from selection_view import draw_results
from zones import load_environment


RAY = PointingRay(np.array([3.0, 8.0, 10.0]), np.array([1.0, 0.0, 0.0]))


def lamp_at(angle, distance=50):
    """Place a lamp at a known bearing from the measured wrist."""
    radians = np.radians(angle)
    return RAY.origin_in + distance * np.array([np.cos(radians), np.sin(radians), 0])


def test_smallest_forward_angle_wins_even_when_another_lamp_is_closer():
    lamps = {"near": lamp_at(-12, 3), "far": lamp_at(2, 100), "behind": lamp_at(180)}
    result = SelectionRules().select(RAY, lamps)
    assert result.lamp == "far"
    assert result.angles_deg == pytest.approx({"near": 12, "far": 2})
    assert SelectionRules().select(RAY, dict(reversed(lamps.items()))) == result


def test_score_uses_all_three_dimensions_and_measured_origin():
    lamps = {"high": RAY.origin_in + [10, 0, 10], "level": lamp_at(10)}
    result = SelectionRules().select(RAY, lamps)
    assert result.lamp == "level"
    assert result.angles_deg["high"] == pytest.approx(45)


@pytest.mark.parametrize(
    "angles, reason",
    [
        ([100, 179], "No lamp ahead"),
        ([16, 50], "Outside angle"),
        ([12, 16], "Ambiguous"),
        ([3, -3], "Ambiguous"),
    ],
)
def test_abstain_when_no_clear_candidate(angles, reason):
    lamps = {str(i): lamp_at(angle) for i, angle in enumerate(angles)}
    decision = SelectionRules().select(RAY, lamps)
    assert decision.lamp is None
    assert decision.reason == reason


def test_exact_thresholds_are_inclusive_and_ties_never_select():
    assert (
        SelectionRules().select(RAY, {"a": lamp_at(15), "b": lamp_at(20)}).lamp == "a"
    )
    tied = {"a": lamp_at(0), "b": lamp_at(0, 40)}
    assert SelectionRules(min_gap_deg=0).select(RAY, tied).lamp is None
    assert SelectionRules().select(RAY, {"at wrist": RAY.origin_in}).lamp is None


@pytest.mark.parametrize(
    "ray",
    [
        replace(RAY, direction=np.zeros(3)),
        replace(RAY, origin_in=np.full(3, np.nan)),
        replace(RAY, direction=np.full(3, np.inf)),
    ],
)
def test_invalid_ray_cannot_select(ray):
    assert SelectionRules().select(ray, {"lamp": lamp_at(0)}) == Decision(
        None, "No direction", {}
    )


@pytest.mark.parametrize("angle, gap", [(0, 5), (90, 5), (15, -1), (15, np.nan)])
def test_invalid_thresholds(angle, gap):
    with pytest.raises(ValueError):
        SelectionRules(angle, gap)


@pytest.fixture(scope="module")
def scene():
    generator = PoseGenerator(*load_environment(example=True))
    pair = dresser_pairs(generator.room, load_camera_settings(example=True))[1]
    return generator, pair


def test_study_accounts_for_every_attempt_and_exports_scores(scene, tmp_path):
    generator, pair = scene
    settings = Settings(aim=AimVariation(3, 4), noise=LandmarkNoise(2, 7))
    trials = run_study(generator, pair, settings, count=2)
    assert len(trials) == 48
    assert trials == run_study(generator, pair, settings, count=2)
    assert any(t.decision.reason == "Unreachable" for t in trials)
    assert any(t.decision.reason == "Missing view" for t in trials)
    assert any(t.outcome == "Correct" for t in trials)

    path = tmp_path / "trials.csv"
    write_csv(path, trials, generator.room.lamps, pair, settings)
    with path.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == len(trials)
    for trial, row in zip(trials, rows):
        assert row["selected"] == (trial.decision.lamp or "")
        assert row["outcome"] == trial.outcome
        for name, angle in trial.decision.angles_deg.items():
            assert float(row[f"{name}_deg"]) == angle


def test_chart_filters_arms_and_replays_wrong_lamp_with_original_intent(
    scene, monkeypatch
):
    generator, pair = scene
    settings = Settings(SelectionRules(17, 4), AimVariation(3), LandmarkNoise(2))
    trials = [
        Attempt(
            "desk",
            7,
            "left",
            "bedside",
            Decision("dresser", "Selected", {"dresser": 8}),
        ),
        Attempt("desk", 7, "right", "bedside", Decision(None, "Ambiguous", {})),
    ]
    assert [t.outcome for t in trials] == ["Wrong", "No selection"]
    viewer = Mock()
    monkeypatch.setattr("selection_view.create_pose_viewer", viewer)
    figure = draw_results(trials, generator, pair, settings)
    try:
        canvas = figure.canvas
        canvas.callbacks.process(
            "key_press_event", KeyEvent("key_press_event", canvas, key="a")
        )
        panel = figure.axes[0]
        assert any("Left arm" in label.get_text() for label in panel.texts)
        x, y = panel.transData.transform((0.22, 0.462))
        event = MouseEvent("button_press_event", canvas, x, y, button=1)
        canvas.callbacks.process(event.name, event)
        viewer.assert_called_once_with(
            generator,
            pair,
            Selection("desk", "left", "bedside", 7),
            aim=settings.aim,
            noise=settings.noise,
            rules=settings.rules,
            cameras=False,
        )
    finally:
        plt.close(figure)


def test_viewer_and_study_agree_then_clear_on_rest(scene):
    generator, pair = scene
    settings = Settings(noise=LandmarkNoise(2), aim=AimVariation(3))
    trial = next(
        t
        for t in run_study(generator, pair, settings, count=1)
        if t.decision.reason == "Outside angle"
    )
    selection = Selection(trial.scenario, trial.side, trial.intended, trial.sample)
    figure = create_pose_viewer(
        generator, pair, selection, aim=settings.aim, noise=settings.noise
    )
    try:
        label = next(t for t in figure.texts if "No selection" in t.get_text())
        assert trial.decision.reason in label.get_text()
        for angle in trial.decision.angles_deg.values():
            assert f"{angle:.1f}°" in label.get_text()
        canvas = figure.canvas
        canvas.callbacks.process(
            "key_press_event", KeyEvent("key_press_event", canvas, key=" ")
        )
        assert not label.get_text()
    finally:
        plt.close(figure)
