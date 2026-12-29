"""Exercise arm-specific heatmaps, missing sightlines and gesture replay."""

import csv
from unittest.mock import Mock

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backend_bases import KeyEvent, MouseEvent
import pytest

from accuracy_view import counts, draw_results, group_attempts, wrong_choices
from lamp_selection import Decision, SelectionRules
from monte_carlo import Experiment, simulate
from monte_carlo_view import draw_results as draw_sweep
from placement import load_camera_settings
from poses import PoseGenerator
from reconstruction_errors import dresser_pairs
from selection_study import Attempt, Settings, unavailable, write_csv
from validate_poses import Trial
from visibility import CameraView, StereoVisibility, VISIBLE
from zones import load_environment


@pytest.fixture(scope="module")
def scene():
    generator = PoseGenerator(*load_environment(example=True))
    pair = dresser_pairs(generator.room, load_camera_settings(example=True))[1]
    return generator, pair


def mixed_loss():
    # Both cameras lost the elbow for different reasons. The fingertip
    # and shoulder also disappear but neither is required to aim.
    left = CameraView(None, ("Torso", "Head", VISIBLE, "Head"), None, None)
    right = CameraView(None, (VISIBLE, "Out of frame", "Torso", VISIBLE), None, None)
    report = StereoVisibility(left, right)
    return unavailable(Trial("desk", 7, "standing", "right", report))


def test_missing_sightlines_count_once_and_survive_export(scene, tmp_path):
    generator, pair = scene
    trial = mixed_loss()
    assert trial.detail == "Outside frame and occluded"
    assert trial.missing_joints == (
        "Left lens · elbow hidden by head",
        "Right lens · elbow out of frame",
        "Right lens · wrist hidden by torso",
    )
    assert counts([trial]) == {"Missing view": 1, "No selection": 1}

    path = tmp_path / "attempts.csv"
    write_csv(path, [trial], generator.room.lamps, pair, Settings())
    with path.open() as file:
        (row,) = csv.DictReader(file)
    assert row["missing_joints"].split(" | ") == list(trial.missing_joints)


def test_no_selection_partitions_reach_visibility_and_decision_failures():
    reasons = [
        "Unreachable",
        "Blocked offset",
        "No direction",
        "No lamp ahead",
        "Ambiguous",
        "Outside angle",
    ]
    attempts = [
        Attempt("desk", i, "left", "standing", Decision(None, reason, {}))
        for i, reason in enumerate(reasons)
    ]
    attempts.append(mixed_loss())
    assert counts(attempts) == {
        "No selection": 7,
        "Blocked reach": 2,
        "Missing view": 1,
        "Rejected ray": 4,
    }
    groups = group_attempts(attempts)
    assert len(groups) == 2
    assert len(groups["desk", "left", "standing"]) == 6
    assert groups["desk", "right", "standing"] == [mixed_loss()]


def pick(intended, lamp):
    return Attempt("desk", 9, "left", intended, Decision(lamp, "Selected", {}))


def test_directional_mixups_ignore_misses_and_correct_picks():
    first = pick("dresser", "bedside")
    second = pick("bedside", "dresser")
    other = pick("standing", "dresser")
    attempts = [first, second, other, mixed_loss(), pick("dresser", "dresser")]
    assert wrong_choices(attempts) == {
        ("dresser", "bedside"): [first],
        ("bedside", "dresser"): [second],
        None: [other],
    }
    assert counts(attempts)["Wrong lamp"] == 3
    assert counts(attempts)["Correct"] == 1


def test_inspect_cell_and_replay_the_original_gesture(scene, monkeypatch):
    generator, pair = scene
    loss = mixed_loss()
    wrong = pick("bedside", "dresser")
    replay = Mock()
    monkeypatch.setattr("accuracy_view.replay_attempt", replay)
    settings = Settings(SelectionRules(30, 15))
    figure = draw_results([loss, wrong], generator, pair, settings)
    panel = figure.axes[0]

    def click(x, y):
        px, py = panel.transData.transform((x, y))
        event = MouseEvent("button_press_event", figure.canvas, px, py, button=1)
        figure.canvas.callbacks.process(event.name, event)

    def labels():
        return [t.get_text() for t in panel.texts]

    try:
        click(0.72, 0.77)
        assert "Missing view by posture and lamp" in labels()
        assert labels().count("—") == 4
        assert "100.0%" in labels() and "0.0%" in labels()

        click(0.62, 0.54)
        assert "At the desk · right · standing" in labels()
        assert "Left lens · elbow hidden by head" in labels()
        click(0.8, 0.54)
        replay.assert_called_once_with(loss, generator, pair, settings)

        click(0.62, 0.54)
        assert "All gestures" in labels()
        click(0.6, 0.12)
        replay.assert_called_with(wrong, generator, pair, settings)
    finally:
        plt.close(figure)


def test_sweep_heatmap_reuses_trials_and_seeds(scene, monkeypatch):
    generator, pair = scene
    experiment = Experiment(runs=1, count=1, seed=22, aim_seed=3, noise_seed=4)
    results = simulate(generator, pair, experiment)
    heatmap = Mock()
    monkeypatch.setattr("monte_carlo_view.draw_accuracy", heatmap)
    figure = draw_sweep(results, generator, pair)
    try:
        canvas = figure.canvas
        x, y = figure.axes[1].transData.transform((4, 4))
        event = MouseEvent("button_press_event", canvas, x, y, button=1)
        canvas.callbacks.process(event.name, event)
        canvas.callbacks.process(
            "key_press_event", KeyEvent("key_press_event", canvas, key="h")
        )
        rules = SelectionRules(30, 15)
        heatmap.assert_called_once_with(
            results.replay((3, 2), rules),
            generator,
            pair,
            experiment.settings((3, 2), rules),
        )
        heatmap.return_value.show.assert_called_once()
    finally:
        plt.close(figure)
