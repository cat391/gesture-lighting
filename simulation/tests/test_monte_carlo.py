"""Check matched trials, reproducible exports and lamp selection replay."""

import csv
from collections import Counter
from dataclasses import replace
from unittest.mock import Mock

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backend_bases import KeyEvent, MouseEvent
import numpy as np
import pytest

from lamp_selection import Decision, SelectionRules
from monte_carlo import (
    CONDITIONS,
    RULES,
    Experiment,
    count_outcomes,
    simulate,
    write_csv,
)
from monte_carlo_view import draw_results
from placement import load_camera_settings
from poses import PoseGenerator
from reconstruction_errors import dresser_pairs
from selection_study import Attempt, run_study
from zones import load_environment


@pytest.fixture(scope="module")
def study():
    generator = PoseGenerator(*load_environment(example=True))
    pair = dresser_pairs(generator.room, load_camera_settings(example=True))[1]
    experiment = Experiment(runs=2, count=1, seed=602, aim_seed=8, noise_seed=5)
    return generator, pair, simulate(generator, pair, experiment)


def test_same_attempts_across_the_grid_and_fresh_poses_per_run(study):
    _, _, results = study

    def keys(condition):
        return [
            (t.scenario, t.sample, t.side, t.intended)
            for t in results.attempts[condition]
        ]

    reference = keys((0, 0))
    # Four postures in the example room, three lamps and both arms.
    assert len(set(reference)) == len(reference) == 48
    assert {sample for _, sample, _, _ in reference[:24]} == {602}
    assert {sample for _, sample, _, _ in reference[24:]} == {603}
    assert all(keys(condition) == reference for condition in CONDITIONS)
    assert len(results.counts) == len(CONDITIONS) * len(RULES) == 900
    for counts in results.counts.values():
        np.testing.assert_array_equal(counts.sum(axis=1), [24, 24])


@pytest.mark.parametrize(
    "condition,rules",
    [
        ((0, 0), SelectionRules()),
        ((3, 2), SelectionRules(30, 15)),
        ((15, 20), SelectionRules(40, 0)),
    ],
)
def test_cached_replay_matches_individual_study(study, condition, rules):
    """Compare the optimized batch with the original single-frame path."""
    generator, pair, results = study
    experiment = results.experiment
    settings = experiment.settings(condition, rules)
    expected = run_study(generator, pair, settings, count=2, seed=experiment.seed)
    replay = results.replay(condition, rules)

    # The Monte Carlo loop groups poses by repeat, while the single-frame
    # study groups them by posture. Match actual attempts before comparing.
    def by_pose(trials):
        return {(t.scenario, t.sample, t.side, t.intended): t for t in trials}

    by_batch = by_pose(replay)
    by_single = by_pose(expected)
    assert by_batch.keys() == by_single.keys()
    for key, batch in by_batch.items():
        single = by_single[key]
        assert batch.decision.lamp == single.decision.lamp
        assert batch.decision.reason == single.decision.reason
        assert batch.decision.angles_deg == pytest.approx(single.decision.angles_deg)
        assert batch.detail == single.detail
    outcomes = Counter(t.outcome for t in expected)
    np.testing.assert_array_equal(
        results.totals(condition, rules),
        [outcomes[key] for key in ("Correct", "Wrong", "No selection")],
    )


def test_vectorized_cutoffs_handle_ties_single_lamp_and_missing_rays():
    trials = [
        Attempt("desk", i, "left", "a", Decision(None, "Unscored", scores))
        for i, scores in enumerate(
            [{}, {"a": 15}, {"a": 10, "b": 10}, {"b": 15, "a": 20}]
        )
    ]
    counts = count_outcomes(trials, 1)
    for rules in RULES:
        totals = [0, 0, 0]
        for trial in trials:
            choice = rules.choose(trial.decision.angles_deg).lamp
            category = 2 if choice is None else int(choice != trial.intended)
            totals[category] += 1
        np.testing.assert_array_equal(counts[rules][0], totals)


def test_export_reproduces_every_run(study, tmp_path):
    generator, pair, results = study
    original = tmp_path / "original.csv"
    replay = tmp_path / "replay.csv"
    write_csv(original, results, pair)
    write_csv(replay, simulate(generator, pair, results.experiment), pair)
    assert original.read_bytes() == replay.read_bytes()
    with original.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 1800
    assert {row["first_sample"] for row in rows} == {"602", "603"}
    assert all(int(row["attempts"]) == 24 for row in rows)


def test_detector_seed_leaves_clean_trials_unchanged(study):
    generator, pair, results = study
    changed = simulate(generator, pair, replace(results.experiment, noise_seed=7))
    assert changed.attempts[3, 0] == results.attempts[3, 0]
    assert changed.attempts[3, 2] != results.attempts[3, 2]


@pytest.mark.parametrize(
    "options",
    [{"runs": 0}, {"count": -1}, {"seed": -5}, {"noise_seed": -1}, {"aim_seed": -1}],
)
def test_bad_experiment_parameters(options):
    with pytest.raises(ValueError):
        Experiment(**options)


def test_chart_passes_selected_cells_to_lamp_replay(study, monkeypatch):
    generator, pair, results = study
    detail = Mock()
    monkeypatch.setattr("monte_carlo_view.draw_selections", detail)
    figure = draw_results(results, generator, pair)
    try:
        canvas = figure.canvas
        for index, col, row in [(0, 2, 3), (1, 4, 4)]:
            x, y = figure.axes[index].transData.transform((col, row))
            event = MouseEvent("button_press_event", canvas, x, y, button=1)
            canvas.callbacks.process(event.name, event)
        for key in ("m", "enter"):
            event = KeyEvent("key_press_event", canvas, key=key)
            canvas.callbacks.process(event.name, event)
        assert any("Wrong picks across" in t.get_text() for t in figure.texts)
        condition = (5, 5)
        rules = SelectionRules(30, 15)
        detail.assert_called_once_with(
            results.replay(condition, rules),
            generator,
            pair,
            results.experiment.settings(condition, rules),
        )
        detail.return_value.show.assert_called_once()
    finally:
        plt.close(figure)
