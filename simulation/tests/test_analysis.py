"""Validate camera comparisons against the geometric slices and known examples."""

from copy import deepcopy
import csv
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backend_bases import KeyEvent, MouseEvent
import numpy as np
import pytest

from analyze_coverage import load_analysis, run_trials, sample_zones, write_csv
from coverage_view import create_comparison
from frustum import coverage_slice
from placement import load_camera_settings, place_cameras
from room import CONFIG, build_room


@pytest.fixture
def analysis(measurements):
    """Use the same test parameters in both private and example rooms."""
    room = build_room(measurements["room"])
    experiment = json.loads((CONFIG / "examples" / "coverage.json").read_text())
    zones = sample_zones(room, measurements["body"], experiment)
    cameras = load_camera_settings(example=True)
    original = deepcopy(cameras)
    trials = run_trials(room, zones, cameras, experiment)
    assert cameras == original
    return room, zones, trials, experiment


def test_whole_room_matches_exact_slice(analysis):
    """Compare sampled coverage with polygon areas at the same height."""
    room, zones, trials, _ = analysis
    whole = zones[-1]
    for trial in trials:
        if trial.error:
            assert np.isnan(trial.shared(whole))
            continue
        pair = place_cameras(room, trial.wall, trial.settings)
        _, fractions = coverage_slice(room, pair, whole.height)
        assert trial.shared(whole) == pytest.approx(fractions["both"], abs=0.004)


def test_zones_and_sweeps(analysis):
    """Changing FOV alone can add points to the frame but cannot remove them."""
    room, zones, trials, experiment = analysis
    chair, lying, upright, standing, entrance, whole = zones
    assert len(lying.points) == len(upright.points) > 0
    assert len(chair.points) > 0
    assert np.all(standing.points[:, 0] < room.floor[1, 0])
    assert np.all(entrance.points[:, 0] >= room.floor[1, 0])
    assert len(whole.points) > len(standing.points)
    assert len(trials) == (5 if room.closet else 4) * (
        1
        + sum(
            len(experiment[key])
            for key in ("horizontal_fov_deg", "baseline_in", "height_in")
        )
    )

    for wall in {trial.wall for trial in trials}:
        lenses = [
            trial
            for trial in trials
            if trial.wall == wall and trial.variable == "horizontal_fov_deg"
        ]
        for narrow, wide in zip(lenses, lenses[1:]):
            for zone in zones:
                assert np.all(narrow.counts[zone.name] <= wide.counts[zone.name])


def test_export_preserves_counts(analysis, tmp_path):
    """Empty zones and rejected mounts should not be exported as zero percent."""
    room, zones, trials, _ = analysis
    path = tmp_path / "trial.csv"
    write_csv(path, room, zones, trials)
    with path.open() as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == sum(1 if trial.error else len(zones) for trial in trials)

    for row in rows:
        if row["note"]:
            assert not row["both_pct"]
        else:
            assert int(row["samples"]) == sum(
                int(row[name]) for name in ("neither", "one", "both")
            )
            assert float(row["both_pct"]) == pytest.approx(
                100 * int(row["both"]) / int(row["samples"]), abs=0.0001
            )


def test_grid_limits():
    """Reject bad spacing before creating a potentially enormous array."""
    room, body, _, experiment = load_analysis(example=True)
    for step in (0, -1, 0.0001, np.nan):
        with pytest.raises(ValueError):
            sample_zones(room, body, dict(experiment, grid_step_in=step))


def test_viewer_switches_mounts_and_settings(analysis):
    """Select a desk cell and follow that mount through each comparison."""
    room, zones, trials, experiment = analysis
    figure = create_comparison(room, zones, trials, experiment["grid_step_in"])
    try:
        table, plan = figure.axes
        desk_row = next(
            i
            for i, label in enumerate(table.get_yticklabels())
            if label.get_text() == "Desk"
        )
        x, y = table.transData.transform((0, desk_row))
        event = MouseEvent("button_press_event", figure.canvas, x, y, button=1)
        figure.canvas.callbacks.process(event.name, event)
        assert len(plan.images) == 1
        assert any(t.get_text() == "Desk  /  Desk chair" for t in figure.texts)

        for key in "2341":
            event = KeyEvent("key_press_event", figure.canvas, key=key)
            figure.canvas.callbacks.process(event.name, event)
            assert len(table.images) == 1
            assert len(plan.images) == 1
        assert any(t.get_text() == "Desk  /  Desk chair" for t in figure.texts)
    finally:
        plt.close(figure)
