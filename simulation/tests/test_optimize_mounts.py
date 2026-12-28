"""Check the mount search against the original single-pose visibility model."""

from copy import deepcopy
import csv
from dataclasses import replace
from unittest.mock import Mock

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseEvent
import numpy as np
import pytest

from optimize_mounts import (
    Mount,
    Score,
    compare,
    comparison_mounts,
    dresser_grid,
    optimize,
    select_dresser,
    write_csv,
)
from optimization_view import comparison_sample, draw_comparison
from placement import load_camera_settings
from poses import PoseGenerator
from validate_poses import validate_poses
from zones import load_environment


@pytest.fixture(scope="module")
def example():
    """The public room has four populated zones and no entrance."""
    room, body, experiment = load_environment(example=True)
    return (
        PoseGenerator(room, body, experiment),
        load_camera_settings(example=True),
        experiment,
    )


def test_grid_keeps_original_and_reports_failed_fits(example):
    generator, settings, experiment = example
    original = deepcopy(settings)
    grid, rejected = dresser_grid(generator.room, settings, experiment)
    assert settings == original
    assert grid[0].pair == comparison_mounts(generator.room, settings)[0][1]
    assert len({m.dimensions for m in grid}) == len(grid)
    assert rejected and all(reason for _, reason in rejected)
    # Each of the four parameters must also be testable on its own.
    for index in range(4):
        assert any(
            [
                i
                for i, (a, b) in enumerate(zip(mount.dimensions, grid[0].dimensions))
                if a != b
            ]
            == [index]
            for mount in grid
        )


def test_batched_visibility_matches_individual_rays(example):
    """Reverse tracing must keep the same adjacent-arm exemptions as the viewer."""
    generator, settings, _ = example
    mounts = [
        Mount(name, pair) for name, pair in comparison_mounts(generator.room, settings)
    ]
    scores = compare(generator, mounts, seed=7, count=2)
    assert len(scores) == 7
    for score in scores:
        groups = validate_poses(generator, score.mount.pair, seed=7, count=2)
        by_sample = {
            (scenario, arms.left.seed, lamp): arms
            for (scenario, lamp), group in groups.items()
            for arms in group
        }
        assert len(score.samples) == len(by_sample) == 4 * 2 * 3
        for key, reachable, visible in zip(
            score.samples, score.reachable, score.visible
        ):
            arms = by_sample[key]
            np.testing.assert_array_equal(reachable, [arm.reachable for arm in arms])
            np.testing.assert_array_equal(visible, [arm.visible for arm in arms])


def test_arm_choice_is_distinct_from_either_arm(example):
    generator, settings, experiment = example
    grid, _ = dresser_grid(generator.room, settings, experiment)
    samples = [("desk", i, "bedside") for i in range(3)]
    reachable = np.array([[True, True], [True, True], [False, False]])
    original = Score(
        grid[0],
        samples,
        reachable,
        np.array([[True, False], [False, True], [False, False]]),
    )
    candidate = Score(
        grid[1],
        samples,
        reachable,
        np.array([[True, True], [False, False], [False, False]]),
    )
    assert original.rates() == pytest.approx((1 / 3, 1 / 3, 0, 2 / 3))
    assert candidate.rates() == pytest.approx((1 / 3, 1 / 3, 1 / 3, 1 / 3))
    assert select_dresser([original, candidate]) is candidate
    assert select_dresser([original, replace(original, mount=grid[1])]) is original


def test_separate_check_samples_and_exports(example, tmp_path):
    generator, settings, experiment = example
    search, rejected, checked = optimize(
        generator, settings, experiment, seed=45, count=1, check_count=2
    )
    assert {sample for _, sample, _ in search[0].samples} == {45}
    assert {sample for _, sample, _ in checked[0].samples} == {46, 47}
    assert select_dresser(search).mount in [score.mount for score in checked]
    path = tmp_path / "comparison.csv"
    write_csv(path, search, rejected, checked)
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    assert all(None not in row and None not in row.values() for row in rows)
    assert sum(bool(row["fit_error"]) for row in rows) == len(rejected)
    total = next(
        row for row in rows if row["stage"] == "check" and row["lamp"] == "all"
    )
    assert int(total["both_visible"]) == checked[0].both.sum()
    assert int(total["samples"]) == len(checked[0].samples)


def test_replay_keeps_lamp_arm_and_seed_when_mount_changes(example, monkeypatch):
    generator, settings, _ = example
    mounts = [
        Mount(name, pair) for name, pair in comparison_mounts(generator.room, settings)
    ]
    scores = compare(generator, mounts, seed=12, count=1)
    viewer = Mock()
    monkeypatch.setattr("optimization_view.create_pose_viewer", viewer)
    figure = draw_comparison(generator, scores)
    try:
        selection = comparison_sample(scores)
        assert selection is not None
        # Click the name in the first two rows instead of a fixed pixel position.
        panel = figure.axes[0]
        for score in scores[:2]:
            label = next(t for t in panel.texts if t.get_text() == score.mount.name)
            x, y = panel.transData.transform(label.get_position())
            event = MouseEvent("button_press_event", figure.canvas, x, y, button=1)
            figure.canvas.callbacks.process(event.name, event)
            viewer.assert_called_with(
                generator, score.mount.pair, selection, cameras=True
            )
        assert viewer.call_count == 2
    finally:
        plt.close(figure)


@pytest.mark.parametrize("seed,count,check_count", [(-1, 2, 1), (0, 0, 1), (0, 1, 0)])
def test_invalid_sample_ranges(example, seed, count, check_count):
    generator, settings, experiment = example
    with pytest.raises(ValueError, match="positive sample"):
        optimize(
            generator,
            settings,
            experiment,
            seed=seed,
            count=count,
            check_count=check_count,
        )
