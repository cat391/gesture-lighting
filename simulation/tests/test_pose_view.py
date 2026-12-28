"""Exercise the interactive skeleton and lamp controls without opening a window."""

import json
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backend_bases import KeyEvent, MouseEvent
import numpy as np
import pytest

from anatomy import DEFAULT_LIMITS
from placement import load_camera_settings, place_cameras
from pointing import point_at, UnreachableTarget
from pose_view import create_pose_viewer, Selection
from poses import PoseGenerator
from room import CONFIG, build_room
from zones import load_environment


@pytest.fixture
def viewer(measurements):
    """Display one room with the same corner camera settings for each test."""
    room = build_room(measurements["room"])
    settings = json.loads((CONFIG / "examples" / "coverage.json").read_text())
    generator = PoseGenerator(room, measurements["body"], settings)
    pair = place_cameras(room, "corner", load_camera_settings(example=True))
    figure = create_pose_viewer(generator, pair)
    try:
        yield figure, generator
    finally:
        plt.close(figure)


def press(figure, key):
    """Send a normal keyboard event through Matplotlib."""
    event = KeyEvent("key_press_event", figure.canvas, key=key)
    figure.canvas.callbacks.process(event.name, event)


def click(figure, label):
    """Click the visible label rather than assuming a fixed pixel position."""
    panel = figure.axes[0]
    text = next(text for text in panel.texts if label in text.get_text())
    x, y = panel.transData.transform(text.get_position())
    event = MouseEvent("button_press_event", figure.canvas, x, y, button=1)
    figure.canvas.callbacks.process(event.name, event)


def landmarks(scene, label):
    """Read the XYZ data actually passed to the 3D plot."""
    lines = [line for line in scene.lines if line.get_label() == label]
    assert len(lines) == 1
    return np.array(lines[0].get_data_3d()).T


def test_click_controls_and_rest(viewer):
    """Click through a different pose, arm and lamp, then lower both arms."""
    figure, generator = viewer
    _, scene = figure.axes
    scene.view_init(elev=47, azim=50)
    initial_count = len(scene.lines)

    for label in ("At the desk", "Left", "Dresser", "Next"):
        click(figure, label)
    pose = generator.generate("desk", seed=1)[0]
    target = generator.room.lamps["dresser"]
    gesture = point_at(pose, target, "left", room=generator.room)

    np.testing.assert_allclose(landmarks(scene, "left arm"), gesture.arm.points)
    np.testing.assert_allclose(
        landmarks(scene, "right arm"), gesture.pose.skeleton().right.points
    )
    np.testing.assert_allclose(
        landmarks(scene, "Pointing ray"), [gesture.arm.index_tip, target]
    )
    assert (scene.elev, scene.azim) == (47, 50)

    click(figure, "Rest")
    assert all(line.get_label() != "Pointing ray" for line in scene.lines)
    np.testing.assert_allclose(
        landmarks(scene, "left arm"), pose.skeleton().left.points
    )
    click(figure, "Previous")
    click(figure, "Standing")
    click(figure, "Right")
    click(figure, "C  Standing")
    assert len(scene.lines) == initial_count
    assert (scene.elev, scene.azim) == (47, 50)


def test_keys_preserve_pose_and_view(viewer):
    """All scenario shortcuts share the same seed and keep the camera in place."""
    figure, generator = viewer
    panel, scene = figure.axes
    scene.view_init(elev=35, azim=12)
    for key, scenario in enumerate(
        ("standing", "desk", "lying", "upright", "entering"), 1
    ):
        press(figure, str(key))
        if scenario == "entering" and not len(generator.zones["Entrance"].points):
            assert any("No sample" in text.get_text() for text in figure.texts)
            continue
        pose = generator.generate(scenario)[0]
        try:
            result = point_at(
                pose, generator.room.lamps["standing"], "right", room=generator.room
            )
            pose = result.pose
        except UnreachableTarget:
            assert not any(line.get_label() == "Pointing ray" for line in scene.lines)
        np.testing.assert_allclose(
            landmarks(scene, "left arm"), pose.skeleton().left.points
        )

    for key in ("1", "]", "[", "[", "tab", "t", " ", " "):
        press(figure, key)
    assert any("SAMPLE    0" == text.get_text() for text in panel.texts)
    pose = generator.generate("standing")[0]
    target = generator.room.lamps["dresser"]
    expected = point_at(pose, target, "left", room=generator.room)
    np.testing.assert_allclose(landmarks(scene, "left arm"), expected.arm.points)
    assert (scene.elev, scene.azim) == (35, 12)


def test_overshoot_keeps_both_arms_at_rest():
    """A target too close for full extension should not show a pointing ray."""
    generator = PoseGenerator(*load_environment(example=True))
    pose = generator.generate("standing")[0]
    lamp = np.array(pose.skeleton().right.shoulder) + [0, 0, 8]
    generator.room.lamps["standing"] = lamp
    straight = replace(DEFAULT_LIMITS, elbow_flexion=0)
    figure = create_pose_viewer(generator, interactive=False, limits=straight)
    try:
        panel, scene = figure.axes
        assert not any(line.get_label() == "Pointing ray" for line in scene.lines)
        assert any("UNREACHABLE" in text.get_text() for text in panel.texts)
        np.testing.assert_allclose(
            landmarks(scene, "right arm"), pose.skeleton().right.points
        )
        figure.canvas.draw()
    finally:
        plt.close(figure)


def test_unavailable_initial_pose():
    """A rectangular example cannot supply an entrance snapshot."""
    generator = PoseGenerator(*load_environment(example=True))
    with pytest.raises(ValueError, match="Entrance"):
        create_pose_viewer(generator, selection=Selection(scenario="entering"))


def test_camera_controls_preserve_angle_and_clear_stale_results(viewer):
    """Check the two projected crops, transitions to rest and the mouse toggle."""
    figure, generator = viewer
    panel, scene = figure.axes
    scene.view_init(elev=20, azim=37)
    press(figure, "v")
    inspection = figure.axes[2]
    assert inspection.get_visible() and not scene.get_visible()
    assert len(inspection.child_axes) == 2
    assert any(text.get_text() == "Fingertip" for text in inspection.texts)

    click(figure, "Rest")
    assert not inspection.child_axes
    assert any(text.get_text() == "No pointing gesture" for text in inspection.texts)
    click(figure, "Right")
    assert len(inspection.child_axes) == 2

    switch = next(t for t in figure.texts if "Show room" in t.get_text())
    x, y = switch.get_window_extent().get_points().mean(axis=0)
    event = MouseEvent("button_press_event", figure.canvas, x, y, button=1)
    figure.canvas.callbacks.process(event.name, event)
    assert scene.get_visible() and not inspection.get_visible()
    assert (scene.elev, scene.azim) == (20, 37)


def test_camera_view_does_not_score_an_unreachable_pose():
    """An invalid reach must never score the resting arm as a successful point."""
    generator = PoseGenerator(*load_environment(example=True))
    pose = generator.generate("standing")[0]
    # The shoulder midpoint stays too close even after pivoting and bending.
    generator.room.lamps["standing"] = np.array(pose.shoulder_center)
    pair = place_cameras(generator.room, "corner", load_camera_settings(example=True))
    figure = create_pose_viewer(generator, pair, cameras=True)
    try:
        inspection = figure.axes[2]
        assert not inspection.child_axes
        assert any(
            text.get_text() == "No pointing gesture" for text in inspection.texts
        )
        click(figure, "Dresser")
        assert len(inspection.child_axes) == 2
        click(figure, "C  Standing")
        assert not inspection.child_axes
    finally:
        plt.close(figure)


def test_compare_elbow_modes_on_same_sample():
    """A bent reach should disappear and come back without advancing the seed."""
    generator = PoseGenerator(*load_environment(example=True))
    pose = generator.generate("standing")[0]
    target = pose.skeleton().right.shoulder + pose.axes[0] * 20
    generator.room.lamps["standing"] = target
    figure = create_pose_viewer(generator)
    try:
        panel, scene = figure.axes
        before = landmarks(scene, "right arm")
        press(figure, "b")
        assert any("UNREACHABLE" in text.get_text() for text in panel.texts)
        press(figure, "b")
        assert any("Elbow" in text.get_text() for text in panel.texts)
        np.testing.assert_allclose(landmarks(scene, "right arm"), before)
    finally:
        plt.close(figure)


def test_noise_cycle_preserves_pose_and_restores_ideal_coordinates(viewer):
    """Cycle through detector settings while holding the same gesture."""
    figure, _ = viewer
    press(figure, "v")
    inspection = figure.axes[2]

    def table():
        return [text.get_text() for text in inspection.texts]

    ideal = table()
    original = inspection.child_axes[0].lines[0].get_xydata().copy()
    for sigma in (2, 5, 10, 20):
        press(figure, "n")
        assert f"σ {sigma} px" in table()[-1]
        assert table()[:-1] != ideal[:-1]
        assert len(inspection.child_axes) == 2
        np.testing.assert_array_equal(
            inspection.child_axes[0].lines[0].get_xydata(), original
        )

    press(figure, "n")
    assert table() == ideal
