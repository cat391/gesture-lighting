"""Exercise the interactive skeleton and lamp controls without opening a window."""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backend_bases import KeyEvent, MouseEvent
import numpy as np
import pytest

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
    figure = create_pose_viewer(generator, interactive=False)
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
