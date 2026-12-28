"""Check the reference skeleton against measured and synthetic body dimensions."""

from dataclasses import replace
import json

import numpy as np
import pytest

from analyze_coverage import sample_zones
from room import CONFIG, build_room
from skeleton import BodyMeasurements, Skeleton


@pytest.fixture
def reference(measurements):
    """Build a fresh straight-arm reference from each available body file."""
    return Skeleton.reference(BodyMeasurements.from_config(measurements["body"]))


def test_reference_landmarks(reference, measurements):
    """Facing the desk puts the person's left hand on the positive X side."""
    config = measurements["body"]
    lengths = [
        config["upper_arm_length"],
        config["forearm_length"],
        config["wrist_to_index_tip"],
    ]
    offsets = np.cumsum([config["shoulder_width"] / 2, *lengths])

    points = reference.arm_points
    assert points.shape == (2, 4, 3)
    np.testing.assert_allclose(reference.shoulder_center, [0, 0, 0])
    np.testing.assert_allclose(points[0, :, 0], offsets)
    np.testing.assert_allclose(points[1, :, 0], -offsets)
    np.testing.assert_allclose(points[:, :, 1:], 0)
    assert reference.body.wrist_reach == pytest.approx(sum(lengths[:2]))
    assert reference.body.fingertip_reach == pytest.approx(sum(lengths))

    # A caller can translate its copy to room coordinates without moving the model.
    points += [10, 20, 30]
    np.testing.assert_allclose(reference.arm_points[0, :, 0], offsets)


def test_independent_arms(reference):
    """Turn only the left forearm toward the desk and keep the fingers in line."""
    body = reference.body
    elbow_x = reference.left.elbow[0]
    bent_arm = replace(
        reference.left,
        wrist=(elbow_x, -body.forearm_length, 0),
        index_tip=(elbow_x, -body.forearm_length - body.wrist_to_index_tip, 0),
    )

    bent = replace(reference, left=bent_arm)
    np.testing.assert_allclose(
        bent.left.segment_lengths, reference.left.segment_lengths
    )
    np.testing.assert_array_equal(bent.right.points, reference.right.points)
    assert bent.left.wrist != reference.left.wrist


def test_inconsistent_geometry(reference):
    """Reject a stretched fingertip or a torso wider than the shoulder spacing."""
    stretched = replace(reference.right, index_tip=reference.right.wrist)
    with pytest.raises(ValueError, match="right arm"):
        replace(reference, right=stretched)

    wider = replace(reference.body, shoulder_width=reference.body.shoulder_width + 1)
    with pytest.raises(ValueError, match="Shoulder spacing"):
        replace(reference, body=wider)


@pytest.mark.parametrize("value", [None, 0, -1, True, "12", np.nan, np.inf])
def test_invalid_lengths(measurements, value):
    """Lengths must be usable before they contribute to any joint positions."""
    config = dict(measurements["body"], upper_arm_length=value)
    with pytest.raises(ValueError, match="upper_arm_length"):
        BodyMeasurements.from_config(config)


def test_measurement_conventions(measurements):
    """Catch unit mistakes and incompatible assumptions about the two arms."""
    config = measurements["body"]
    with pytest.raises(ValueError, match="inches"):
        BodyMeasurements.from_config(dict(config, units="cm"))

    pointing = dict(config["pointing"], assume_equal_arm_lengths=False)
    with pytest.raises(ValueError, match="one set"):
        BodyMeasurements.from_config(dict(config, pointing=pointing))

    with pytest.raises(ValueError, match="Seated"):
        BodyMeasurements.from_config(
            dict(config, seated_shoulder_height=config["seated_height"])
        )


def test_bed_height_estimates(measurements):
    """Coverage fills in each missing height without changing the measurements."""
    room = build_room(measurements["room"])
    mattress = room.furniture["bed"].upper[2]
    experiment = json.loads((CONFIG / "examples" / "coverage.json").read_text())
    config = dict(measurements["body"], lying_shoulder_height=None)
    config.pop("upright_bed_shoulder_height", None)

    zones = sample_zones(room, config, experiment)
    heights = {zone.name: zone.height for zone in zones}
    assert heights["Lying down"] == mattress + experiment["lying_shoulder_above_bed_in"]
    assert (
        heights["Bed upright"] == mattress + experiment["upright_shoulder_above_bed_in"]
    )
    assert config["lying_shoulder_height"] is None
    assert "upright_bed_shoulder_height" not in config

    # Measured heights are already relative to the floor.
    config.update(lying_shoulder_height=31, upright_bed_shoulder_height=47)
    zones = sample_zones(room, config, experiment)
    heights = {zone.name: zone.height for zone in zones}
    assert heights["Lying down"] == 31
    assert heights["Bed upright"] == 47
