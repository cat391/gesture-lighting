"""Check the sample files and any local measurement pair."""

import json
from pathlib import Path

import pytest

# Resolve paths from this file so tests work from either project directory.
CONFIG = Path(__file__).resolve().parents[1] / "config"
SOURCES = [CONFIG / "examples"]

# Include partial local setups so a missing companion file fails visibly.
if any((CONFIG / name).exists() for name in ("body.json", "room.json")):
    SOURCES.append(CONFIG)


@pytest.fixture(params=SOURCES, ids=lambda path: path.name)
def measurements(request):
    """Load both files from one directory to avoid mixing two room setups."""
    return {
        name: json.loads((request.param / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("room", "body")
    }
