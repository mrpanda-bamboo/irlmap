"""Shared fixtures for the irlmap test suite (offline: no network, no AC install needed)."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("IRLMAP_IGNORE_GAME", "1")     # (test jobs must not wait for a game somebody is playing)


class FakeRegion:
    """Region stand-in that contains everything (roads.build only calls contains())."""
    def contains(self, x, y):
        return np.ones(np.shape(x), bool)


@pytest.fixture
def region_all():
    return FakeRegion()


@pytest.fixture
def way():
    from irlmap.sources.osm import Way

    def make(pts, wid=1, **tags):
        tags.setdefault("highway", "secondary")
        return Way(wid, tags, np.asarray(pts, float))
    return make
