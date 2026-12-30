"""Shared test setup."""

import os

import pytest


@pytest.fixture(scope="session", autouse=True)
def _isolated_app_data(tmp_path_factory):
    """Keep tests away from the user's real per-machine settings (the MCP port and token live
    under %LOCALAPPDATA%\\LandPainter)."""
    previous = os.environ.get("LOCALAPPDATA")
    os.environ["LOCALAPPDATA"] = str(tmp_path_factory.mktemp("localappdata"))
    # No street map: a test window that draws must not fetch tiles from OpenStreetMap.
    from land_painter.map.basemap import NONE, BasemapSettings

    BasemapSettings(source=NONE).save()
    yield
    if previous is None:
        del os.environ["LOCALAPPDATA"]
    else:
        os.environ["LOCALAPPDATA"] = previous


@pytest.fixture(scope="session", autouse=True)
def _map_scheme():
    """Register app:// as the app does at startup. It has to happen before any QApplication
    exists, or the map page in a test window cannot fetch its data and never draws."""
    from land_painter.map import register_scheme

    register_scheme()
