"""Shared test setup."""

import os

import pytest


@pytest.fixture(scope="session", autouse=True)
def _isolated_app_data(tmp_path_factory):
    """Keep tests away from the user's real per-machine settings (the MCP port and token live
    under %LOCALAPPDATA%\\LandPainter)."""
    previous = os.environ.get("LOCALAPPDATA")
    os.environ["LOCALAPPDATA"] = str(tmp_path_factory.mktemp("localappdata"))
    yield
    if previous is None:
        del os.environ["LOCALAPPDATA"]
    else:
        os.environ["LOCALAPPDATA"] = previous
