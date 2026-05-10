"""Pytest setup: every test runs against a fresh, isolated SQLite DB."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolated_watchdog_home(tmp_path: Path, monkeypatch):
    """Redirect ~/.watchdog to a temp dir for each test."""
    home = tmp_path / "wd_home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("WATCHDOG_HOME", str(home))

    # Force reload of any cached config & DB connections.
    from watchdog import config as _config
    from watchdog.storage import db as _db

    _config.reset_config()
    _db.close_all()
    yield home
    _db.close_all()
    _config.reset_config()
