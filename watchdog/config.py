"""Configuration for AgentWatchdog.

Reads ~/.watchdog/config.json if present, otherwise uses defaults.
Env vars override file values.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def _watchdog_home() -> Path:
    override = os.environ.get("WATCHDOG_HOME")
    if override:
        return Path(override).expanduser().resolve()
    return Path.home() / ".watchdog"


@dataclass
class Config:
    """User-facing configuration."""

    home: Path = field(default_factory=_watchdog_home)
    db_filename: str = "watchdog.db"
    cost_threshold_usd: float = 1.0
    capture_prompt: bool = True
    retention_days: int = 30
    server_host: str = "127.0.0.1"
    server_port: int = 8910

    @property
    def db_path(self) -> Path:
        return self.home / self.db_filename

    @property
    def config_path(self) -> Path:
        return self.home / "config.json"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["home"] = str(self.home)
        return d

    def save(self) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(json.dumps(self.to_dict(), indent=2))


def load_config() -> Config:
    cfg = Config()
    cfg.home.mkdir(parents=True, exist_ok=True)

    if cfg.config_path.exists():
        try:
            data = json.loads(cfg.config_path.read_text())
            for key in ("db_filename", "cost_threshold_usd", "capture_prompt",
                        "retention_days", "server_host", "server_port"):
                if key in data:
                    setattr(cfg, key, data[key])
        except (OSError, json.JSONDecodeError):
            pass

    if (v := os.environ.get("WATCHDOG_COST_THRESHOLD")) is not None:
        try:
            cfg.cost_threshold_usd = float(v)
        except ValueError:
            pass
    if (v := os.environ.get("WATCHDOG_NO_PROMPT_CAPTURE")):
        cfg.capture_prompt = v.lower() not in ("1", "true", "yes")
    if (v := os.environ.get("WATCHDOG_PORT")) is not None:
        try:
            cfg.server_port = int(v)
        except ValueError:
            pass

    return cfg


_config: Config | None = None


def get_config() -> Config:
    global _config
    if _config is None:
        _config = load_config()
    return _config


def reset_config() -> None:
    """Force reload of the cached config (used in tests)."""
    global _config
    _config = None
