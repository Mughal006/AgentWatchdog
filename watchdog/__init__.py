"""AgentWatchdog — local-first observability and debugging for AI agents."""

from watchdog.sdk.trace import trace, session, current_session_id, current_step_id
from watchdog.sdk.autopatch import autopatch, unpatch
from watchdog.analysis.anomaly import register_rule

__version__ = "1.0.0"

__all__ = [
    "trace",
    "session",
    "autopatch",
    "unpatch",
    "register_rule",
    "current_session_id",
    "current_step_id",
    "__version__",
]
