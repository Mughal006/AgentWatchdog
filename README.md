# AgentWatchdog

**Local-first observability and debugging for AI agents.**

AgentWatchdog gives every AI agent developer the same level of debuggability they have for regular software — without requiring a cloud account, vendor lock-in, or a PhD in observability tooling.

- Zero-configuration Python SDK that instruments any agent in one line
- Replay engine that lets you step through past sessions like a time-travel debugger
- Rules-based anomaly detector that fires alerts before costs spiral
- Local web UI that visualizes the full decision tree of every run
- 100% local — data never leaves your machine

## Install

```bash
pip install agentwatchdog
```

## Quick Start

```python
from watchdog import trace

@trace
def my_agent(task: str):
    # your existing agent code, untouched
    ...
```

Or auto-patch the Anthropic / OpenAI clients with one line:

```python
import watchdog
watchdog.autopatch()

# now every call to anthropic / openai is traced
```

## CLI

```bash
watchdog list                      # list recent sessions
watchdog show <session_id>         # print full trace
watchdog replay <session_id>       # interactive step-by-step replay
watchdog diff <id_a> <id_b>        # cross-run comparison
watchdog anomalies                 # list detected anomalies
watchdog export <session_id>       # export to JSON / CSV
watchdog graph <session_id>        # export DAG
watchdog serve                     # launch local web UI on :8910
watchdog purge --older-than 30d    # clean old sessions
watchdog config                    # view / edit config
```

## Web UI

```bash
watchdog serve
# open http://localhost:8910
```

## License

MIT
