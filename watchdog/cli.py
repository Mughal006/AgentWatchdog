"""AgentWatchdog command-line interface (Typer)."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import runpy
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.json import JSON
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

from watchdog.analysis.graph import build_graph, diff_sessions
from watchdog.analysis.replay import Replay, render_diff_text
from watchdog.config import get_config, reset_config
from watchdog.storage import db

app = typer.Typer(
    name="watchdog",
    help="Local-first observability and debugging for AI agents.",
    no_args_is_help=True,
    add_completion=False,
)

console = Console()


def _resolve_session_id(prefix: str) -> str:
    """Accept either a full UUID or a unique short prefix."""
    sess = db.find_session_by_prefix(prefix)
    if sess is None:
        console.print(f"[red]No session found for {prefix!r}[/red]")
        raise typer.Exit(code=1)
    return sess.id


def _short(s: str | None, n: int = 8) -> str:
    return (s or "")[:n]


def _fmt_cost(c: float) -> str:
    return f"${c:.4f}"


def _fmt_tokens(t: int) -> str:
    return f"{t:,}"


# ---------- run ----------

@app.command("run")
def run_cmd(
    script: Path = typer.Argument(..., exists=True, readable=True,
                                  help="Python script to run with tracing enabled."),
    autopatch: bool = typer.Option(True, "--autopatch/--no-autopatch",
                                   help="Auto-patch Anthropic / OpenAI clients."),
    name: Optional[str] = typer.Option(None, "--name", help="Session name."),
):
    """Run a Python script with full tracing enabled."""
    from watchdog.sdk.autopatch import autopatch as _autopatch
    from watchdog.sdk.trace import session as _session

    if autopatch:
        result = _autopatch()
        console.print(f"[dim]Autopatch: {result}[/dim]")

    sys.argv = [str(script)] + sys.argv[2:]
    sys.path.insert(0, str(script.parent.resolve()))

    with _session(name=name or script.stem):
        try:
            runpy.run_path(str(script), run_name="__main__")
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001
            console.print(f"[red]Script raised:[/red] {type(e).__name__}: {e}")
            raise typer.Exit(code=1)
    console.print("[green]Done.[/green] Run [bold]watchdog list[/bold] to see captured sessions.")


# ---------- list ----------

@app.command("list")
def list_cmd(limit: int = typer.Option(20, "--limit", "-n")):
    """List recent sessions."""
    sessions = db.list_sessions(limit=limit)
    if not sessions:
        console.print("[dim]No sessions yet.[/dim]")
        return
    table = Table(show_header=True, header_style="bold")
    table.add_column("ID")
    table.add_column("Name")
    table.add_column("Started", style="dim")
    table.add_column("Steps", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Cost", justify="right")
    table.add_column("Anomalies", justify="right")
    for s in sessions:
        anom = f"[red]{s.anomaly_count}[/red]" if s.anomaly_count else "0"
        table.add_row(
            _short(s.id, 8),
            s.name or "-",
            s.started_at.replace("T", " ")[:19],
            str(s.step_count),
            _fmt_tokens(s.total_tokens),
            _fmt_cost(s.total_cost_usd),
            anom,
        )
    console.print(table)


# ---------- show ----------

@app.command("show")
def show_cmd(session_id: str):
    """Print full session trace to terminal."""
    sid = _resolve_session_id(session_id)
    sess = db.get_session(sid)
    if not sess:
        raise typer.Exit(code=1)
    steps = db.list_steps(sid)
    anomalies = db.list_anomalies(sid)

    header = (
        f"[bold]{sess.name or 'session'}[/bold]  "
        f"[dim]{sess.id}[/dim]\n"
        f"started: {sess.started_at}\n"
        f"steps: {sess.step_count}   "
        f"tokens: {_fmt_tokens(sess.total_tokens)}   "
        f"cost: {_fmt_cost(sess.total_cost_usd)}   "
        f"anomalies: {sess.anomaly_count}"
    )
    console.print(Panel(header, title="Session"))

    table = Table(show_header=True, header_style="bold")
    table.add_column("#", justify="right")
    table.add_column("Time", style="dim")
    table.add_column("Function / Model")
    table.add_column("Latency", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Cost", justify="right")
    table.add_column("Status")
    for i, s in enumerate(steps):
        label = s.function_name or s.model or "-"
        if s.model and s.function_name and s.model != s.function_name:
            label = f"{s.function_name} → {s.model}"
        status = "[red]error[/red]" if s.error else "ok"
        table.add_row(
            str(i),
            s.timestamp.split("T")[1][:8] if "T" in s.timestamp else s.timestamp,
            label,
            f"{s.latency_ms:.0f}ms",
            _fmt_tokens(s.total_tokens),
            _fmt_cost(s.cost_usd),
            status,
        )
    console.print(table)

    if anomalies:
        console.print()
        atab = Table(title="Anomalies", show_header=True, header_style="bold red")
        atab.add_column("Rule")
        atab.add_column("Severity")
        atab.add_column("Message")
        for a in anomalies:
            atab.add_row(a.rule, a.severity, a.message)
        console.print(atab)


# ---------- replay ----------

@app.command("replay")
def replay_cmd(
    session_id: str,
    auto: bool = typer.Option(False, "--auto", help="Auto-advance through steps."),
    speed: float = typer.Option(1.0, "--speed", help="Auto-advance speed multiplier."),
    branch: bool = typer.Option(False, "--branch", help="Fork session at --from-step."),
    from_step: int = typer.Option(0, "--from-step", help="Step index to branch from."),
):
    """Step-by-step replay of a past session."""
    sid = _resolve_session_id(session_id)
    if branch:
        from watchdog.analysis.replay import fork_session

        new_sid = fork_session(sid, from_step)
        console.print(f"[green]Forked session at step {from_step}[/green] → {new_sid}")
        return

    replay = Replay(sid)
    rsteps = replay.steps_with_diffs()
    if not rsteps:
        console.print("[dim]No steps to replay.[/dim]")
        return

    if auto:
        import time as _time

        delay = max(0.05, 1.0 / max(speed, 0.001))
        for rs in rsteps:
            _print_replay_step(rs, total=len(rsteps))
            _time.sleep(delay)
        return

    idx = 0
    while True:
        _print_replay_step(rsteps[idx], total=len(rsteps))
        try:
            cmd = Prompt.ask(
                "[bold]([n]ext / [p]rev / [g]oto # / [q]uit)[/bold]",
                default="n",
            ).strip().lower()
        except (KeyboardInterrupt, EOFError):
            console.print()
            break
        if cmd in ("q", "quit", "exit"):
            break
        if cmd in ("n", "next", ""):
            if idx + 1 < len(rsteps):
                idx += 1
            else:
                console.print("[dim](end of session)[/dim]")
        elif cmd in ("p", "prev"):
            idx = max(0, idx - 1)
        elif cmd.startswith("g"):
            try:
                target = int(cmd.split()[-1])
                if 0 <= target < len(rsteps):
                    idx = target
                else:
                    console.print("[red]out of range[/red]")
            except (ValueError, IndexError):
                console.print("[red]usage: g <index>[/red]")


def _print_replay_step(rs, *, total: int) -> None:
    s = rs.step
    head = (
        f"[bold]Step {rs.index + 1}/{total}[/bold]  "
        f"[dim]{_short(s.id, 8)}[/dim]  "
        f"{s.timestamp}\n"
        f"function: {s.function_name or '-'}    "
        f"model: {s.model or '-'}    "
        f"latency: {s.latency_ms:.0f}ms    "
        f"tokens: {_fmt_tokens(s.total_tokens)}    "
        f"cost: {_fmt_cost(s.cost_usd)}"
    )
    console.print(Panel(head, title="Step"))
    if s.prompt:
        console.print("[dim]Prompt:[/dim]")
        console.print(JSON(json.dumps(s.prompt, default=str)))
    if s.response:
        console.print("[dim]Response:[/dim]")
        console.print(JSON(json.dumps(s.response, default=str)))
    if s.error:
        console.print(f"[red]Error:[/red] {s.error}")
    console.print(Panel(render_diff_text(rs.diff), title="State diff", border_style="dim"))


# ---------- diff ----------

@app.command("diff")
def diff_cmd(id_a: str, id_b: str):
    """Cross-run comparison of two sessions."""
    sa = _resolve_session_id(id_a)
    sb = _resolve_session_id(id_b)
    d = diff_sessions(sa, sb)

    console.print(Panel(
        f"[bold]A:[/bold] {sa}\n[bold]B:[/bold] {sb}",
        title="Diff",
    ))
    table = Table(show_header=True, header_style="bold")
    table.add_column("#", justify="right")
    table.add_column("A")
    table.add_column("B")
    n = max(len(d.structure_a), len(d.structure_b))
    for i in range(n):
        a = d.structure_a[i] if i < len(d.structure_a) else "-"
        b = d.structure_b[i] if i < len(d.structure_b) else "-"
        match = a == b
        table.add_row(
            str(i),
            f"[green]{a}[/green]" if match else f"[red]{a}[/red]",
            f"[green]{b}[/green]" if match else f"[red]{b}[/red]",
        )
    console.print(table)
    console.print(f"only in A: {d.only_in_a}")
    console.print(f"only in B: {d.only_in_b}")


# ---------- anomalies ----------

@app.command("anomalies")
def anomalies_cmd(session_id: Optional[str] = typer.Argument(None)):
    """List detected anomalies, optionally filtered to one session."""
    sid = _resolve_session_id(session_id) if session_id else None
    items = db.list_anomalies(sid)
    if not items:
        console.print("[dim]No anomalies recorded.[/dim]")
        return
    table = Table(show_header=True, header_style="bold red")
    table.add_column("Session", style="dim")
    table.add_column("When", style="dim")
    table.add_column("Rule")
    table.add_column("Severity")
    table.add_column("Message")
    for a in items:
        sev_colour = {"high": "red", "medium": "yellow", "low": "blue"}.get(a.severity, "white")
        table.add_row(
            _short(a.session_id, 8),
            a.fired_at.replace("T", " ")[:19],
            a.rule,
            f"[{sev_colour}]{a.severity}[/{sev_colour}]",
            a.message,
        )
    console.print(table)


# ---------- export ----------

@app.command("export")
def export_cmd(
    session_id: str,
    format: str = typer.Option("json", "--format", "-f", help="json or csv."),
    output: Optional[Path] = typer.Option(None, "--output", "-o"),
):
    """Export a session to JSON or CSV."""
    sid = _resolve_session_id(session_id)
    sess = db.get_session(sid)
    if not sess:
        raise typer.Exit(code=1)
    steps = db.list_steps(sid)
    tool_calls_by_step = {s.id: db.list_tool_calls(s.id) for s in steps}
    anomalies = db.list_anomalies(sid)

    if format == "json":
        payload = {
            "session": sess.__dict__,
            "steps": [s.__dict__ for s in steps],
            "tool_calls": {sid: [tc.__dict__ for tc in tcs]
                           for sid, tcs in tool_calls_by_step.items()},
            "anomalies": [a.__dict__ for a in anomalies],
        }
        text = json.dumps(payload, indent=2, default=str)
    elif format == "csv":
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["step_id", "parent_id", "timestamp", "function_name",
                    "model", "provider", "latency_ms", "prompt_tokens",
                    "completion_tokens", "total_tokens", "cost_usd", "error"])
        for s in steps:
            w.writerow([s.id, s.parent_id, s.timestamp, s.function_name,
                        s.model, s.provider, s.latency_ms, s.prompt_tokens,
                        s.completion_tokens, s.total_tokens, s.cost_usd, s.error])
        text = buf.getvalue()
    else:
        console.print("[red]Unsupported format. Use json or csv.[/red]")
        raise typer.Exit(code=2)

    if output is None:
        sys.stdout.write(text)
        if not text.endswith("\n"):
            sys.stdout.write("\n")
    else:
        output.write_text(text)
        console.print(f"[green]Exported to {output}[/green]")


# ---------- graph ----------

@app.command("graph")
def graph_cmd(
    session_id: str,
    format: str = typer.Option("json", "--format", "-f", help="json or dot."),
    output: Optional[Path] = typer.Option(None, "--output", "-o"),
):
    """Export a session trace as JSON or DOT graph."""
    sid = _resolve_session_id(session_id)
    g = build_graph(sid)
    if format == "json":
        text = json.dumps(g.to_dict(), indent=2, default=str)
    elif format == "dot":
        text = g.to_dot()
    else:
        console.print("[red]Unsupported format. Use json or dot.[/red]")
        raise typer.Exit(code=2)
    if output is None:
        sys.stdout.write(text + "\n")
    else:
        output.write_text(text)
        console.print(f"[green]Wrote {output}[/green]")


# ---------- serve ----------

@app.command("serve")
def serve_cmd(
    host: str = typer.Option(None, "--host", "-h"),
    port: int = typer.Option(None, "--port", "-p"),
    reload: bool = typer.Option(False, "--reload"),
):
    """Launch the local web UI."""
    cfg = get_config()
    bind_host = host or cfg.server_host
    bind_port = port or cfg.server_port

    import uvicorn

    console.print(
        f"[green]AgentWatchdog UI on http://{bind_host}:{bind_port}[/green]"
    )
    uvicorn.run(
        "watchdog.api.server:app",
        host=bind_host,
        port=bind_port,
        reload=reload,
        log_level="info",
    )


# ---------- purge ----------

_DUR_RE = re.compile(r"^(\d+)([dhm]?)$")


def _parse_duration_days(s: str) -> int:
    m = _DUR_RE.match(s.strip().lower())
    if not m:
        raise typer.BadParameter(f"Invalid duration: {s}")
    n = int(m.group(1))
    unit = m.group(2) or "d"
    if unit == "d":
        return n
    if unit == "h":
        return max(1, n // 24)
    if unit == "m":
        return max(1, n // (24 * 60))
    return n


@app.command("purge")
def purge_cmd(
    older_than: str = typer.Option("30d", "--older-than"),
    yes: bool = typer.Option(False, "--yes", "-y"),
):
    """Delete old sessions."""
    days = _parse_duration_days(older_than)
    if not yes:
        confirm = Prompt.ask(
            f"[red]Purge sessions older than {days} days?[/red] (yes/no)",
            default="no",
        )
        if confirm.strip().lower() not in ("yes", "y"):
            console.print("[dim]Aborted.[/dim]")
            raise typer.Exit()
    n = db.purge_older_than(days)
    console.print(f"[green]Deleted {n} session(s).[/green]")


# ---------- config ----------

@app.command("config")
def config_cmd(
    key: Optional[str] = typer.Argument(None),
    value: Optional[str] = typer.Argument(None),
):
    """View or edit configuration.

    No args: print full config.
    KEY: print one value.
    KEY VALUE: set and persist.
    """
    cfg = get_config()
    if key is None:
        console.print(JSON(json.dumps(cfg.to_dict(), default=str)))
        return
    if value is None:
        d = cfg.to_dict()
        if key not in d:
            console.print(f"[red]Unknown key:[/red] {key}")
            raise typer.Exit(code=1)
        console.print(d[key])
        return

    # set
    if not hasattr(cfg, key):
        console.print(f"[red]Unknown key:[/red] {key}")
        raise typer.Exit(code=1)
    current = getattr(cfg, key)
    if isinstance(current, bool):
        new_val: object = value.lower() in ("1", "true", "yes")
    elif isinstance(current, int):
        new_val = int(value)
    elif isinstance(current, float):
        new_val = float(value)
    else:
        new_val = value
    setattr(cfg, key, new_val)
    cfg.save()
    reset_config()
    console.print(f"[green]Set {key} = {new_val}[/green]")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
