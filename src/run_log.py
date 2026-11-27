"""Run logs for every system built on AbstractGraph: one JSON Lines file per run, one event per line, flushed as it happens, so a run that crashes or is stopped still leaves everything up to that point.

    with ag.run_log.start_run("my_system", "my_benchmark", "logs", prices=POOL, args=vars(args)) as run:
        ...                                   # every call through abstract_graph.LLM is logged by itself
        run.set_phase("test 3")               # tags the calls that follow
        run.event("message", text="...")      # anything else a system wants to record

Events: run_start (system, benchmark, machine, settings, code fingerprint), phase, llm_call (model, tags, tokens, cost, latency, stop reason, prompt and reply), any event a system adds, and run_end (status, duration, totals). `read` and `totals` load a log back for analysis."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import sys
import threading
import time
import traceback
import uuid
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List

_active: "RunLog | None" = None  # the open run; one per process, so worker threads log to it without being handed it


def _jsonable(x: Any) -> Any:  # Fallback for json.dumps: dataclasses as dicts, sets as lists, anything else as text
    if is_dataclass(x) and not isinstance(x, type):
        return asdict(x)
    if isinstance(x, (set, frozenset)):
        return sorted(x, key=str)
    return str(x)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _describe(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


def fingerprint(*paths: str | Path) -> Dict[str, str]:  # A short hash of each file, or of every .py file in a folder, so a log says which code produced it without version control
    out = {}
    for path in map(Path, paths):
        files = sorted(f for f in path.rglob("*.py") if "__pycache__" not in f.parts) if path.is_dir() else [path]
        h = hashlib.sha256()
        for f in files:
            h.update(str(f.relative_to(path) if path.is_dir() else f.name).encode())
            h.update(f.read_bytes())
        out[path.name] = h.hexdigest()[:12]
    return out


class RunLog:
    def __init__(self, system: str, benchmark: str, directory: str | Path = "logs", prices: Dict[str, Any] | None = None, text: bool = True, **meta: Any):  # `prices` maps model names to objects with price_in and price_out (USD per 1M tokens), so each call's cost is logged; `text` False leaves prompts and replies out
        self.system, self.benchmark = system, benchmark
        self.prices = {name: (m.price_in, m.price_out, getattr(m, "vendor", None)) for name, m in (prices or {}).items()}
        self.text = text
        self.dry_run = bool(os.getenv("MSP_DRY_RUN"))
        self.started = time.monotonic()
        self.id = f"{system}_{benchmark}_{datetime.now().strftime('%Y%m%d-%H%M%S')}_{uuid.uuid4().hex[:6]}" + ("_dry" if self.dry_run else "")
        Path(directory).mkdir(parents=True, exist_ok=True)
        self.path = Path(directory) / f"{self.id}.jsonl"
        self.phase: str | None = None
        self.closed = False
        self._file = open(self.path, "a", encoding="utf-8")
        self._lock = threading.Lock()
        self._calls: List[Dict[str, Any]] = []  # each call without its text, for the totals at the end
        self.event("run_start", system=system, benchmark=benchmark, dry_run=self.dry_run, host=socket.gethostname(), platform=platform.platform(), python=sys.version.split()[0], pid=os.getpid(), cwd=os.getcwd(), argv=sys.argv, **meta)

    def event(self, kind: str, /, **fields: Any) -> None:  # Writes one event; does nothing once the run is closed, so a late worker thread cannot fail on it. Positional-only, so a field may itself be called "kind"
        record = {"event": kind, "time": _now(), "elapsed_s": round(time.monotonic() - self.started, 3), "run": self.id, **fields}
        line = json.dumps(record, default=_jsonable, ensure_ascii=False)
        with self._lock:
            if self._file.closed:
                return
            self._file.write(line + "\n")
            self._file.flush()

    def set_phase(self, label: str, /, **counters: Any) -> None:  # Tags the calls that follow with `label`, and logs a phase event when it changes, with any running counters the system passes
        with self._lock:
            if label == self.phase:
                return
            self.phase = label
        self.event("phase", label=label, **counters)

    def llm_call(self, model: str, /, *, input_tokens: int = 0, output_tokens: int = 0, latency_s: float | None = None, tags: Dict[str, Any] | None = None, error: BaseException | None = None, stop_reason: str | None = None, details: Dict[str, Any] | None = None, system_prompt: str | None = None, prompt: str | None = None, response: str | None = None, **extra: Any) -> None:  # One model call; abstract_graph.LLM logs its own, and a system with its own client can call this directly
        price_in, price_out, vendor = self.prices.get(model, (None, None, None))
        cost = None if price_in is None else (input_tokens * price_in + output_tokens * price_out) / 1e6
        fields = {**(tags or {}), "model": model, "vendor": vendor, "phase": self.phase, "input_tokens": input_tokens, "output_tokens": output_tokens, "cost_usd": cost, "latency_s": None if latency_s is None else round(latency_s, 3), "stop_reason": stop_reason, "error": None if error is None else _describe(error), **(details or {}), **extra}
        with self._lock:
            self._calls.append({"event": "llm_call", **fields})
        if self.text:
            fields.update(system_prompt=system_prompt, prompt=prompt, response=response)
        self.event("llm_call", **fields)

    def close(self, status: str = "ok", error: BaseException | None = None) -> None:  # Logs run_end with the totals of every call in the run
        if self.closed:
            return
        self.closed = True
        with self._lock:
            calls = list(self._calls)
        fields: Dict[str, Any] = {"status": status, "duration_s": round(time.monotonic() - self.started, 3), "totals": totals(calls)}
        if error is not None:
            fields["error"] = _describe(error)
            fields["traceback"] = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        self.event("run_end", **fields)
        with self._lock:
            self._file.close()
        global _active
        if _active is self:
            _active = None

    def __enter__(self) -> "RunLog":
        return self

    def __exit__(self, kind, error, tb) -> bool:  # Logs how the run ended, and lets any exception through
        self.close("ok" if kind is None else "interrupted" if issubclass(kind, KeyboardInterrupt) else "error", error)
        return False


def start_run(system: str, benchmark: str, directory: str | Path = "logs", prices: Dict[str, Any] | None = None, text: bool = True, **meta: Any) -> RunLog:  # Opens a run's log and makes it the one calls are logged to; use it in a `with`, so the end is logged even when the run fails
    global _active
    if _active is not None and not _active.closed:
        raise RuntimeError(f"Run {_active.id} is still open; close it before starting another")
    _active = RunLog(system, benchmark, directory, prices, text, **meta)
    return _active


def active() -> RunLog | None:
    return _active


def event(kind: str, /, **fields: Any) -> None:  # Logs to the open run; without one it does nothing, so code that logs also runs without a run log
    if _active is not None:
        _active.event(kind, **fields)


def set_phase(label: str, /, **counters: Any) -> None:
    if _active is not None:
        _active.set_phase(label, **counters)


def llm_call(model: str, /, **fields: Any) -> None:
    if _active is not None:
        _active.llm_call(model, **fields)


def read(path: str | Path) -> List[Dict[str, Any]]:  # Every event of a log, in order; a line cut off by a crash is skipped
    events = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


def totals(events: Iterable[Dict[str, Any]]) -> Dict[str, Any]:  # Calls, errors, tokens, cost and summed call time of the llm_call events, overall and per model, node, role and phase; works on a log that never reached run_end
    def new() -> Dict[str, Any]:
        return {"calls": 0, "errors": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "call_seconds": 0.0}

    def add(bucket: Dict[str, Any], e: Dict[str, Any]) -> None:
        bucket["calls"] += 1
        bucket["errors"] += e.get("error") is not None
        bucket["input_tokens"] += e.get("input_tokens") or 0
        bucket["output_tokens"] += e.get("output_tokens") or 0
        bucket["cost_usd"] += e.get("cost_usd") or 0.0
        bucket["call_seconds"] += e.get("latency_s") or 0.0

    groups = {"by_model": "model", "by_node": "node", "by_role": "role", "by_phase": "phase"}
    out = {**new(), "unpriced_calls": 0, **{key: {} for key in groups}}
    for e in events:
        if e.get("event") != "llm_call":
            continue
        add(out, e)
        out["unpriced_calls"] += e.get("cost_usd") is None
        for key, name in groups.items():
            if e.get(name) is not None:
                add(out[key].setdefault(e[name], new()), e)
    return out
