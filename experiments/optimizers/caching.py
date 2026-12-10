"""Where each optimizer (a "system") keeps its caches, and the life of one run's cache.

Each system has its own folder, results/<system>/, and no system reads another's:

- estimates.sqlite persists across runs. It holds estimates, such as Ebocs's load estimates and measured costs, under keys that name the settings they were made with, so running the same system with the same settings never estimates again. Systems without estimates (SCOPE, LLMSelector, LLAMBO) have none.
- runs/<run id>.sqlite holds the results made during one run, for the run's own reuse. The run id is a hash of the benchmark, split, queries and settings, so the identical command finds an unfinished run and resumes it after a crash. When the run concludes, its file is deleted, so no later run can reuse it.

Cost is what is billed: tokens actually paid for. A cache hit costs nothing. A resumed run adds what its earlier attempts billed, kept beside its cache in runs/<run id>.billed.json, so the reported cost is that of the whole run."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

from benchmarks.core import EXPERIMENTS, Benchmark, Query, QueryResult

RESULTS = EXPERIMENTS / "results"


def result_path(system: str, name: str, seed: int) -> Path:  # Where a system saves the result of one run; each seed has its own file, so repeats do not overwrite each other
    return RESULTS / system / f"{name}_seed{seed}_result.json"


def settings_key(**settings: Any) -> str:  # A short stable hash of named settings, for run ids and estimate keys
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:16]


class RunStore:
    """The cache file of one run of one system, and what that run has billed so far, over all its attempts."""

    def __init__(self, system: str, run_id: str, fresh: bool = False):
        self.folder = RESULTS / system
        self.runs = self.folder / "runs"
        self.runs.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.cache_path = self.runs / f"{run_id}.sqlite"
        self.billed_path = self.runs / f"{run_id}.billed.json"
        if fresh:
            self.discard()
        self.resumed = self.cache_path.exists() or self.billed_path.exists()
        self.before: Dict[str, float] = json.loads(self.billed_path.read_text()) if self.billed_path.exists() else {}  # USD per item billed by earlier attempts of this run
        self.attempts = int(self.before.pop("attempts", 0)) + 1

    @property
    def estimates_path(self) -> Path:  # The system's persistent estimates; never deleted by a run
        return self.folder / "estimates.sqlite"

    def billed_before(self, item: str) -> float:
        return self.before.get(item, 0.0)

    def save_billed(self, this_attempt: Dict[str, float]) -> Dict[str, float]:  # Records earlier attempts plus this one, so a crash right after loses nothing; returns the totals
        totals = {item: self.before.get(item, 0.0) + this_attempt.get(item, 0.0) for item in set(self.before) | set(this_attempt)}
        tmp = self.billed_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({**totals, "attempts": self.attempts}))
        os.replace(tmp, self.billed_path)  # atomic, so a crash mid-write cannot leave a broken file
        return totals

    def conclude(self) -> None:  # The run is over: its cache must never be reused
        self.discard()

    def discard(self) -> None:
        for path in (self.cache_path, self.billed_path):
            path.unlink(missing_ok=True)


class ResultCache:
    """Whole-query results of one run, keyed by assignment and query, in the run's own file: for systems that evaluate whole queries (SCOPE, LLMSelector, the reference run). Only results without an error are kept, so a query whose calls failed runs again on resume. The benchmark's version is not in the key, because the run id already holds it."""

    def __init__(self, path: Path):
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS results (key TEXT PRIMARY KEY, data TEXT)")
        self._db.commit()
        self._lock = threading.Lock()

    @staticmethod
    def key(assignment: Dict[str, str], query_id: str) -> str:
        return hashlib.sha256(json.dumps([sorted(assignment.items()), query_id]).encode()).hexdigest()

    def get(self, assignment: Dict[str, str], query_id: str) -> QueryResult | None:
        with self._lock:
            row = self._db.execute("SELECT data FROM results WHERE key = ?", (self.key(assignment, query_id),)).fetchone()
        return QueryResult(**json.loads(row[0])) if row else None

    def put(self, assignment: Dict[str, str], result: QueryResult) -> None:
        if result.error is not None:
            return
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO results VALUES (?, ?)", (self.key(assignment, result.query_id), json.dumps(asdict(result))))
            self._db.commit()

    def close(self) -> None:
        self._db.close()


class CallStore:
    """Single LLM calls of one run, by key, for systems that reuse calls rather than whole queries. Kept in memory, and also in the run's file when `path` is given. `once` runs a missing call exactly once, even when several threads ask for it together, so nothing is paid for twice."""

    def __init__(self, path: Path | None = None):
        self._memory: Dict[str, Dict[str, Any]] = {}
        self._keys: Dict[str, threading.Lock] = {}
        self._lock = threading.Lock()
        self._db = None
        if path is not None:
            self._db = sqlite3.connect(str(path), check_same_thread=False)
            self._db.execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, data TEXT)")
            self._db.commit()

    def get(self, key: str) -> Dict[str, Any] | None:
        with self._lock:
            value = self._memory.get(key)
            if value is None and self._db is not None:
                row = self._db.execute("SELECT data FROM calls WHERE key = ?", (key,)).fetchone()
                if row:
                    value = self._memory[key] = json.loads(row[0])
            return value

    def once(self, key: str, compute: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
        with self._lock:
            key_lock = self._keys.setdefault(key, threading.Lock())
        with key_lock:
            value = self.get(key)
            if value is None:
                value = compute()
                with self._lock:
                    self._memory[key] = value
                    if self._db is not None:
                        self._db.execute("INSERT OR REPLACE INTO calls VALUES (?, ?)", (key, json.dumps(value)))
                        self._db.commit()
            return value

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None


def evaluate_cached(tracker, cache: ResultCache | None, benchmark: Benchmark, queries: Sequence[Query], assignment: Dict[str, str], label: str, workers: int | None = None, on_new: Callable[[QueryResult], None] | None = None) -> List[QueryResult]:
    """Evaluates through a Tracker, taking the queries this run already has results for from its ResultCache for free. New results are cached as they finish, then passed to `on_new`, for example to save what has been billed. The results are in the order of `queries`."""
    found = {q.id: cache.get(assignment, q.id) for q in queries} if cache is not None else {}
    todo = [q for q in queries if found.get(q.id) is None]

    def after(result: QueryResult) -> None:
        if cache is not None:
            cache.put(assignment, result)
        if on_new is not None:
            on_new(result)

    new = {r.query_id: r for r in tracker.evaluate(benchmark, todo, assignment, label, workers=workers, cached=len(queries) - len(todo), after=after)}
    return [found.get(q.id) or new[q.id] for q in queries]
