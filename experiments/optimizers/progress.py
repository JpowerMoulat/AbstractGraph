"""Live progress and running cost for any optimizer that evaluates whole queries through benchmarks.core.evaluate (SCOPE, LLMSelector, random search, a fixed assignment).

    tracker = Tracker(budget=5.0)                                   # USD; None shows the spend alone
    results = tracker.evaluate(benchmark, queries, assignment, "candidate 3")
    tracker.log("candidate 3 rejected")                             # prints above the bar
    if tracker.over_budget(): ...
    tracker.close()

Every optimizer draws this same bar, so they all show the same line: the running batch's queries done, the spend so far against the budget, the elapsed time and an estimate of the batch's time left, the LLM calls made, the queries served from the optimizer's own cache, and a label. Outside a terminal it prints each label once instead of redrawing."""
from __future__ import annotations

import io
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence

from benchmarks.core import Benchmark, Query, QueryResult, evaluate

BAR_WIDTH = 20


def clock(seconds):  # 75 -> "1:15"
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


@dataclass
class Progress:  # The running batch: `done` of `total` queries, and the calls, spend and cache hits of the whole run
    label: str
    done: int
    total: int
    calls: int
    price: float
    hits: int


class ProgressBar:  # One redrawn line in a terminal; `log` prints above it. Outside a terminal it prints each label once
    def __init__(self, max_price=None, stream=None):
        self.max_price = max_price
        self.stream = stream or sys.stdout
        self.live = self.stream.isatty()
        self.started = time.monotonic()
        self.label = None
        self.phase_started = self.started
        self.line = ""

    def update(self, p):  # Redraws the bar for anything with Progress's fields
        if p.label != self.label:
            self.label = p.label
            self.phase_started = time.monotonic()
            if not self.live:
                print(f"{p.label} ...", file=self.stream, flush=True)
        if not self.live:
            return
        now = time.monotonic()
        filled = BAR_WIDTH * p.done // max(1, p.total)
        spend = f"${p.price:.2f}" + (f"/${self.max_price:.2f}" if self.max_price is not None else "")
        left = f", ~{clock((now - self.phase_started) * (p.total - p.done) / p.done)} left" if 0 < p.done < p.total else ""
        self.line = f"[{'#' * filled}{'.' * (BAR_WIDTH - filled)}] {p.done}/{p.total} | {spend} | {clock(now - self.started)}{left} | {p.calls} calls, {p.hits} cached | {p.label}"
        self._draw()

    def log(self, message):  # Prints a line above the bar
        if self.live:
            self.stream.write("\r\033[K")
        print(message, file=self.stream, flush=True)
        if self.live:
            self._draw()

    def close(self):  # Clears the bar
        if self.live:
            self.stream.write("\r\033[K")
            self.stream.flush()
        self.line = ""

    def _draw(self):  # Cut to the terminal's width, because a wrapped line cannot be redrawn in place
        width = shutil.get_terminal_size().columns
        self.stream.write("\r\033[K" + self.line[:width - 1])
        self.stream.flush()


class PrintCapture(io.TextIOBase):
    """Stands in for stdout around an optimizer's own prints: every line goes to the run log unchanged, and lines starting with one of `shown` also appear above the bar, passed through `display` if given, and never twice in a row with the same text; `display` may return None to hide a line from the screen."""

    def __init__(self, run, tracker, shown=(), display=None, on_line=None):  # `on_line` sees every line, for an adapter that needs to know what the optimizer said, such as why it stopped
        self.run, self.tracker, self.shown, self.display, self.on_line, self.pending, self.last = run, tracker, tuple(shown), display, on_line, "", None

    def write(self, text: str) -> int:
        self.pending += text
        *lines, self.pending = self.pending.split("\n")
        for line in filter(str.strip, lines):
            self.run.event("message", text=line)
            if self.on_line:
                self.on_line(line)
            if self.shown and line.startswith(self.shown):
                shown = self.display(line) if self.display else line
                if shown is not None and shown != self.last:
                    self.last = shown
                    self.tracker.log(shown)
        return len(text)


class Tracker:
    """Running totals of one optimizer run, and the bar that shows them. `spent` counts only new calls; results an optimizer takes from its own cache are reported with `cached`, which costs nothing."""

    def __init__(self, budget: float | None = None, stream=None, spent_before: float = 0.0):  # `spent_before` is what earlier attempts of a resumed run billed; the bar and the budget include it
        self.budget = budget
        self.spent_before = spent_before
        self.bar = ProgressBar(max_price=budget, stream=stream)
        self.spent = 0.0  # USD of new calls
        self.calls = 0  # new LLM calls, retries included
        self.queries = 0  # queries run with new calls
        self.hits = 0  # queries served from the optimizer's own cache
        self.errors = 0  # queries whose calls failed
        self._lock = threading.Lock()

    def evaluate(self, benchmark: Benchmark, queries: Sequence[Query], assignment: Dict[str, str], label: str, workers: int | None = None, cached: int = 0, after: Callable[[QueryResult], None] | None = None) -> List[QueryResult]:
        """benchmarks.core.evaluate with the bar following each query. `cached` is how many queries of this batch the optimizer already had results for and is not running again; they count as done and as cache hits. `after` is called with each new result once the totals include it."""
        total = len(queries) + cached
        done = cached
        with self._lock:
            self.hits += cached
        self._show(label, done, total)

        def on_result(result: QueryResult) -> None:
            nonlocal done
            with self._lock:
                done += 1
                self.spent += result.cost
                self.calls += result.calls
                self.queries += 1
                self.errors += result.error is not None
            if after is not None:
                after(result)
            self._show(label, done, total)

        kwargs = {} if workers is None else {"workers": workers}
        return evaluate(benchmark, queries, assignment, on_result=on_result, **kwargs)

    def record_call(self, cost: float) -> None:  # One new LLM call, for optimizers that work call by call
        with self._lock:
            self.spent += cost
            self.calls += 1

    def task_done(self, label: str, done: int, total: int, cached: bool) -> None:  # One finished unit of work, for optimizers that work call by call
        with self._lock:
            self.queries += not cached
            self.hits += cached
        self._show(label, done, total)

    def over_budget(self) -> bool:  # True once the spend has passed the budget; never without one
        return self.budget is not None and self.spent_before + self.spent > self.budget

    def log(self, message: str) -> None:  # A line above the bar
        self.bar.log(message)

    def close(self) -> None:  # Clears the bar; call before printing the final summary
        self.bar.close()

    def summary(self) -> str:
        return f"New spend in USD: {self.spent:.4f} over {self.calls} calls on {self.queries} queries" + (f", {self.hits} queries from the cache" if self.hits else "") + (f", {self.errors} failed" if self.errors else "") + "."

    def _show(self, label: str, done: int, total: int) -> None:
        with self._lock:
            progress = Progress(label, done, total, self.calls, self.spent_before + self.spent, self.hits)
            self.bar.update(progress)
