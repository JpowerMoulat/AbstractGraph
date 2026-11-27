"""What every benchmark provides, whichever optimizer runs it, and the code that runs a benchmark for any optimizer.

A benchmark is a fixed pipeline of LLM modules plus a dataset and a scoring rule. An optimizer chooses one model per module (an assignment such as {"schema_linking": "gpt-5-mini", ...}) and learns how accurate and how costly that choice is. Optimizers see only this file's interface:

- Benchmark.modules: the modules to assign models to, in the order they run, each with the modules whose outputs it reads.
- Benchmark.queries(split, n): the queries, in a fixed shuffled order.
- run_module(): one module on one query with one model, for optimizers that work module by module (Ebocs).
- run_query() and evaluate(): whole queries under an assignment, for optimizers that work query by query (SCOPE, random search, Bayesian optimisation).

Each module is a short chain of AbstractGraph nodes, FuncNodes that build the prompt or parse the reply around one LLMNode named after the module; the module's output is the state slot of the same name. A module sees only the query's input and the outputs of the modules it declares, so every optimizer runs exactly the same pipeline."""
from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import abstract_graph as ag
import settings

EXPERIMENTS = Path(__file__).resolve().parent.parent
DATA = EXPERIMENTS / "data"  # filled by fetch_data.py
PROMPTS = Path(__file__).resolve().parent / "prompts"
POOL = {m.name: m for m in settings.MODELS}  # prices for every model an assignment may use
SEED = 2026  # the default shuffle; a query keeps its place when n grows, so cached calls are reused


@dataclass(frozen=True)
class Module:
    """One LLM step an optimizer assigns a model to. `inputs` are the earlier modules whose outputs it reads."""
    name: str
    description: str = ""
    inputs: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Query:
    """One query. `id` must be unique and stable, as caches are keyed by it. `input` is a dict of named slots for the prompts, or a plain string, which modules read as "question"."""
    id: str
    input: Any
    expected: Any = None


@dataclass
class QueryResult:
    """One query run under one assignment."""
    query_id: str
    output: str  # the last module's output
    correct: bool
    cost: float  # USD, from the token counts of every call, retries included
    latency: float  # seconds, wall clock, all modules
    cost_by_module: Dict[str, float] = field(default_factory=dict)
    outputs: Dict[str, str] = field(default_factory=dict)  # every module's output
    error: str | None = None  # set when a call failed; the query then counts as wrong
    calls: int = 0  # LLM calls made, retries included


@dataclass(frozen=True)
class Benchmark:
    """A pipeline, its data and its scoring rule. See the module docstring."""
    name: str
    description: str
    modules: Sequence[Module]
    stages: Dict[str, List[ag.Node]]  # each module's nodes, in order; the LLMNode among them is named after the module
    splits: Dict[str, int]  # split name to its number of queries; the first is the default, the one optimizers search on
    load: Callable[[str], List[Query]]  # every query of a split, in file order
    is_correct: Callable[[Query, str], bool]  # scores the last module's output
    gold_output: Callable[[Query], str] = lambda q: str(q.expected)  # what a perfect pipeline would output; checks use it to test is_correct
    normalize: Callable[[str, str], str] | None = None  # (module, output) -> the output that is stored and passed on
    valid: Callable[[str, str], bool] | None = None  # (module, output) -> False when the output is broken and the call should be repeated
    version_extra: Tuple[Any, ...] = ()  # anything else the prompts are built from, such as few-shot files; part of the version

    def __post_init__(self):
        seen = set()
        for m in self.modules:
            if [n.name for n in self.stages.get(m.name, []) if isinstance(n, ag.LLMNode)] != [m.name]:
                raise ValueError(f"{self.name}: the stage of module {m.name!r} must hold exactly one LLMNode, named {m.name!r}")
            if not set(m.inputs) <= seen:
                raise ValueError(f"{self.name}: module {m.name!r} reads {sorted(set(m.inputs) - seen)}, which must be earlier modules")
            seen.add(m.name)
        if set(self.stages) != seen:
            raise ValueError(f"{self.name}: stages and modules name different modules")

    @property
    def default_split(self) -> str:
        return next(iter(self.splits))

    @property
    def output_module(self) -> str:
        return self.modules[-1].name

    @property
    def source_file(self) -> str:  # the file that defines the benchmark, for run logs
        return sys.modules[self.load.__module__].__file__

    def llm_nodes(self) -> Dict[str, ag.LLMNode]:
        return {m.name: next(n for n in self.stages[m.name] if isinstance(n, ag.LLMNode)) for m in self.modules}

    def version(self, models: Sequence[str] | None = None) -> str:
        """Changes by itself when a prompt, the effort or `version_extra` changes, so cached outputs of the old pipeline are not reused."""
        parts = ["effort-for-openai-too", [[n.name, n.sys_prompt, n.user_prompt, n.effort] for n in self.llm_nodes().values()]]  # the marker keeps outputs from before OpenAI models got the effort from being reused
        overrides = {m: e for m, e in ag.EFFORT_OVERRIDES.items() if models is None or m in models}  # `models` limits this to the models a result was made with, so a reference does not go stale when another model's effort changes
        if overrides:
            parts.append(sorted(overrides.items()))  # a model that runs with its own effort gives other outputs
        if self.version_extra:
            parts.append(list(self.version_extra))  # left out when empty, so versions from before extras existed stay valid
        return f"{self.name}-" + hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()[:12]

    def queries(self, split: str | None = None, n: int | None = None, seed: int = SEED) -> List[Query]:
        """The first n queries of a split after a fixed shuffle; all of them when n is None."""
        split = split or self.default_split
        if split not in self.splits:
            raise ValueError(f"{self.name} has no split {split!r}; choose from {', '.join(self.splits)}")
        queries = self.load(split)
        random.Random(seed).shuffle(queries)
        if n is not None and n > len(queries):
            raise ValueError(f"{self.name} {split} has only {len(queries)} queries, not {n}")
        return queries if n is None else queries[:n]

    def graph(self) -> ag.Graph:
        """The whole pipeline as one AbstractGraph, every module's nodes in order. graph().run(initial_state(query), assignment) runs a query in one call; unlike run_query it does not normalise, check or retry outputs."""
        nodes = [node for m in self.modules for node in self.stages[m.name]]
        graph = ag.Graph()
        for node in nodes:
            graph.add_node(node)
        for src, dst in zip(nodes, nodes[1:]):
            graph.add_edge(src.name, dst.name)
        return graph.set_entry(nodes[0].name)


def initial_state(query: Query) -> Dict[str, Any]:  # The slots every module of a query can read
    return dict(query.input) if isinstance(query.input, dict) else {"question": query.input}


def run_module(benchmark: Benchmark, module: str, model: str, state: Dict[str, Any], tags: Dict[str, Any] | None = None) -> Tuple[str, List[ag.Usage]]:
    """Runs one module's nodes on `state` (the query's slots plus the outputs it reads) with `model`. Returns the raw output, before normalize, and the usage of each LLM call."""
    state = dict(state)
    ctx = ag.RunContext({module: model}, tags=tags or {})
    usages = []
    for node in benchmark.stages[module]:
        update = node.run(state, ctx)
        if "usage" in update:
            usages.append(update["usage"])
        state.update(update)
    return state[module], usages


def run_query(benchmark: Benchmark, query: Query, assignment: Dict[str, str], max_attempts: int = 2, tags: Dict[str, Any] | None = None) -> QueryResult:
    """Runs every module on one query with the assigned models. As in Ebocs, a module's output is normalised before later modules read it, and a broken output is retried up to `max_attempts` calls in all."""
    missing = [m.name for m in benchmark.modules if m.name not in assignment]
    if missing:
        raise ValueError(f"no model assigned to {', '.join(missing)}")
    started = time.perf_counter()
    outputs: Dict[str, str] = {}
    costs: Dict[str, float] = {}
    calls = 0
    try:
        for m in benchmark.modules:
            state = {**initial_state(query), **{i: outputs[i] for i in m.inputs}}
            for attempt in range(max_attempts):
                raw, usages = run_module(benchmark, m.name, assignment[m.name], state, {"query": query.id, "module": m.name, "attempt": attempt + 1, **(tags or {})})
                calls += len(usages)
                costs[m.name] = costs.get(m.name, 0.0) + ag.cost_usd(usages, POOL)
                output = benchmark.normalize(m.name, raw) if benchmark.normalize else raw
                if benchmark.valid is None or benchmark.valid(m.name, output):
                    break
            outputs[m.name] = output
    except Exception as error:  # a failed call makes this query wrong, without stopping the others
        return QueryResult(query.id, "", False, sum(costs.values()), time.perf_counter() - started, costs, outputs, f"{type(error).__name__}: {error}", calls)
    final = outputs[benchmark.output_module]
    return QueryResult(query.id, final, bool(benchmark.is_correct(query, final)), sum(costs.values()), time.perf_counter() - started, costs, outputs, None, calls)


def evaluate(benchmark: Benchmark, queries: Sequence[Query], assignment: Dict[str, str], workers: int = settings.WORKERS, tags: Dict[str, Any] | None = None, on_result: Callable[[QueryResult], None] | None = None) -> List[QueryResult]:
    """run_query on many queries in parallel threads. The results are in the order of `queries`. `on_result` is called with each result as its query finishes, in finishing order, for live progress and spend.

    If the run is stopped (Ctrl+C, or an error outside a query), the queries not yet started are cancelled instead of run and billed for nothing; the ones already running finish, and their results still reach `on_result`, so a caller that caches them pays for none twice on resume."""
    pool = ThreadPoolExecutor(max_workers=max(1, workers))
    futures = [pool.submit(run_query, benchmark, q, assignment, tags=tags) for q in queries]

    def stop_on_failure(future) -> None:  # runs in the worker the moment a query fails hard, so the rest is cancelled at once, even when the caller is still busy with earlier results; run_query turns ordinary errors into results, so only a stop (Ctrl+C) gets here
        if not future.cancelled() and future.exception() is not None:
            pool.shutdown(wait=False, cancel_futures=True)

    for future in futures:
        future.add_done_callback(stop_on_failure)
    delivered = set()
    try:
        if on_result is not None:
            for future in as_completed(futures):
                on_result(future.result())
                delivered.add(future)
        return [f.result() for f in futures]
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)
        if on_result is not None:
            for f in futures:
                if f not in delivered and f.done() and not f.cancelled() and f.exception() is None:
                    on_result(f.result())
        raise
    finally:
        pool.shutdown(wait=True)


def summarize(results: Sequence[QueryResult]) -> Dict[str, float]:
    """Accuracy, mean cost per query in USD, mean latency and the number of failed queries."""
    n = len(results) or 1
    return {"queries": len(results), "accuracy": sum(r.correct for r in results) / n, "mean_cost": sum(r.cost for r in results) / n, "mean_latency": sum(r.latency for r in results) / n, "errors": sum(r.error is not None for r in results)}
