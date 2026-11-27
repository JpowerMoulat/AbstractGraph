"""LLMSelector (Chen et al., 2025) on any benchmark. This file is only the adapter: the released optimizer stays in its own repository, by default in an LLLMSelector folder next to AbstractGraph (set LLMSELECTOR_PATH for another place).

    python experiments/run.py llmselector unidm_di --dry-run   # checks the plumbing, no API calls
    python experiments/run.py llmselector unidm_dt             # the real run, capped at twice the benchmark's settings.MAX_PRICES

The released OptimizerLLMDiagnoser makes every decision: the random start, the module order, the per-query vote and the stopping rule. It differs from the paper's Algorithm 1 in two ways, kept here: each step starts from the shared allocation rather than each query's own, and every tied model gets a vote. The LLM diagnoser is on, with settings.LLMSELECTOR_DIAGNOSER_MODEL, and a module scores diagnoser + gamma * end-to-end, the paper's formula. Set that to None (or "NONE") to run without a diagnoser: no diagnoser call is made, and a module scores its end-to-end result alone.

The released code handles queries one at a time. Each step's pipeline and diagnoser calls therefore run in parallel first, and the released loop then reads them from this run's cache, so its decisions are unchanged. Its own LLM layer is never imported: it needs other SDK versions and overwrites API keys in the environment.

Cost is what is billed, diagnoser included. A cap replaces the released budget, which counts search steps: when it is reached, no new call starts and the allocation of the last finished step is returned. Results go to results/llmselector/<run name>_seed<seed>_result.json and the run log to logs/. The identical command resumes after a crash; the run's cache is deleted when it concludes."""
from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import logging
import os
import random
import sys
import threading
import types
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

import abstract_graph as ag
import pandas as pd
import settings
from benchmarks.core import EXPERIMENTS, POOL, Benchmark, Query, initial_state, run_module
from optimizers.caching import CallStore, RunStore, result_path, settings_key
from optimizers.progress import PrintCapture, Tracker
from tqdm import tqdm

SYSTEM = "llmselector"
LOGS = EXPERIMENTS / "logs"
LLMSELECTOR_PATH = Path(os.getenv("LLMSELECTOR_PATH") or EXPERIMENTS.parent.parent / "LLLMSelector")
SEED = settings.SEED
GAMMA = 2.0  # the weight of the end-to-end result against the diagnoser; above 1, a right answer beats a wrong one even if the diagnoser blames its module
CAP_FACTOR = 2  # LLMSelector may spend this many times the benchmark's budget, settings.max_price()
MAX_ATTEMPTS = 2  # calls per module when an output is broken, as in benchmarks.core.run_query
STEPS_UNLIMITED = 10 ** 9  # the released budget counts search steps; the USD cap is what stops a run
ACTIVE: Dict[str, "Runtime"] = {}  # the running search, which the replaced LLM layer calls into


class BudgetReached(Exception):
    pass


def models_cheapest_first() -> List[str]:  # The released vote keeps the first of tied allocations, so a tie goes to the cheaper model
    return [m.name for m in sorted(settings.MODELS, key=lambda m: settings.TYPICAL_TOKENS_IN * m.price_in + settings.TYPICAL_TOKENS_OUT * m.price_out)]


def query_text(query: Query) -> str:  # The query as the diagnoser reads it
    return "\n".join(f"{k}: {v}" for k, v in initial_state(query).items())


def run_parallel(tasks: Sequence[Callable[[], Any]], workers: int, on_done: Callable[[Any], None]) -> None:  # Runs every task; on any failure the tasks not yet started are cancelled and the failure is raised once the running ones finish
    pool = ThreadPoolExecutor(max_workers=max(1, workers))
    futures = [pool.submit(task) for task in tasks]

    def stop_on_failure(future) -> None:
        if not future.cancelled() and future.exception() is not None:
            pool.shutdown(wait=False, cancel_futures=True)

    for future in futures:
        future.add_done_callback(stop_on_failure)
    try:
        for future in as_completed(futures):
            on_done(future.result())
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    finally:
        pool.shutdown(wait=True)


class Runtime:
    """Runs pipeline modules and diagnoser prompts for one search, each distinct call once, and bills them."""

    def __init__(self, benchmark: Benchmark, queries: List[Query], calls: CallStore, tracker: Tracker, on_billed: Callable[[Dict[str, float]], None]):
        self.benchmark, self.calls, self.tracker, self.on_billed = benchmark, calls, tracker, on_billed
        self.queries = {q.id: q for q in queries}
        self.billed = {"pipeline": 0.0, "diagnoser": 0.0}
        self.lock = threading.Lock()
        self.local = threading.local()
        self.diagnoser = None  # the released Diagnoser, set by the optimizer
        self.diagnoser_model: str | None = None  # None: no diagnoser, and no diagnoser call is made
        self.description = benchmark.description + "\nModules, in order:\n" + "\n".join(f"Module {i} ({m.name}): {m.description}" for i, m in enumerate(benchmark.modules))

    def charge(self, item: str, cost: float) -> None:
        self.tracker.record_call(cost)
        with self.lock:
            self.billed[item] += cost
            self.on_billed(dict(self.billed))
        self.local.fresh = getattr(self.local, "fresh", 0) + 1

    def _module_key(self, query_id: str, module, model: str, outputs: Dict[str, str]) -> str:
        return settings_key(kind="module", query=query_id, module=module.name, model=model, inputs={i: outputs[i] for i in module.inputs})

    def _call_module(self, query_id: str, module, model: str, outputs: Dict[str, str]) -> Dict[str, Any]:
        def compute() -> Dict[str, Any]:  # As benchmarks.core.run_query: outputs are normalised, and a broken one is called again
            b, cost = self.benchmark, 0.0
            state = {**initial_state(self.queries[query_id]), **{i: outputs[i] for i in module.inputs}}
            for attempt in range(MAX_ATTEMPTS):
                raw, usages = run_module(b, module.name, model, state, {"query": query_id, "module": module.name, "attempt": attempt + 1, "role": "agent"})
                price = ag.cost_usd(usages, POOL)
                cost += price
                self.charge("pipeline", price)
                output = b.normalize(module.name, raw) if b.normalize else raw
                if b.valid is None or b.valid(module.name, output):
                    break
            return {"output": output, "cost": cost}
        return self.calls.once(self._module_key(query_id, module, model, outputs), compute)

    def run(self, query_id: str, allocation: Sequence[str]) -> Dict[str, str]:  # Every module's output
        outputs: Dict[str, str] = {}
        for module, model in zip(self.benchmark.modules, allocation):
            outputs[module.name] = self._call_module(query_id, module, model, outputs)["output"]
        return outputs

    def peek(self, query_id: str, allocation: Sequence[str]):  # (outputs, cost) from the cache alone, or None when a call was never made
        outputs, total = {}, 0.0
        for module, model in zip(self.benchmark.modules, allocation):
            value = self.calls.get(self._module_key(query_id, module, model, outputs))
            if value is None:
                return None
            outputs[module.name] = value["output"]
            total += value["cost"]
        return outputs, total

    def final(self, outputs: Dict[str, str]) -> str:
        return outputs[self.benchmark.output_module]

    def diagnose(self, query_id: str, allocation: Sequence[str], module_index: int) -> float:  # The released diagnoser's verdict on one module: 1 if blamed, 0 if not, 0.5 if unreadable
        outputs = self.run(query_id, allocation)
        info = {"description": self.description, "module": [outputs[m.name] for m in self.benchmark.modules]}
        query = self.queries[query_id]
        error, _ = self.diagnoser.diagnose(compoundaisystem=info, query=query_text(query), answer=self.final(outputs), true_answer=str(query.expected), module_id=module_index, temperature=0)
        return error

    def generate(self, prompt: str, model: str, *_, **__) -> str:  # Replaces the released Get_Generate; the released code asks for temperature 0, which current reasoning models reject
        def compute() -> Dict[str, Any]:
            response = ag.LLM(model, effort=settings.EFFORT).call(prompt, tags={"role": "diagnoser"})
            cost = ag.cost_usd([response.usage], POOL)
            self.charge("diagnoser", cost)
            return {"output": response.text, "cost": cost}
        return self.calls.once(settings_key(kind="diagnoser", model=model, prompt=prompt), compute)["output"]


class System:
    """The compound AI system the released optimizer drives: its query column holds query ids."""

    def __init__(self, runtime: Runtime):
        self.runtime, self.allocation = runtime, None

    def get_pipeline(self) -> List[Any]:  # The released code treats entry 0 as the input
        return [None, *self.runtime.benchmark.modules]

    def setup_ABC(self, allocator, backtracker=None, critic=None) -> None:
        self.allocation = list(allocator.model_list)

    def generate(self, query: str, metric: str = "", ans: str = "") -> str:
        return self.runtime.final(self.runtime.run(query, self.allocation))


class Metric:
    def __init__(self, runtime: Runtime):
        self.runtime = runtime

    def get_score(self, answer: str, true_answer: str) -> float:  # The true_answer column holds query ids too
        return float(self.runtime.benchmark.is_correct(self.runtime.queries[true_answer], answer))


def load_released_optimizer():  # The released module, with empty parent packages and our own LLM layer in place of theirs
    root = LLMSELECTOR_PATH / "llmselector" / "llmselector"
    if not (root / "compoundai" / "optimizer.py").exists():
        raise SystemExit(f"LLMSelector was not found in {LLMSELECTOR_PATH}; set LLMSELECTOR_PATH to its folder")
    for name, folder in (("llmselector", root), ("llmselector.compoundai", root / "compoundai")):
        package = types.ModuleType(name)
        package.__path__ = [str(folder)]
        sys.modules[name] = package
    llm = types.ModuleType("llmselector.compoundai.llm")
    llm.Get_Generate = lambda prompt, model, *args, **kwargs: ACTIVE["runtime"].generate(prompt, model, *args, **kwargs)
    sys.modules["llmselector.compoundai.llm"] = llm
    with warnings.catch_warnings():  # its source has an invalid escape sequence, which Python warns about when compiling it
        warnings.simplefilter("ignore", SyntaxWarning)
        module = importlib.import_module("llmselector.compoundai.optimizer")
    module.tqdm = lambda iterable=None, **_: iterable  # the shared progress bar replaces its bars
    tqdm.pandas(disable=True)
    return module


def selector_class(base):
    class Selector(base):
        """The released optimizer, with each step's calls made in parallel beforehand and the cap enforced."""

        def attach(self, runtime: Runtime, run, tracker: Tracker, workers: int) -> None:
            self.runtime, self.run, self.tracker, self.workers = runtime, run, tracker, workers
            self.started, self.steps = [], []
            runtime.diagnoser = self.diag

        def _prepare_step(self, allocator: List[str], module_index: int) -> None:
            runtime, step = self.runtime, len(self.started)
            module = runtime.benchmark.modules[module_index].name
            label = f"llmselector step {step}: {module}"
            self.run.set_phase(label)
            self.tracker.log(f"step {step}: tuning {module}, from " + ", ".join(allocator))
            combos = [allocator[:module_index] + [model] + allocator[module_index + 1:] for model in self.models]
            total, done = len(combos) * len(runtime.queries), 0

            def task(combo, query_id):
                def work():
                    if self.tracker.over_budget():
                        raise BudgetReached
                    runtime.local.fresh = 0
                    if runtime.diagnoser_model is None:
                        runtime.run(query_id, combo)  # no diagnoser: only the pipeline's calls are made ahead
                    else:
                        runtime.diagnose(query_id, combo, module_index)
                    return runtime.local.fresh == 0
                return work

            def finished(cached: bool) -> None:
                nonlocal done
                done += 1
                self.tracker.task_done(label, done, total, cached)

            run_parallel([task(combo, q) for combo in combos for q in runtime.queries], self.workers, finished)

        def update_model(self, training_df, metric, compoundaisystem, allocator, module_idx=0):
            if self.tracker.over_budget():
                raise BudgetReached
            self.started.append(list(allocator))
            self._prepare_step(list(allocator), module_idx)
            result = super().update_model(training_df, metric, compoundaisystem, allocator, module_idx)
            self.steps.append({"step": len(self.steps) + 1, "module": self.runtime.benchmark.modules[module_idx].name, "from": list(allocator), "spend_after": self.tracker.spent_before + self.tracker.spent})
            return result

        def get_score_LLM_onequery(self, query_full, compoundaisystem, module_idx=0):  # The released version reads a module trace from the system; the verdict is the same, on the query's real text
            return self.runtime.diagnose(query_full["query"], compoundaisystem.allocation, module_idx), ""

    return Selector


class LogToRun(logging.Handler):
    def __init__(self, run):
        super().__init__()
        self.run = run

    def emit(self, record) -> None:
        self.run.event("message", text=record.getMessage())


def main(benchmark: Benchmark, split: str, argv):
    default_cap = CAP_FACTOR * settings.max_price(benchmark.name)
    ap = argparse.ArgumentParser(prog=f"run.py llmselector {benchmark.name}")
    ap.add_argument("--max-price", type=float, default=default_cap, help=f"USD cap for the whole search, diagnoser included (default {default_cap}: {CAP_FACTOR} x the benchmark's budget in settings.py)")
    ap.add_argument("--gamma", type=float, default=GAMMA, help=f"weight of the end-to-end result against the diagnoser (default {GAMMA:g})")
    ap.add_argument("--queries", type=int, default=settings.QUERIES, help=f"the first n queries of the split after the fixed shuffle (default {settings.QUERIES}, settings.QUERIES; all of them if the split is smaller). All of them are searched on: there is no training/evaluation split inside the run, so evaluate on a separate dataset afterwards")
    ap.add_argument("--seed", type=int, default=SEED, help=f"seed of the random starting allocation (default {SEED})")
    ap.add_argument("--workers", type=int, default=settings.WORKERS, help=f"calls run in parallel (default {settings.WORKERS}, from settings.py)")
    ap.add_argument("--fresh", action="store_true", help="discard an unfinished run of the same command instead of resuming it")
    ap.add_argument("--dry-run", action="store_true", help="fake every LLM call: checks the plumbing, costs nothing, saves nothing")
    args = ap.parse_args(argv)
    diagnoser_model = settings.LLMSELECTOR_DIAGNOSER_MODEL
    if diagnoser_model is None or str(diagnoser_model).strip().lower() in ("none", ""):
        diagnoser_model = None  # LLMSELECTOR_DIAGNOSER_MODEL = None (or "NONE") turns the diagnoser off
    elif diagnoser_model not in POOL:
        raise SystemExit(f"LLMSELECTOR_DIAGNOSER_MODEL {diagnoser_model} must be in settings.MODELS, or None to run without a diagnoser")
    if args.dry_run:
        os.environ["MSP_DRY_RUN"] = "1"
    else:
        settings.load_api_keys()

    released = load_released_optimizer()
    name = benchmark.name if split == benchmark.default_split else f"{benchmark.name}_{split}"
    queries = benchmark.queries(split, min(args.queries, benchmark.splits[split]))
    model_pool = [{"name": m.name, "vendor": m.vendor, "price_in": m.price_in, "price_out": m.price_out} for m in settings.MODELS]
    search = {"gamma": None if diagnoser_model is None else args.gamma, "alpha": 0.0 if diagnoser_model is None else 1.0, "beta": 1.0 if diagnoser_model is None else args.gamma, "seed": args.seed, "cap": args.max_price, "diagnoser_model": diagnoser_model}
    run_settings = {"version": benchmark.version(), "split": split, "queries": [q.id for q in queries], "pool": model_pool, "effort": settings.EFFORT, **{k: v for k, v in search.items() if k != "cap"}}  # the cap only decides when to stop, so a run can be resumed with another one
    store = None if args.dry_run else RunStore(SYSTEM, f"{name}-{settings_key(**run_settings)}", fresh=args.fresh)
    before = {item: store.billed_before(item) for item in ("pipeline", "diagnoser")} if store else {"pipeline": 0.0, "diagnoser": 0.0}
    tracker = Tracker(budget=args.max_price, spent_before=sum(before.values()))
    source = LLMSELECTOR_PATH / "llmselector" / "llmselector" / "compoundai"
    code = ag.run_log.fingerprint(ag.__file__, ag.run_log.__file__, __file__, benchmark.source_file, EXPERIMENTS / "benchmarks" / "core.py", source / "optimizer.py", source / "diagnoser.py")
    with ag.run_log.start_run(SYSTEM, name, LOGS, prices=POOL, args={**vars(args), "benchmark": benchmark.name, "split": split}, search=search, model_pool=model_pool, effort=settings.EFFORT, pipeline_version=benchmark.version(), code=code, run_id=store.run_id if store else None, attempt=store.attempts if store else None) as run:
        calls = CallStore(store.cache_path if store else None)
        runtime = Runtime(benchmark, queries, calls, tracker, lambda billed: store.save_billed(billed) if store else None)
        ACTIVE["runtime"] = runtime
        released.logger.handlers.clear()
        released.logger.propagate = False
        released.logger.addHandler(LogToRun(run))
        run.event("queries", ids=[q.id for q in queries])
        if store and store.resumed:
            tracker.log(f"resuming an unfinished run (attempt {store.attempts}): ${tracker.spent_before:.4f} billed by earlier attempts; its calls are reused for free. Use --fresh to start over")
        system = System(runtime)
        ids = [q.id for q in queries]
        training = pd.DataFrame({"query": ids, "true_answer": ids})
        selector = selector_class(released.OptimizerLLMDiagnoser)(model_list=models_cheapest_first(), max_budget=STEPS_UNLIMITED, max_worker=args.workers, judge_model=diagnoser_model, diag_model=diagnoser_model, seed=args.seed, beta=search["beta"], alpha=search["alpha"])  # alpha 0 is the released code's own way of running without a diagnoser
        selector.set_seed(args.seed)
        runtime.diagnoser_model = diagnoser_model
        selector.attach(runtime, run, tracker, args.workers)
        tracker.log("diagnoser: " + (f"{diagnoser_model}, gamma {args.gamma:g}" if diagnoser_model else "off"))
        random.seed(args.seed)
        stop = "converged"
        detail = None
        trace = None
        try:
            with contextlib.redirect_stdout(PrintCapture(run, tracker)), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                trace = selector.optimize(training, Metric(runtime), system)["allocation_trace"]
        except BudgetReached:
            stop = "cap reached"
            detail = f"the spend reached the cap of ${args.max_price:.2f}; the last finished step's allocation is returned"
            trace = selector.started
        finally:
            tracker.close()
            if store:
                store.save_billed(dict(runtime.billed))

        detail = detail or f"the allocation did not change over the last {len(benchmark.modules) + 1} steps"
        billed = {item: before[item] + runtime.billed[item] for item in before}
        billed["total"] = billed["pipeline"] + billed["diagnoser"]
        allocation = trace[-1] if trace else None
        known = [runtime.peek(q.id, allocation) for q in queries] if allocation else []
        measured = [(q, seen) for q, seen in zip(queries, known) if seen is not None]
        accuracy = sum(bool(benchmark.is_correct(q, runtime.final(seen[0]))) for q, seen in measured) / len(measured) if measured else None
        mean_cost = sum(seen[1] for _, seen in measured) / len(measured) if measured else None
        final = None if allocation is None else {"config": {m.name: model for m, model in zip(benchmark.modules, allocation)}, "observed_queries": len(measured), "observed_accuracy": accuracy, "observed_mean_cost": mean_cost}
        calls.close()
        if final:
            print("\nLLMSelector's configuration: " + ", ".join(f"{a}={m}" for a, m in final["config"].items()))
            print(f"Observed on {len(measured)} of {len(queries)} queries: " + ("nothing measured yet" if accuracy is None else f"accuracy {100 * accuracy:.1f}%, cost {mean_cost:.6f} USD per query"))
        print(f"Stopped: {stop} ({detail}) after {len(selector.steps)} steps. Billed for this run in USD: pipeline {billed['pipeline']:.4f}, diagnoser {billed['diagnoser']:.4f}, total {billed['total']:.4f}" + (f" over {store.attempts} attempts" if store and store.attempts > 1 else "") + ".")
        result_file = None
        if not args.dry_run:
            data = {"benchmark": benchmark.name, "split": split, "version": benchmark.version(), "search": search, "effort": settings.EFFORT, "model_pool": model_pool, "modules": [m.name for m in benchmark.modules], "queries": len(queries), "stop_reason": stop, "stop_detail": detail or f"the allocation did not change over the last {len(benchmark.modules) + 1} steps", "final": final, "allocation_trace": trace, "steps": selector.steps, "billed": billed, "attempts": store.attempts, "run_log": str(run.path), "code": code}
            result_file = result_path(SYSTEM, name, args.seed)
            result_file.parent.mkdir(parents=True, exist_ok=True)
            result_file.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
            store.conclude()
            print(f"Results: {result_file}")
        run.event("stop", reason=stop, detail=detail, steps=len(selector.steps), spent=billed["total"], cap=args.max_price)
        run.event("search_done", stop_reason=stop, final=final, allocation_trace=trace, steps=selector.steps)
        run.event("spend", billed=billed, this_attempt=dict(runtime.billed), result_file=None if result_file is None else str(result_file))
        print(f"Run log: {run.path}")
