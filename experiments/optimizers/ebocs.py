"""Ebocs on any benchmark. This file is only the adapter: the optimizer is the separately installed ebocs package, from its own repository. It turns a benchmarks.core.Benchmark into an ebocs.Pipeline, runs the search, and prints, logs and saves the results.

    python experiments/run.py ebocs unidm_di --dry-run                    # checks the plumbing, no API calls
    python experiments/run.py ebocs unidm_dt --queries 30 --max-price 0.5 # first look at difficulty and cost
    python experiments/run.py ebocs unidm_di --split test                 # another split

Results go to results/ebocs/<run name>_seed<seed>_result.json and run logs to logs/. Caching follows optimizers/caching.py: load estimates and measured costs persist in results/ebocs/estimates.sqlite, keyed by the settings; agent calls go to this run's own cache, which lets the identical command resume after a crash and is deleted when the run concludes. The reported cost is what was billed, over every attempt of the run."""
import argparse
import json
import os
import sys
import threading
from dataclasses import replace
from pathlib import Path
from typing import Callable

import abstract_graph as ag
import ebocs
import settings
from benchmarks.core import EXPERIMENTS, POOL, Benchmark, initial_state, run_module
from ebocs import Agent, CallCache, CallResult, FixedEstimate, LLMLoadEstimator, Model, Pipeline, Query, Settings, search
from optimizers.caching import RunStore, result_path, settings_key
from optimizers.progress import ProgressBar

SYSTEM = "ebocs"
RESULTS = EXPERIMENTS / "results"
LOGS = EXPERIMENTS / "logs"
N_TRACES = 20  # failed traces shown to the load estimator per reading; LLMLoadEstimator's default, named here because it is part of the estimate key


def model_list():  # The pool for Pipeline, with a price per call estimated from typical token counts
    return [Model(m.name, (settings.TYPICAL_TOKENS_IN * m.price_in + settings.TYPICAL_TOKENS_OUT * m.price_out) / 1e6, m.vendor) for m in settings.MODELS]


def to_pipeline(benchmark: Benchmark, on_cost: Callable[[float], None] | None = None) -> Pipeline:  # Agents are the benchmark's modules; each call runs one module's nodes and reports its real cost, also to `on_cost` as soon as it returns, so what is billed is known even for calls that finish after a crash
    def call(agent, model, query, inputs):
        output, usages = run_module(benchmark, agent.name, model.name, {**initial_state(query), **inputs}, tags={"query": query.id, "role": "agent"})
        cost = ag.cost_usd(usages, POOL)
        if on_cost is not None:
            on_cost(cost)
        return CallResult(output, cost=cost)

    agents = [Agent(m.name, m.description, m.inputs) for m in benchmark.modules]
    normalize = (lambda agent, output: benchmark.normalize(agent.name, output)) if benchmark.normalize else None
    valid = (lambda agent, output: benchmark.valid(agent.name, output)) if benchmark.valid else None
    return Pipeline(agents, model_list(), call, benchmark.is_correct, normalize=normalize, valid=valid, version=benchmark.version(), description=benchmark.description)


class SiloCache(CallCache):
    """Ebocs's cache split by lifetime: agent calls go to this run's own file, deleted when the run concludes; load estimates and measured costs go to the system's persistent file, under keys prefixed with the settings they were made with."""

    def __init__(self, run_path: Path, estimates_path: Path, prefix: str):
        super().__init__(str(run_path))
        self.keep = CallCache(str(estimates_path))
        self.prefix = prefix

    def get_estimate(self, key):
        return self.keep.get_estimate(self.prefix + key)

    def put_estimate(self, key, data):
        self.keep.put_estimate(self.prefix + key, data)

    def get_costs(self, key):
        return self.keep.get_costs(self.prefix + key)

    def put_costs(self, key, data):
        self.keep.put_costs(self.prefix + key, data)

    def close(self):
        super().close()
        self.keep.close()


def frontier_dicts(result):  # The frontier as plain dicts with agent names, for the run log
    return [{"config": dict(zip(result.agent_names, pt.config)), "accuracy": pt.accuracy, "mean_cost": pt.mean_cost, "list_price": pt.list_price, "mean_latency": pt.mean_latency, "via": pt.via} for pt in result.frontier]


def main(benchmark: Benchmark, split: str, argv):  # Parses Ebocs's options, runs the search, and prints, logs and saves the results
    ap = argparse.ArgumentParser(prog=f"run.py ebocs {benchmark.name}")
    ap.add_argument("--queries", type=int, default=settings.QUERIES, help=f"queries the search runs on (default {settings.QUERIES}, from settings.py; the whole split if it is smaller)")
    ap.add_argument("--max-price", type=float, default=settings.max_price(benchmark.name), help=f"USD for the whole run, agent calls and load estimates together: no new test starts after this; a running test finishes, so it can overshoot (default {settings.max_price(benchmark.name)}, from settings.py). A resumed run counts what its earlier attempts billed")
    ap.add_argument("--workers", type=int, default=settings.WORKERS, help=f"parallel agent calls within a test (default {settings.WORKERS}, from settings.py)")
    ap.add_argument("--no-estimator", action="store_true", help="equal shares instead of asking an LLM for the load estimate")
    ap.add_argument("--new-estimate", action="store_true", help="ask the LLM for a new load estimate even if one is stored for these settings")
    ap.add_argument("--initial-readings", type=int, default=3, help="independent LLM calls to average for the first load estimate, so we can see which agents they disagree on")
    ap.add_argument("--pilot-queries", type=int, default=5, help="calls per model on one agent to learn real costs before climbing; only models with no stored cost are tried; 0 uses list prices")
    ap.add_argument("--seed", type=int, default=settings.SEED, help=f"random seed, for the order the queries are tested in and for which failed traces the load estimator reads (default {settings.SEED}, from settings.py); a different seed also draws the load estimates again")
    ap.add_argument("--fresh", action="store_true", help="discard an unfinished run of the same command instead of resuming it")
    ap.add_argument("--dry-run", action="store_true", help="fake every LLM call: checks the plumbing, costs nothing, accuracy stays 0")
    args = ap.parse_args(argv)

    if settings.EBOCS_ESTIMATOR_MODEL not in POOL:
        raise SystemExit(f"EBOCS_ESTIMATOR_MODEL {settings.EBOCS_ESTIMATOR_MODEL} must be in MODELS, so its cost can be counted")
    if args.dry_run:
        os.environ["MSP_DRY_RUN"] = "1"
    else:
        settings.load_api_keys()

    name = benchmark.name if split == benchmark.default_split else f"{benchmark.name}_{split}"  # the default split keeps the plain name, as runs before splits existed did
    attempt = {"search": 0.0, "estimator": 0.0}  # USD billed by this attempt so far: agent calls, counted as each returns, and load estimates
    billing = threading.Lock()

    def on_cost(cost):  # every agent call, from the worker threads, as soon as it returns
        with billing:
            attempt["search"] += cost
        save_billed()

    pipeline = to_pipeline(benchmark, on_cost=on_cost)
    n_queries = min(args.queries, benchmark.splits[split])  # a split smaller than QUERIES is used whole, as LLMSelector does
    if n_queries < args.queries:
        print(f"{benchmark.name} {split} has only {n_queries} queries, so the search runs on all of them")
    train = [Query(q.id, q.input, q.expected) for q in benchmark.queries(split, n_queries)]
    model_pool = [{"name": m.name, "vendor": m.vendor, "price_in": m.price_in, "price_out": m.price_out} for m in settings.MODELS]
    # What the estimates depend on: the benchmark (its version holds every prompt and the effort), the queries whose traces are shown, the model pool and the estimator's own settings. The budget and the workers are left out, so a run with a larger budget reuses them
    estimate_settings = {"version": pipeline.version, "split": split, "queries": [q.id for q in train], "pool": model_pool, "estimator_model": settings.EBOCS_ESTIMATOR_MODEL, "effort": settings.EFFORT, "initial_readings": args.initial_readings, "n_traces": N_TRACES, "pilot_queries": args.pilot_queries, "seed": args.seed}
    run_settings = {**estimate_settings, "no_estimator": args.no_estimator, "new_estimate": args.new_estimate, "ebocs_version": ebocs.VERSION}

    store = None if args.dry_run else RunStore(SYSTEM, f"{name}-{settings_key(**run_settings)}", fresh=args.fresh)
    billed_before = (store.billed_before("search") + store.billed_before("estimator")) if store else 0.0  # earlier attempts of this run, agent calls and load estimates
    search_settings = Settings(max_workers=args.workers, max_search_price=max(0.0, args.max_price - billed_before), pilot_queries=args.pilot_queries, order_seed=args.seed)  # the budget covers the load estimator too: the search counts its spend through other_spend
    code = ag.run_log.fingerprint(ag.__file__, ag.run_log.__file__, Path(ebocs.__file__).parent, __file__, benchmark.source_file, Path(__file__).resolve().parent.parent / "benchmarks" / "core.py", sys.argv[0])
    with ag.run_log.start_run("ebocs", name, LOGS, prices=POOL, args={**vars(args), "benchmark": benchmark.name, "split": split}, search_settings=search_settings, model_pool=model_pool, effort=settings.EFFORT, estimator_model=settings.EBOCS_ESTIMATOR_MODEL, typical_tokens={"in": settings.TYPICAL_TOKENS_IN, "out": settings.TYPICAL_TOKENS_OUT}, pipeline_version=pipeline.version, ebocs_version=ebocs.VERSION, code=code, run_id=store.run_id if store else None, attempt=store.attempts if store else None) as run:
        # Dry-run outputs must never reach a file, or they would be replayed as if a model had written them
        cache = CallCache() if args.dry_run else SiloCache(store.cache_path, store.estimates_path, settings_key(**estimate_settings) + ":")

        estimator_usages = []

        def save_billed():  # After every agent call and every estimate, so a crash loses nothing that was billed
            with billing:
                attempt["estimator"] = ag.cost_usd(estimator_usages, POOL)
                if store:
                    store.save_billed(attempt)

        def estimator_llm(prompt):  # The load estimate's LLM, through AbstractGraph so it uses the same key; its cost is added up separately
            response = ag.LLM(settings.EBOCS_ESTIMATOR_MODEL, effort=settings.EFFORT).call(prompt, tags={"role": "estimator"})
            estimator_usages.append(response.usage)
            save_billed()
            return response.text

        def narrate(message):  # The search's own log lines: on screen above the bar, and in the run log with a timestamp
            bar.log(message)
            run.event("message", text=message)

        def progress(p):  # Each phase's start goes to the run log, with the spend so far, and tags the calls that follow
            run.set_phase(p.label, calls=p.calls, price=p.price, cache_hits=p.hits)
            bar.update(replace(p, price=billed_before + attempt["search"] + attempt["estimator"]))  # the bar shows everything billed for the run, against the same budget the search stops at

        run.event("queries", ids=[q.id for q in train])
        estimator = FixedEstimate({a: 100 / len(pipeline.names) for a in pipeline.names}) if args.no_estimator else LLMLoadEstimator(estimator_llm, n_traces=N_TRACES, cache=cache, reuse=not args.new_estimate, n_initial=args.initial_readings, seed=args.seed, on_estimate=lambda info: run.event("load_estimate", **info))
        bar = ProgressBar(max_price=args.max_price)
        if store and store.resumed:
            bar.log(f"resuming an unfinished run (attempt {store.attempts}): ${store.billed_before('search') + store.billed_before('estimator'):.4f} billed by earlier attempts; its cached calls are reused for free. Use --fresh to start over")
        try:
            result = search(pipeline, train, estimator, search_settings, cache=cache, log=narrate, progress=progress, other_spend=lambda: ag.cost_usd(estimator_usages, POOL))
        finally:
            save_billed()  # also on a crash, so the next attempt knows what this one billed
            bar.close()
        billed = {item: (store.billed_before(item) if store else 0.0) + attempt[item] for item in ("search", "estimator")}  # earlier attempts plus this one
        billed["total"] = billed["search"] + billed["estimator"]
        print()
        print(result.summary())
        if getattr(estimator, "initial_readings", None):
            print("\nInitial load estimate, one line per independent reading:")
            for i, r in enumerate(estimator.initial_readings, 1):
                groups = f"; groups {', '.join('+'.join(g) for g in r.groups)}" if r.groups else ""
                print(f"  {i}. " + ", ".join(f"{a} {r.shares.get(a, 0):.0f}" for a in pipeline.names) + groups)
        run.event("search_done", stop_reason=result.stop_reason, frontier=frontier_dicts(result), tests=len(result.tests), new_calls=result.calls, search_price=result.price, cache_hits=result.cache_hits, estimator_calls=result.llm_calls, final_shares=result.shares, groups=result.groups)
        if getattr(estimator, "reused", 0):
            print(f"\nReused {estimator.reused} stored load estimate(s) for these settings. Use --new-estimate to ask again.")
        earlier = f" (of which {billed['total'] - attempt['search'] - attempt['estimator']:.4f} in {store.attempts - 1} earlier attempt(s))" if store and store.attempts > 1 else ""
        print(f"\nBilled for this run in USD: search {billed['search']:.4f}, load estimate {billed['estimator']:.4f}, total {billed['total']:.4f}{earlier}. Cache hits within the run cost nothing.")
        result_file = None
        if not args.dry_run:
            data = result.to_dict()
            data["args"] = vars(args)
            data["benchmark"] = benchmark.name
            data["split"] = split
            data["run_id"] = store.run_id
            data["attempts"] = store.attempts
            data["billed"] = billed
            data["model_pool"] = model_pool
            data["effort"] = settings.EFFORT
            data["estimator_model"] = settings.EBOCS_ESTIMATOR_MODEL
            data["typical_tokens"] = {"in": settings.TYPICAL_TOKENS_IN, "out": settings.TYPICAL_TOKENS_OUT}
            data["estimator"] = {
                "cost": billed["estimator"],
                "reused": getattr(estimator, "reused", None),
                "initial_readings": [{"shares": r.shares, "groups": r.groups, "reason": r.reason} for r in getattr(estimator, "initial_readings", None) or []],
                "prompts": getattr(estimator, "prompts", []),
                "replies": getattr(estimator, "replies", []),
            }
            data["run_log"] = str(run.path)
            result_file = result_path(SYSTEM, name, args.seed)
            result_file.parent.mkdir(parents=True, exist_ok=True)
            with open(result_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        run.event("spend", billed=billed, this_attempt=attempt, result_file=None if result_file is None else str(result_file))
        cache.close()
        if store:
            store.conclude()  # the run is over: its cached calls must never be reused
        print(f"Run log: {run.path}")
