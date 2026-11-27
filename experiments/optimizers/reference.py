"""The reference configuration: every module on the most expensive model, run once per benchmark split.

    python experiments/run.py --reference din_sql               # the search split, on the most expensive model in settings.MODELS
    python experiments/run.py --reference din_sql --split dev   # another split
    python experiments/run.py --reference unidm_di --dry-run    # checks the plumbing, costs nothing, saves nothing

It shows the quality of the all-strongest configuration, as in SCOPE's paper (all modules on GPT-5.2 there). It is a reference point, not an upper bound: mixed configurations can score higher. SCOPE needs it before it runs: its quality threshold is (1 - eps) times the reference's accuracy, and it starts from the reference's per-query results instead of observing the reference itself, which the paper leaves out of the search budget. load_reference() gives it to SCOPE, and stops with the command to run when it is missing.

It always covers the whole split, so an optimizer can search on any number of queries and measure the reference on exactly those. A saved reference holds the benchmark's version (every prompt and the effort) and the model's prices, so a change to either needs a new one. Each run writes a full run log to logs/, like an optimizer run. A crash resumes with the same command, through the run cache in results/reference/runs/; queries whose calls failed are not saved, and the reference is written only when every query has a result."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

import abstract_graph as ag
import settings
from benchmarks.core import EXPERIMENTS, POOL, Benchmark, QueryResult, summarize
from optimizers.caching import RESULTS, ResultCache, RunStore, evaluate_cached, settings_key
from optimizers.progress import Tracker

SYSTEM = "reference"
FOLDER = RESULTS / SYSTEM
LOGS = EXPERIMENTS / "logs"


def strongest_model() -> str:  # The most expensive model in the pool, priced at the typical token counts in settings.py
    return max(settings.MODELS, key=lambda m: settings.TYPICAL_TOKENS_IN * m.price_in + settings.TYPICAL_TOKENS_OUT * m.price_out).name


def reference_settings(benchmark: Benchmark, split: str, model: str) -> Dict[str, Any]:  # What a reference's results depend on; any change needs a new reference
    m = POOL[model]
    return {"benchmark": benchmark.name, "version": benchmark.version([model]), "split": split, "model": model, "price_in": m.price_in, "price_out": m.price_out, "effort": settings.EFFORT, "queries": len(benchmark.load(split))}


def reference_path(benchmark: Benchmark, split: str, model: str) -> Path:
    return FOLDER / f"{benchmark.name}_{split}_{model}_{settings_key(**reference_settings(benchmark, split, model))}.json"


def load_reference(benchmark: Benchmark, split: str, model: str | None = None) -> Dict[str, Any]:
    """The saved reference for the current settings: its assignment, accuracy, mean cost and per-query results (as QueryResult, by query id). Stops with the command to run when there is none, or when the saved ones were made with other settings."""
    model = model or strongest_model()
    path = reference_path(benchmark, split, model)
    if not path.exists():
        others = sorted(p.name for p in FOLDER.glob(f"{benchmark.name}_{split}_*.json")) if FOLDER.exists() else []
        hint = f" References for other settings exist ({', '.join(others)}), but the prompts, effort, model or prices have changed since." if others else ""
        flag = "" if split == benchmark.default_split else f" --split {split}"
        raise SystemExit(f"No reference for {benchmark.name} {split} with every module on {model} at effort {settings.EFFORT}.{hint} Run it first: python experiments/run.py --reference {benchmark.name}{flag}")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["results"] = {r["query_id"]: QueryResult(**r) for r in data["results"]}
    return data


def main(benchmark: Benchmark, split: str, argv):
    ap = argparse.ArgumentParser(prog=f"run.py --reference {benchmark.name}")
    ap.add_argument("--model", help="the model for every module (default: the most expensive in settings.MODELS)")
    ap.add_argument("--workers", type=int, default=settings.WORKERS, help=f"queries run in parallel (default {settings.WORKERS}, from settings.py)")
    ap.add_argument("--fresh", action="store_true", help="discard an unfinished reference run instead of resuming it")
    ap.add_argument("--dry-run", action="store_true", help="fake every LLM call: checks the plumbing, costs nothing, saves nothing")
    args = ap.parse_args(argv)
    model = args.model or strongest_model()
    if model not in POOL:
        raise SystemExit(f"{model} is not in settings.MODELS")
    if args.dry_run:
        os.environ["MSP_DRY_RUN"] = "1"
    else:
        settings.load_api_keys()

    assignment = {m.name: model for m in benchmark.modules}
    queries = benchmark.queries(split)
    path = reference_path(benchmark, split, model)
    if path.exists() and not args.dry_run:
        saved = json.loads(path.read_text(encoding="utf-8"))["summary"]
        print(f"The reference for these settings is already saved, accuracy {100 * saved['accuracy']:.1f}%: {path}")
        return

    store = None if args.dry_run else RunStore(SYSTEM, path.stem, fresh=args.fresh)
    name = benchmark.name if split == benchmark.default_split else f"{benchmark.name}_{split}"
    model_pool = [{"name": m.name, "vendor": m.vendor, "price_in": m.price_in, "price_out": m.price_out} for m in settings.MODELS]
    code = ag.run_log.fingerprint(ag.__file__, ag.run_log.__file__, __file__, benchmark.source_file, Path(__file__).resolve().parent.parent / "benchmarks" / "core.py", sys.argv[0])
    # The same log as an optimizer run: run_start with the settings, every LLM call (written by AbstractGraph itself), the phase, the queries, the spend, and run_end with totals or the error
    with ag.run_log.start_run(SYSTEM, name, LOGS, prices=POOL, args={**vars(args), "benchmark": benchmark.name, "split": split}, model=model, assignment=assignment, model_pool=model_pool, effort=settings.EFFORT, pipeline_version=benchmark.version(), workers=args.workers, code=code, run_id=store.run_id if store else None, attempt=store.attempts if store else None, reference_file=str(path)) as run:
        cache = ResultCache(store.cache_path) if store else None
        tracker = Tracker()

        def on_new(result: QueryResult) -> None:  # saves the spend after every query, so a crash loses at most the queries in flight
            if store:
                store.save_billed({"reference": tracker.spent})

        def say(message: str) -> None:  # on screen above the bar, and in the run log
            tracker.log(message)
            run.event("message", text=message)

        run.event("queries", ids=[q.id for q in queries])
        if store and store.resumed:
            say(f"resuming an unfinished reference run (attempt {store.attempts}): ${store.billed_before('reference'):.4f} billed by earlier attempts")
        say(f"reference for {benchmark.name} {split}: every module on {model}, {len(queries)} queries")
        label = f"reference {benchmark.name} {split} on {model}"
        run.set_phase(label)
        try:
            results = evaluate_cached(tracker, cache, benchmark, queries, assignment, label, workers=args.workers, on_new=on_new)
        finally:
            tracker.close()
            if store:
                store.save_billed({"reference": tracker.spent})
            if cache:
                cache.close()

        billed = (store.billed_before("reference") if store else 0.0) + tracker.spent
        stats = summarize(results)
        failed = [r.query_id for r in results if r.error]
        cached = len(queries) - tracker.queries
        run.event("reference_done", summary=stats, failed=failed, cached=cached, results=[{"query_id": r.query_id, "correct": r.correct, "cost": r.cost, "cost_by_module": r.cost_by_module, "latency": r.latency, "calls": r.calls, "error": r.error} for r in results])
        print(f"accuracy {100 * stats['accuracy']:.1f}%, mean cost {stats['mean_cost']:.6f} USD per query, mean latency {stats['mean_latency']:.1f}s")
        print(f"Billed for this reference in USD: {billed:.4f}" + (f" over {store.attempts} attempts" if store and store.attempts > 1 else "") + ".")
        saved = None
        if args.dry_run:
            pass
        elif failed:  # an incomplete reference would bias every threshold made from it; the cache keeps the finished queries
            print(f"{len(failed)} queries failed ({', '.join(failed[:5])}{', ...' if len(failed) > 5 else ''}), so the reference is not saved yet. Run the same command again to retry only those.")
        else:
            FOLDER.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({**reference_settings(benchmark, split, model), "assignment": assignment, "summary": stats, "billed": billed, "attempts": store.attempts, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "run_log": str(run.path), "results": [asdict(r) for r in results]}, indent=1), encoding="utf-8")
            store.conclude()
            saved = str(path)
            print(f"Reference saved: {path}")
        run.event("spend", billed={"reference": billed}, this_attempt={"reference": tracker.spent}, result_file=saved)
        print(f"Run log: {run.path}")
