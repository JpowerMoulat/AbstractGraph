"""No search: runs one fixed assignment on a benchmark split, with live progress and spend. Use it to measure a configuration another optimizer chose on a held-out split, or a reference such as every module on the strongest model.

    python experiments/run.py evaluate unidm_di --model qwen3.7-flash --queries 20
    python experiments/run.py evaluate unidm_di --split test --assign data_parsing=claude-haiku-5-5,imputation=gpt-6.1-sol --model qwen3.7-flash
    python experiments/run.py evaluate unidm_di --model qwen3.7-flash --dry-run

--model sets every module, and --assign then overrides single modules. Results, one line per query, go to results/evaluate/<benchmark>_<split>_<time>.json."""
import argparse
import json
import os
import time
from dataclasses import asdict

import settings
from benchmarks.core import EXPERIMENTS, POOL, Benchmark, summarize
from optimizers.progress import Tracker

RESULTS = EXPERIMENTS / "results" / "evaluate"


def parse_assignment(benchmark: Benchmark, model: str | None, assign: str | None) -> dict:  # {module: model} from --model and --assign; every module must end up with a model from the pool
    assignment = {m.name: model for m in benchmark.modules} if model else {}
    for pair in filter(None, (assign or "").split(",")):
        module, _, name = pair.partition("=")
        assignment[module.strip()] = name.strip()
    names = {m.name for m in benchmark.modules}
    unknown_modules = sorted(set(assignment) - names)
    missing = sorted(names - set(assignment))
    unknown_models = sorted({m for m in assignment.values() if m not in POOL})
    if unknown_modules or missing or unknown_models:
        raise SystemExit("; ".join(filter(None, [f"unknown modules: {', '.join(unknown_modules)}" if unknown_modules else "", f"no model for: {', '.join(missing)} (use --model or --assign)" if missing else "", f"not in settings.MODELS: {', '.join(unknown_models)}" if unknown_models else ""])))
    return {m.name: assignment[m.name] for m in benchmark.modules}


def main(benchmark: Benchmark, split: str, argv):
    ap = argparse.ArgumentParser(prog=f"run.py evaluate {benchmark.name}")
    ap.add_argument("--model", help="the model for every module")
    ap.add_argument("--assign", help="module=model pairs, comma-separated; override --model for those modules")
    ap.add_argument("--queries", type=int, help="the first n queries of the split after the fixed shuffle (default: all)")
    ap.add_argument("--workers", type=int, default=settings.WORKERS, help=f"queries run in parallel (default {settings.WORKERS}, from settings.py)")
    ap.add_argument("--max-price", type=float, help="USD shown as the budget on the bar; the run is not stopped at it")
    ap.add_argument("--dry-run", action="store_true", help="fake every LLM call: checks the plumbing, costs nothing, accuracy stays 0")
    args = ap.parse_args(argv)
    assignment = parse_assignment(benchmark, args.model, args.assign)
    if args.dry_run:
        os.environ["MSP_DRY_RUN"] = "1"
    else:
        settings.load_api_keys()

    queries = benchmark.queries(split, args.queries)
    tracker = Tracker(budget=args.max_price)
    tracker.log(f"{benchmark.name} {split}, {len(queries)} queries: " + ", ".join(f"{a}={m}" for a, m in assignment.items()))
    results = tracker.evaluate(benchmark, queries, assignment, f"evaluate {benchmark.name} {split}", workers=args.workers)
    tracker.close()

    stats = summarize(results)
    by_module = {m.name: sum(r.cost_by_module.get(m.name, 0.0) for r in results) / max(1, len(results)) for m in benchmark.modules}
    failed = f", {stats['errors']} failed queries" if stats["errors"] else ""
    print(f"accuracy {100 * stats['accuracy']:.1f}%, mean cost {stats['mean_cost']:.6f} USD per query, mean latency {stats['mean_latency']:.1f}s{failed}")
    print("mean cost per query by module: " + ", ".join(f"{a} {c:.6f}" for a, c in by_module.items()))
    print(tracker.summary())
    if args.dry_run:
        return
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{benchmark.name}_{split}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({"benchmark": benchmark.name, "split": split, "version": benchmark.version(), "assignment": assignment, "effort": settings.EFFORT, "summary": stats, "mean_cost_by_module": by_module, "spend": tracker.spent, "results": [asdict(r) for r in results]}, indent=1), encoding="utf-8")
    print(f"Results: {path}")
