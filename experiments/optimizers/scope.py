"""SCOPE (Huang et al., KDD 2026) on any benchmark. This file is only the adapter: the optimizer stays in its own repository, by default in a SCOPE folder next to AbstractGraph (set SCOPE_PATH for another place).

    python experiments/run.py --reference unidm_di             # needed once, before SCOPE
    python experiments/run.py scope unidm_di --dry-run         # checks the plumbing, no API calls
    python experiments/run.py scope unidm_dt                   # the real run, until the benchmark's budget in settings.py is spent

It runs the configuration behind the paper's results (mode scope++) on the whole split, with every model taken from settings.MODELS: the reference is the most expensive one, and the calibration base and the two warm-start baselines default to the cheapest ones. SCOPE sets its threshold from the saved reference and receives the reference's per-query results for free, as the paper leaves them out of the search budget.

Results go to results/scope/<run name>_seed<seed>_result.json and the run log to logs/. Results of this run are cached in results/scope/runs/, so the identical command resumes after a crash; the cache is deleted when the run concludes. A query whose calls fail stops the run instead of reaching SCOPE as a false observation, and the same command then retries it."""
from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import os
import random
import re
import sys
import types
from pathlib import Path
from typing import Any, Dict, List

import abstract_graph as ag
import settings
from benchmarks.core import EXPERIMENTS, POOL, Benchmark, Query, QueryResult
from optimizers.caching import RESULTS, ResultCache, RunStore, evaluate_cached, result_path, settings_key
from optimizers.progress import PrintCapture, Tracker
from optimizers.reference import load_reference, strongest_model

SYSTEM = "scope"
LOGS = EXPERIMENTS / "logs"
SCOPE_PATH = Path(os.getenv("SCOPE_PATH") or EXPERIMENTS.parent.parent / "SCOPE")
SEED = settings.SEED
EPS = 0.01  # the quality the paper allows SCOPE to give up against the reference
LAMBDA_REG = 1e-5  # as in SCOPE's own runner
SURVIVORS = {"din_sql": 2, "unidm_di": 1, "unidm_dt": 2}  # benchmark -> configurations surviving the warm start, from SCOPE's own runner
DEFAULT_SURVIVORS = 1
EARLY_STOP_PATIENCE = 15.0  # stop when the best configuration has not changed for this many times the number of queries in query-evaluations; SCOPE's own default is 30, halved here by choice
DRY_RUN_ITERATIONS = 5  # a dry run costs nothing, so the budget would never end it; it only checks the plumbing
UNLIMITED = 10 ** 9  # iterations: SCOPE's runner caps them at 100 or 160, but the paper's algorithm runs until the budget is spent, so the budget is the limit here
SHOWN = ("[Budget", "[EarlyStop", "  -> Initial", "  -> Best", "=== SCOPE", "Best ")  # SCOPE's progress lines worth showing above the bar; every line goes to the run log


def load_scope_optimizer():  # SCOPEOptimizer from its own repository. Its package __init__ imports every other optimizer and their dependencies, so that one package is registered empty and only SCOPE's own modules load
    if not (SCOPE_PATH / "src" / "optimizers" / "AIspecific" / "SCOPEOptimizer.py").exists():
        raise SystemExit(f"SCOPE was not found in {SCOPE_PATH}; set SCOPE_PATH to its folder")
    if str(SCOPE_PATH) not in sys.path:
        sys.path.append(str(SCOPE_PATH))
    importlib.import_module("src")
    if "src.optimizers" not in sys.modules:
        package = types.ModuleType("src.optimizers")
        package.__path__ = [str(SCOPE_PATH / "src" / "optimizers")]
        sys.modules["src.optimizers"] = package
    return importlib.import_module("src.optimizers.AIspecific.SCOPEOptimizer").SCOPEOptimizer


def models_cheapest_first() -> List[str]:
    return [m.name for m in sorted(settings.MODELS, key=lambda m: settings.TYPICAL_TOKENS_IN * m.price_in + settings.TYPICAL_TOKENS_OUT * m.price_out)]


class ScopeBenchmark:
    """What SCOPE's optimizer asks of a benchmark, served by a benchmarks.core.Benchmark."""

    def __init__(self, benchmark: Benchmark, queries: List[Query], tracker: Tracker, cache: ResultCache | None, workers: int, reference: Dict[str, Any] | None, on_new, on_batch):
        self.benchmark, self.test_data, self.tracker, self.cache, self.workers = benchmark, queries, tracker, cache, workers
        self.reference, self.on_new, self.on_batch = reference, on_new, on_batch
        self.batches = 0

    def get_num_queries(self) -> int:
        return len(self.test_data)

    def get_model_configurations(self) -> Dict[str, Any]:
        return {"agent_names": [m.name for m in self.benchmark.modules], "supported_models": models_cheapest_first()}

    def evaluate(self, model_config: Dict[str, str], index: List[int] | None = None, **_) -> List[Dict[str, Any]]:
        queries = [self.test_data[i] for i in (range(len(self.test_data)) if index is None else index)]
        if self.reference is not None and model_config == self.reference["assignment"]:
            results = [self.reference["results"][q.id] for q in queries]
        else:
            self.batches += 1
            label = f"scope {self.batches}: " + ", ".join(model_config[m.name] for m in self.benchmark.modules)
            self.on_batch(label)
            results = evaluate_cached(self.tracker, self.cache, self.benchmark, queries, model_config, label, workers=self.workers, on_new=self.on_new)
        failed = [r for r in results if r.error]
        if failed:
            raise RuntimeError(f"{len(failed)} queries failed, first {failed[0].query_id}: {failed[0].error}. Run the same command to retry them")
        return [self._observation(r) for r in results]

    @staticmethod
    def _observation(r: QueryResult) -> Dict[str, Any]:  # SCOPE adds input and output prices, so the cost per module goes under one of them
        return {"performance_score": float(r.correct), "input_prices": dict(r.cost_by_module), "output_prices": {}, "processing_time": r.latency}


def display(line: str, latest: Dict[str, str]) -> str | None:  # SCOPE's "-> Best-so-far posterior[c]=.., posterior[s]=.., mu_g=.." is kept out of the screen and its numbers noted in `latest`; they are shown with the configuration when the best one changes (see main). c is the cost and s the quality
    found = re.match(r"\s*-> (?:Initial Best|Best-so-far) posterior\[c\]=(\S+), posterior\[s\]=(\S+), mu_g=(\S+)", line)
    if not found:
        return line
    latest.update(cost=found[1], quality=found[2], mu_g=found[3])
    return None


def trajectory(optimizer) -> List[Dict[str, Any]]:  # Each recommended configuration, the search spend when it was made, and what SCOPE had observed of it by then
    points, spend, seen, position = [], 0.0, {}, 0
    history = sorted(optimizer.history, key=lambda r: r.timestep)
    for rec in sorted(optimizer.recommendations, key=lambda r: r.timestep):
        while position < len(history) and history[position].timestep < rec.timestep:
            h = history[position]
            position += 1
            seen.setdefault(json.dumps(h.config, sort_keys=True), {})[h.query] = (h.cost, h.score)
            if h.config != optimizer._reference_config:
                spend += h.cost
        observed = seen.get(json.dumps(rec.config, sort_keys=True), {})
        n = len(observed)
        points.append({"timestep": rec.timestep, "config": rec.config, "search_spend": spend, "observed_queries": n, "observed_accuracy": sum(s for _, s in observed.values()) / n if n else None, "observed_mean_cost": sum(c for c, _ in observed.values()) / n if n else None})
    return points


def pareto(points: List[Dict[str, Any]]) -> List[Dict[str, Any]]:  # The points no other point beats on both cost (lower) and accuracy (higher), cheapest first
    best, frontier = -1.0, []
    for point in sorted(points, key=lambda p: (p["mean_cost"], -p["accuracy"])):
        if point["accuracy"] > best:
            frontier.append(point)
            best = point["accuracy"]
    return frontier


def frontiers(optimizer, queries: int, threshold: float) -> Dict[str, Any]:
    """Two Pareto frontiers, computed after the search from what SCOPE holds, without changing it. `measured`: configurations SCOPE observed on every query, with their real accuracy and cost; the reference is one of them. `estimated`: every configuration, from SCOPE's own surrogate model; a model's belief, where `measured` is a measurement, and most configurations were only ever seen on a few queries."""
    full: Dict[str, Dict[int, Any]] = {}
    for h in optimizer.history:
        full.setdefault(json.dumps(h.config, sort_keys=True), {})[h.query] = (h.cost, h.score)
    measured = []
    for key, seen in full.items():
        if len(seen) == queries:
            measured.append({"config": json.loads(key), "accuracy": sum(s for _, s in seen.values()) / queries, "mean_cost": sum(c for c, _ in seen.values()) / queries})
    X = optimizer.surrogate.generate_all_candidates()
    mu_c, mu_s = optimizer.surrogate.get_avg_cost_score(X)
    estimated = [{"config": optimizer.surrogate.decode_vector(X[i]), "accuracy": float(mu_s[i]), "mean_cost": float(mu_c[i])} for i in range(X.size(0))]
    for point in measured + estimated:
        point["feasible"] = point["accuracy"] >= threshold
    return {"measured": pareto(measured), "measured_all": len(measured), "estimated": pareto(estimated), "estimated_all": len(estimated)}


def main(benchmark: Benchmark, split: str, argv):
    survivors = SURVIVORS.get(benchmark.name, DEFAULT_SURVIVORS)
    ap = argparse.ArgumentParser(prog=f"run.py scope {benchmark.name}")
    ap.add_argument("--max-price", type=float, default=settings.max_price(benchmark.name), help=f"USD SCOPE may spend on its search, the reference excluded (default {settings.max_price(benchmark.name)}, from settings.py)")
    ap.add_argument("--eps", type=float, default=EPS, help=f"quality allowed below the reference (default {EPS}, as in the paper)")
    ap.add_argument("--seed", type=int, default=SEED, help=f"random seed (default {SEED})")
    ap.add_argument("--iterations", type=int, default=UNLIMITED, help="most main-loop iterations (default: no limit, so the search runs until the budget is spent; SCOPE's own runner stops at 100, or 160 for UniDM-DT)")
    ap.add_argument("--early-stop-patience", type=float, default=EARLY_STOP_PATIENCE, help=f"stop when the best configuration has not changed for this many times the number of queries in query-evaluations (default {EARLY_STOP_PATIENCE:g}; SCOPE's own is 30; 0 turns it off, so only the budget stops the run)")
    ap.add_argument("--calibration-model", help="base model of the calibration; must be in settings.MODELS (default: the cheapest)")
    ap.add_argument("--workers", type=int, default=settings.WORKERS, help=f"queries run in parallel (default {settings.WORKERS}, from settings.py)")
    ap.add_argument("--fresh", action="store_true", help="discard an unfinished run of the same command instead of resuming it")
    ap.add_argument("--dry-run", action="store_true", help="fake every LLM call: checks the plumbing, costs nothing, saves nothing; no saved reference is needed")
    args = ap.parse_args(argv)
    if args.dry_run and args.iterations == UNLIMITED:
        args.iterations = DRY_RUN_ITERATIONS
    if args.calibration_model and args.calibration_model not in POOL:
        raise SystemExit(f"{args.calibration_model} is not in settings.MODELS")
    if args.dry_run:
        os.environ["MSP_DRY_RUN"] = "1"
    else:
        settings.load_api_keys()

    reference_model = strongest_model()
    reference = None if args.dry_run else load_reference(benchmark, split, reference_model)  # stops here, before anything is spent, when there is none
    SCOPEOptimizer = load_scope_optimizer()
    name = benchmark.name if split == benchmark.default_split else f"{benchmark.name}_{split}"
    queries = benchmark.queries(split)
    model_pool = [{"name": m.name, "vendor": m.vendor, "price_in": m.price_in, "price_out": m.price_out} for m in settings.MODELS]
    search = {"mode": "scope++", "iterations": args.iterations, "early_stop_patience": args.early_stop_patience if args.early_stop_patience > 0 else None, "configs_to_survive": survivors, "B_c": 1.0, "B_g": 1.0, "lambda_reg": LAMBDA_REG, "eps": args.eps, "seed": args.seed, "budget": args.max_price, "reference_model": reference_model, "calibration_model": args.calibration_model or models_cheapest_first()[0]}
    run_settings = {"version": benchmark.version(), "split": split, "queries": [q.id for q in queries], "pool": model_pool, "effort": settings.EFFORT, **{k: v for k, v in search.items() if k not in ("budget", "iterations", "early_stop_patience")}}  # the budget, the iteration limit and the early stop only decide when to stop, so a run can be resumed with another of them
    store = None if args.dry_run else RunStore(SYSTEM, f"{name}-{settings_key(**run_settings)}", fresh=args.fresh)
    spent_before = store.billed_before("search") if store else 0.0
    tracker = Tracker(budget=args.max_price, spent_before=spent_before)
    code = ag.run_log.fingerprint(ag.__file__, ag.run_log.__file__, __file__, benchmark.source_file, EXPERIMENTS / "benchmarks" / "core.py", SCOPE_PATH / "src" / "optimizers" / "BaseOptimizer.py", SCOPE_PATH / "src" / "optimizers" / "AIspecific" / "SCOPEOptimizer.py", SCOPE_PATH / "src" / "optimizers" / "AIspecific" / "QueryLevelGP.py")
    with ag.run_log.start_run(SYSTEM, name, LOGS, prices=POOL, args={**vars(args), "benchmark": benchmark.name, "split": split}, search=search, model_pool=model_pool, effort=settings.EFFORT, pipeline_version=benchmark.version(), code=code, run_id=store.run_id if store else None, attempt=store.attempts if store else None) as run:
        cache = ResultCache(store.cache_path) if store else None

        def on_new(result: QueryResult) -> None:  # saves the spend after every query, so a crash loses at most the queries in flight
            if store:
                store.save_billed({"search": tracker.spent})

        run.event("queries", ids=[q.id for q in queries])
        if store and store.resumed:
            tracker.log(f"resuming an unfinished run (attempt {store.attempts}): ${spent_before:.4f} billed by earlier attempts; its results are reused for free. Use --fresh to start over")
        adapter = ScopeBenchmark(benchmark, queries, tracker, cache, args.workers, reference, on_new, run.set_phase)
        random.seed(args.seed)
        latest: Dict[str, str] = {}
        stops: List[str] = []  # SCOPE's own words when it stops itself: [EarlyStop] or [Budget]
        iterations_run = [0]

        def on_line(line: str) -> None:
            if line.startswith(("[EarlyStop", "[Budget")):
                stops.append(line.strip())
            elif line.startswith("[Iter "):
                iterations_run[0] += 1

        try:
            with contextlib.redirect_stdout(PrintCapture(run, tracker, SHOWN, lambda line: display(line, latest), on_line)):
                optimizer = SCOPEOptimizer(benchmark=adapter, threshold=0.0, n_iter=args.iterations, budget=args.max_price, seed=args.seed, results_dir=str(RESULTS / SYSTEM), lambda_reg=LAMBDA_REG, B_c=1.0, B_g=1.0, reference_model_name=reference_model, calibration_model_name=args.calibration_model, configs_to_survive=survivors, mode="scope++", early_stop_patience=search["early_stop_patience"])
                threshold = optimizer.select_threshold(reference_model=reference_model, eps=args.eps)
                recorded = optimizer._record_recommendation
                shown: List[Dict[str, str]] = []

                def record(config):  # SCOPE's own call, then a line when the best configuration changes: it is what every candidate is compared with
                    recorded(config)
                    if not shown or shown[-1] != config:
                        shown.append(dict(config))
                        tracker.log("  -> best so far: " + ", ".join(f"{m.name}={config[m.name]}" for m in benchmark.modules) + f" | cost {latest.get('cost')}, quality {latest.get('quality')}, mu_g {latest.get('mu_g')}")
                optimizer._record_recommendation = record
                optimizer.optimize()
        finally:
            tracker.close()
            if store:
                store.save_billed({"search": tracker.spent})
            if cache:
                cache.close()

        billed = spent_before + tracker.spent
        points = trajectory(optimizer)
        front = frontiers(optimizer, len(queries), threshold)
        final = points[-1] if points else None
        if stops and stops[0].startswith("[EarlyStop"):
            stop = "early stop"
        elif stops:
            stop = "search budget spent"
        elif args.iterations != UNLIMITED and iterations_run[0] >= args.iterations:
            stop = "iteration limit reached"
        else:
            stop = "finished"
        detail = stops[0] if stops else None
        print(f"\nReference ({reference_model} on every module): accuracy {100 * optimizer._reference_score:.1f}%, threshold {100 * threshold:.1f}%")
        if final:
            accuracy = "not observed" if final["observed_accuracy"] is None else f"{100 * final['observed_accuracy']:.1f}%"
            cost = "not observed" if final["observed_mean_cost"] is None else f"{final['observed_mean_cost']:.6f} USD per query"
            print("SCOPE's configuration: " + ", ".join(f"{a}={m}" for a, m in final["config"].items()))
            print(f"Observed on {final['observed_queries']} of {len(queries)} queries: accuracy {accuracy}, cost {cost}")
        print(f"\nPareto frontier, measured on all {len(queries)} queries ({front['measured_all']} configurations; * = within the threshold):")
        for point in front["measured"]:
            print(f"  {'*' if point['feasible'] else ' '} accuracy {100 * point['accuracy']:5.1f}%  cost {point['mean_cost']:.6f}  " + ", ".join(f"{a}={m}" for a, m in point["config"].items()))
        print(f"Pareto frontier by SCOPE's own model, all {front['estimated_all']} configurations (estimates, not measurements):")
        for point in front["estimated"]:
            print(f"  {'*' if point['feasible'] else ' '} accuracy {100 * point['accuracy']:5.1f}%  cost {point['mean_cost']:.6f}  " + ", ".join(f"{a}={m}" for a, m in point["config"].items()))
        print(f"Stopped: {stop}" + (f" ({detail})" if detail else "") + f" after {iterations_run[0]} iterations. Billed for this run in USD: {billed:.4f}" + (f" over {store.attempts} attempts" if store and store.attempts > 1 else "") + ". The reference is billed separately.")
        result_file = None
        if not args.dry_run:
            data = {"benchmark": benchmark.name, "split": split, "version": benchmark.version(), "search": search, "effort": settings.EFFORT, "model_pool": model_pool, "modules": [m.name for m in benchmark.modules], "queries": len(queries), "reference": {"model": reference_model, "accuracy": optimizer._reference_score, "mean_cost": reference["summary"]["mean_cost"], "billed_separately": reference["billed"]}, "threshold": threshold, "stop_reason": stop, "stop_detail": detail, "iterations_run": iterations_run[0], "final": final, "frontier": front, "trajectory": points, "billed": {"search": billed}, "attempts": store.attempts, "scope_counted_spend": optimizer.money_counter, "history": [r._asdict() for r in optimizer.history], "run_log": str(run.path), "code": code}
            result_file = result_path(SYSTEM, name, args.seed)
            result_file.parent.mkdir(parents=True, exist_ok=True)
            result_file.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
            store.conclude()
            print(f"Results: {result_file}")
        run.event("stop", reason=stop, detail=detail, iterations_run=iterations_run[0], iteration_limit=None if args.iterations == UNLIMITED else args.iterations, early_stop_patience=search["early_stop_patience"], spent=billed, budget=args.max_price)
        run.event("search_done", stop_reason=stop, threshold=threshold, reference_accuracy=optimizer._reference_score, final=final, frontier=front, trajectory=points)
        run.event("spend", billed={"search": billed}, this_attempt={"search": tracker.spent}, result_file=None if result_file is None else str(result_file))
        print(f"Run log: {run.path}")
