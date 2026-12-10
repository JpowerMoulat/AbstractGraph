"""LLAMBO (Liu et al., ICLR 2024) on any benchmark, searching for the most accurate configuration. This file is only the adapter: the released optimizer stays in its own repository, by default in a LLAMBO folder next to AbstractGraph (set LLAMBO_PATH for another place), and its code runs unchanged. Needs langchain-core, tiktoken, aiohttp and scipy.

    python experiments/run.py llambo unidm_di --dry-run          # checks the plumbing, no API calls
    python experiments/run.py llambo unidm_dt                    # the real run, until the benchmark's budget in settings.MAX_PRICES is spent
    python experiments/run.py llambo unidm_dt --trials 25        # at most the 25 trials of LLAMBO's own experiments

LLAMBO is a Bayesian optimiser for hyperparameters in which an LLM proposes candidates and predicts their score. Here every module of the pipeline is one hyperparameter, an integer choosing its model, with the models numbered from cheapest to most expensive. The score is the accuracy on the search queries, to be maximised; cost plays no part in it. Settings are those of LLAMBO's tutorial and Bayesmark runner: the discriminative surrogate, 10 candidates, 2 templates, 10 generations, alpha 0.1 and 5 initial configurations, which are drawn at random.

What differs from the released setup:
- Its LLM calls, both its candidate proposals and its surrogate's predictions, go to settings.LLAMBO_SURROGATE_MODEL through AbstractGraph (the released code was written for an old OpenAI library and GPT-3.5). Its n generations are n calls, and its temperature and reply limit are not sent, as current reasoning models reject them. Only the discriminative surrogate works, as the generative one needs log probabilities from a completion model.
- A reply that repeats the literal "## configuration ##" before its configuration has it replaced by "##", so LLAMBO can read the proposal.
- LLAMBO's own rate limiter, set for the authors' account, is switched off.
- The task is described in the one free text its prompts offer, the model's name: the pipeline, its steps and what each number stands for. The prompt setting is its "no_context", because the other settings describe a tabular dataset and ask it to avoid the smallest and largest value of every range, which here are the cheapest and the strongest model.
- It stops when the search budget is spent (its own LLM calls included), after --trials trials, or when it has proposed nothing new for STALL trials in a row.

The returned configuration is the most accurate one measured, the cheaper of equals. Results go to results/llambo/<run name>_seed<seed>_result.json and the run log to logs/. The identical command resumes after a crash: its evaluations and LLM replies are reused, so it takes the same path, and the run's cache is deleted when it concludes."""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import contextvars
import importlib
import itertools
import json
import math
import os
import random
import sys
import threading
import types
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import abstract_graph as ag
import settings
from benchmarks.core import EXPERIMENTS, POOL, Benchmark, summarize
from optimizers.caching import CallStore, ResultCache, RunStore, evaluate_cached, result_path, settings_key
from optimizers.progress import PrintCapture, Tracker

SYSTEM = "llambo"
LOGS = EXPERIMENTS / "logs"
LLAMBO_PATH = Path(os.getenv("LLAMBO_PATH") or EXPERIMENTS.parent.parent / "LLAMBO")
RELEASED = {"sm_mode": "discriminative", "n_candidates": 10, "n_templates": 2, "n_gens": 10, "alpha": 0.1, "n_initial_samples": 5}  # as in LLAMBO's tutorial and exp_bayesmark/run_bayesmark.py
PROMPT_SETTING = "no_context"  # see the docstring
STALL = 10  # trials in a row without a new configuration after which the search stops
UNLIMITED = 10 ** 9  # trials: without --trials the budget is what stops a run
FAILED_SHARE = 0.05  # an evaluation with more failed queries than this share stops the run, so an outage is not scored as inaccuracy
ACTIVE: Dict[str, "Replies"] = {}  # the running search, which the replaced LLM layer calls into
ECHO = "## configuration ##"  # the format LLAMBO's proposal prompt asks for, which some models repeat word for word before the configuration, so LLAMBO's parser would read the word


class Stop(Exception):  # Ends the search; the message says why
    def __init__(self, reason: str, detail: str):
        super().__init__(detail)
        self.reason, self.detail = reason, detail


def models_cheapest_first() -> List[str]:  # The models in the order of their numbers
    return [m.name for m in sorted(settings.MODELS, key=lambda m: settings.TYPICAL_TOKENS_IN * m.price_in + settings.TYPICAL_TOKENS_OUT * m.price_out)]


def task_context(benchmark: Benchmark, models: List[str], queries: int) -> Dict[str, Any]:  # What LLAMBO is told about the problem; "model" is the only free text its prompts include, and the tabular fields are not used with PROMPT_SETTING
    steps = "; ".join(f"{m.name} ({m.description})" for m in benchmark.modules)
    numbers = ", ".join(f"{i} = {name}" for i, name in enumerate(models))
    description = f"pipeline of language models. {benchmark.description} Its steps run in this order: {steps}. Each hyperparameter is one step and chooses the language model that step runs on: {numbers}, numbered from cheapest to most expensive"
    return {"model": description, "task": "classification", "tot_feats": 0, "cat_feats": 0, "num_feats": 0, "n_classes": 0, "num_samples": queries, "metric": "accuracy", "lower_is_better": False,
            "hyperparameter_constraints": {m.name: ["int", "linear", [0, len(models) - 1]] for m in benchmark.modules}}


class Replies:
    """Stands in for the OpenAI library LLAMBO calls: each distinct request is answered once through AbstractGraph and billed, and is reused when a run resumes."""

    def __init__(self, model: str, modules: List[str], calls: CallStore, tracker: Tracker, workers: int, dry_run: bool, on_billed):
        self.model, self.modules, self.calls, self.tracker, self.dry_run, self.on_billed = model, modules, calls, tracker, dry_run, on_billed
        self.pool = ThreadPoolExecutor(max_workers=max(1, workers))
        self.lock = threading.Lock()
        self.asked: Dict[str, int] = {}  # how often each prompt has been asked, so asking again gives new replies, in a resumed run too
        self.billed = 0.0
        self.error: Exception | None = None  # the last failed call, to tell an outage from a search with nothing left

    def _fake(self, prompt: str, key: str) -> str:  # A well-formed reply for dry runs
        rng = random.Random(key)
        if prompt.rstrip().endswith("Performance:"):
            return f"## {rng.random():.6f} ##"
        return "## " + ", ".join(f"{module}: {rng.randrange(len(settings.MODELS))}" for module in self.modules) + " ##"

    def _one(self, system: str, prompt: str, key: str) -> Dict[str, Any]:
        def compute() -> Dict[str, Any]:
            if self.dry_run:
                return {"output": self._fake(prompt, key), "in": 0, "out": 0}
            response = ag.LLM(self.model, effort=settings.EFFORT).call(prompt, system, tags={"role": "llambo"})
            cost = ag.cost_usd([response.usage], POOL)
            self.tracker.record_call(cost)
            with self.lock:
                self.billed += cost
                self.on_billed()
            return {"output": response.text, "in": response.usage.input_tokens, "out": response.usage.output_tokens}
        return self.calls.once(key, compute)

    async def acreate(self, messages, n: int = 1, **_) -> Dict[str, Any]:  # openai.ChatCompletion.acreate as LLAMBO uses it
        system, prompt = messages[0]["content"], messages[-1]["content"]
        group = settings_key(kind="llambo", model=self.model, system=system, prompt=prompt)
        with self.lock:
            occurrence = self.asked.get(group, 0)
            self.asked[group] = occurrence + 1
        loop = asyncio.get_running_loop()
        try:
            replies = await asyncio.gather(*(loop.run_in_executor(self.pool, self._one, system, prompt, f"llambo:{group}:{occurrence}:{i}") for i in range(n)))
        except Exception as error:  # LLAMBO retries; a retry asks for the same replies again
            with self.lock:
                self.error, self.asked[group] = error, occurrence
            raise
        used_in, used_out = sum(r["in"] for r in replies), sum(r["out"] for r in replies)
        return {"choices": [{"message": {"content": r["output"].replace(ECHO, "##", 1)}} for r in replies], "usage": {"prompt_tokens": used_in, "completion_tokens": used_out, "total_tokens": used_in + used_out}}


class _Session:  # openai.aiosession as LLAMBO uses it
    def __init__(self):
        self.current = contextvars.ContextVar("session", default=None)

    def set(self, session):
        self.current.set(session)

    def get(self):
        return self.current.get()


def load_released_llambo():  # LLAMBO's class, imported with our LLM layer in place of the old OpenAI library, and with its langchain names taken from langchain-core
    if not (LLAMBO_PATH / "llambo" / "llambo.py").exists():
        raise SystemExit(f"LLAMBO was not found in {LLAMBO_PATH}; set LLAMBO_PATH to its folder")
    openai = types.ModuleType("openai")
    openai.ChatCompletion = types.SimpleNamespace(acreate=lambda **kwargs: ACTIVE["replies"].acreate(**kwargs))
    openai.aiosession = _Session()
    try:
        prompts = importlib.import_module("langchain_core.prompts")
        importlib.import_module("tiktoken"), importlib.import_module("aiohttp"), importlib.import_module("scipy")
    except ImportError as error:
        raise SystemExit(f"LLAMBO needs another package: {error}. Install langchain-core, tiktoken, aiohttp and scipy")
    langchain = types.ModuleType("langchain")
    langchain.PromptTemplate, langchain.FewShotPromptTemplate = prompts.PromptTemplate, prompts.FewShotPromptTemplate
    saved = {name: sys.modules.get(name) for name in ("openai", "langchain")}
    added = [name for name in ("OPENAI_API_TYPE", "OPENAI_API_VERSION", "OPENAI_API_BASE", "OPENAI_API_KEY") if name not in os.environ]
    os.environ.update({name: "unused" for name in added})  # LLAMBO reads them while importing
    sys.modules.update(openai=openai, langchain=langchain)
    sys.path.append(str(LLAMBO_PATH))
    try:
        released = importlib.import_module("llambo.llambo").LLAMBO
        importlib.import_module("llambo.rate_limiter").RateLimiter.add_request = lambda self, *args, **kwargs: None  # its limits are those of the authors' GPT-3.5 account and made the search sleep; our API clients retry on rate limits themselves
        return released
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
        for name in added:
            os.environ.pop(name, None)


def main(benchmark: Benchmark, split: str, argv):
    ap = argparse.ArgumentParser(prog=f"run.py llambo {benchmark.name}")
    ap.add_argument("--max-price", type=float, default=settings.max_price(benchmark.name), help=f"USD for the whole search, LLAMBO's own LLM calls included: no new configuration is evaluated after this; a running evaluation finishes, so it can overshoot (default {settings.max_price(benchmark.name)}, from settings.py)")
    ap.add_argument("--trials", type=int, default=UNLIMITED, help="most trials after the initial configurations (default: no limit; LLAMBO's own experiments use 25)")
    ap.add_argument("--queries", type=int, default=settings.QUERIES, help=f"the first n queries of the split after the fixed shuffle (default {settings.QUERIES}, from settings.py; the whole split if it is smaller)")
    ap.add_argument("--surrogate-model", default=settings.LLAMBO_SURROGATE_MODEL, help=f"the model behind LLAMBO's own proposals and predictions; must be in settings.MODELS (default {settings.LLAMBO_SURROGATE_MODEL}, from settings.py)")
    ap.add_argument("--seed", type=int, default=settings.SEED, help=f"seed of the random initial configurations (default {settings.SEED}, from settings.py)")
    ap.add_argument("--workers", type=int, default=settings.WORKERS, help=f"calls run in parallel (default {settings.WORKERS}, from settings.py)")
    ap.add_argument("--fresh", action="store_true", help="discard an unfinished run of the same command instead of resuming it")
    ap.add_argument("--dry-run", action="store_true", help="fake every LLM call: checks the plumbing, costs nothing, saves nothing")
    args = ap.parse_args(argv)
    if args.surrogate_model not in POOL:
        raise SystemExit(f"LLAMBO_SURROGATE_MODEL {args.surrogate_model} must be in settings.MODELS, so its cost can be counted")
    if args.dry_run:
        os.environ["MSP_DRY_RUN"] = "1"
    else:
        settings.load_api_keys()

    released = load_released_llambo()
    name = benchmark.name if split == benchmark.default_split else f"{benchmark.name}_{split}"
    queries = benchmark.queries(split, min(args.queries, benchmark.splits[split]))
    models = models_cheapest_first()
    modules = [m.name for m in benchmark.modules]
    context = task_context(benchmark, models, len(queries))
    space = len(models) ** len(modules)
    model_pool = [{"name": m.name, "vendor": m.vendor, "price_in": m.price_in, "price_out": m.price_out} for m in settings.MODELS]
    search = {**RELEASED, "prompt_setting": PROMPT_SETTING, "llambo_model": args.surrogate_model, "seed": args.seed, "stall": STALL, "task": context["model"]}
    run_settings = {"version": benchmark.version(), "split": split, "queries": [q.id for q in queries], "pool": model_pool, "effort": settings.EFFORT, **search}  # the budget and the number of trials only decide when to stop, so a run can be resumed with others
    store = None if args.dry_run else RunStore(SYSTEM, f"{name}-{settings_key(**run_settings)}", fresh=args.fresh)
    before = {item: store.billed_before(item) if store else 0.0 for item in ("pipeline", "llambo")}
    tracker = Tracker(budget=args.max_price, spent_before=sum(before.values()))
    cache = ResultCache(store.cache_path) if store else None
    calls = CallStore(store.cache_path if store else None)
    attempt = {"pipeline": 0.0, "llambo": 0.0}
    billing = threading.Lock()

    def save_billed():  # After every call and query, so a crash loses nothing that was billed
        with billing:
            attempt["llambo"] = replies.billed
            attempt["pipeline"] = tracker.spent - replies.billed
            if store:
                store.save_billed(attempt)

    replies = Replies(args.surrogate_model, modules, calls, tracker, args.workers, args.dry_run, save_billed)
    ACTIVE["replies"] = replies
    trials: List[Dict[str, Any]] = []
    evaluated: Dict[tuple, Dict[str, Any]] = {}
    stalled = [0]
    code = ag.run_log.fingerprint(ag.__file__, ag.run_log.__file__, __file__, benchmark.source_file, EXPERIMENTS / "benchmarks" / "core.py", LLAMBO_PATH / "llambo")
    with ag.run_log.start_run(SYSTEM, name, LOGS, prices=POOL, args={**vars(args), "benchmark": benchmark.name, "split": split}, search=search, model_pool=model_pool, effort=settings.EFFORT, pipeline_version=benchmark.version(), code=code, run_id=store.run_id if store else None, attempt=store.attempts if store else None) as run:
        run.event("queries", ids=[q.id for q in queries])

        def evaluate(config: Dict[str, Any]):  # LLAMBO's black box: the accuracy of one configuration on the search queries
            numbers = tuple(min(len(models) - 1, max(0, round(float(v)))) if v is not None and math.isfinite(float(v)) else 0 for v in (config.get(m) for m in modules))  # a proposal outside the ranges, which LLAMBO's fallback can pass on, is moved inside
            assignment = {m: models[i] for m, i in zip(modules, numbers)}
            new = numbers not in evaluated
            number = len(trials) + 1
            replayed = calls.get(f"trial:{number}") is not None  # an earlier attempt of this run finished the trial, so the budget is judged by what had been spent then
            if new and not replayed and tracker.over_budget():
                raise Stop("search budget spent", f"the spend reached the budget of ${args.max_price:.2f}")
            label = f"llambo trial {number}: " + ", ".join(assignment.values())
            run.set_phase(label)
            if new:
                results = evaluate_cached(tracker, cache, benchmark, queries, assignment, label, workers=args.workers, on_new=lambda result: save_billed())
                failed = [r.error for r in results if r.error]
                if len(failed) > FAILED_SHARE * len(results):
                    raise RuntimeError(f"{len(failed)} of {len(results)} queries failed, so the run stops here; run the same command again to resume. First error: {failed[0]}")
                evaluated[numbers] = summarize(results)
            stalled[0] = 0 if new else stalled[0] + 1
            stats = evaluated[numbers]
            save_billed()
            spend = calls.once(f"trial:{number}", lambda: {"spend": tracker.spent_before + tracker.spent})["spend"]  # kept, so a resumed run reports what had been spent when the trial first ran
            trials.append({"trial": number, "initial": number <= RELEASED["n_initial_samples"], "config": assignment, "accuracy": stats["accuracy"], "mean_cost": stats["mean_cost"], "new": new, "spend_after": spend})
            run.event("trial", **trials[-1])
            tracker.log(f"trial {number}: {', '.join(assignment.values())}: accuracy {100 * stats['accuracy']:.1f}%, cost {stats['mean_cost']:.6f} per query" + ("" if new else " (measured before)"))
            if len(evaluated) == space:
                raise Stop("every configuration measured", f"all {space} configurations have been measured")
            if spend > args.max_price:  # also after a repeated configuration, as LLAMBO's own calls cost money in every trial
                raise Stop("search budget spent", f"the spend reached the budget of ${args.max_price:.2f}")
            if stalled[0] >= STALL:
                raise Stop("nothing new proposed", f"the last {STALL} trials proposed only configurations measured before")
            return {m: i for m, i in zip(modules, numbers)}, {"score": stats["accuracy"], "generalization_score": stats["accuracy"]}

        def initial(n: int) -> List[Dict[str, int]]:  # Random distinct configurations, the same for the same seed
            every = list(itertools.product(range(len(models)), repeat=len(modules)))
            return [dict(zip(modules, numbers)) for numbers in random.Random(args.seed).sample(every, min(n, len(every)))]

        if store and store.resumed:
            tracker.log(f"resuming an unfinished run (attempt {store.attempts}): ${tracker.spent_before:.4f} billed by earlier attempts; its evaluations and replies are reused for free. Use --fresh to start over")
        stop, detail = "trial limit reached", f"after {args.trials} trials"
        try:
            with contextlib.redirect_stdout(PrintCapture(run, tracker)), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                optimizer = released(context, n_trials=args.trials, init_f=initial, bbox_eval_f=evaluate, chat_engine=args.surrogate_model, prompt_setting=PROMPT_SETTING, **RELEASED)
                optimizer.optimize()
        except Stop as reason:
            stop, detail = reason.reason, reason.detail
        except Exception as error:
            if "failed to generate candidate points" not in str(error) or replies.error is not None:
                if replies.error is not None:
                    raise RuntimeError(f"an LLM call of LLAMBO's failed, so the run stops here; run the same command again to resume. Error: {replies.error}") from error
                raise
            stop, detail = "nothing new proposed", "LLAMBO could not get new candidate configurations from its model"
        finally:
            tracker.close()
            save_billed()
            replies.pool.shutdown(wait=False, cancel_futures=True)

        billed = {item: before[item] + attempt[item] for item in before}
        billed["total"] = billed["pipeline"] + billed["llambo"]
        best = max(trials, key=lambda t: (t["accuracy"], -t["mean_cost"])) if trials else None
        final = None if best is None else {"config": best["config"], "observed_queries": len(queries), "observed_accuracy": best["accuracy"], "observed_mean_cost": best["mean_cost"], "trial": best["trial"]}
        if final:
            print("\nLLAMBO's most accurate configuration: " + ", ".join(f"{a}={m}" for a, m in final["config"].items()))
            print(f"Observed on {len(queries)} queries: accuracy {100 * final['observed_accuracy']:.1f}%, cost {final['observed_mean_cost']:.6f} USD per query (trial {final['trial']})")
        print(f"Stopped: {stop} ({detail}) after {len(trials)} evaluations of {len(evaluated)} configurations. Billed for this run in USD: pipeline {billed['pipeline']:.4f}, LLAMBO's own calls {billed['llambo']:.4f}, total {billed['total']:.4f}" + (f" over {store.attempts} attempts" if store and store.attempts > 1 else "") + ".")
        calls.close()
        if cache:
            cache.close()
        result_file = None
        if not args.dry_run and final:
            data = {"benchmark": benchmark.name, "split": split, "version": benchmark.version(), "search": {**search, "budget": args.max_price, "trials": None if args.trials == UNLIMITED else args.trials}, "effort": settings.EFFORT, "model_pool": model_pool, "modules": modules, "queries": len(queries), "stop_reason": stop, "stop_detail": detail, "final": final, "trials": trials, "billed": billed, "attempts": store.attempts, "run_log": str(run.path), "code": code}
            result_file = result_path(SYSTEM, name, args.seed)
            result_file.parent.mkdir(parents=True, exist_ok=True)
            result_file.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
            store.conclude()
            print(f"Results: {result_file}")
        run.event("stop", reason=stop, detail=detail, trials=len(trials), spent=billed["total"], budget=args.max_price)
        run.event("search_done", stop_reason=stop, final=final, trials=len(trials))
        run.event("spend", billed=billed, this_attempt=dict(attempt), result_file=None if result_file is None else str(result_file))
        print(f"Run log: {run.path}")
