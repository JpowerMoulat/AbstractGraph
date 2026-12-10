"""Graphs from the experiment results.

    python experiments/analysis/plot.py                              # every graph of every benchmark with results
    python experiments/analysis/plot.py simpleqa                     # every graph of one benchmark
    python experiments/analysis/plot.py quality simpleqa             # one kind of graph
    python experiments/analysis/plot.py quality-time simpleqa        # quality against optimization time
    python experiments/analysis/plot.py accuracy-cost simpleqa       # accuracy against cost per query
    python experiments/analysis/plot.py llambo                       # LLAMBO against Ebocs, for every benchmark LLAMBO has results on
    python experiments/analysis/plot.py cost unidm_dt --seeds 42 43
    python experiments/analysis/plot.py simpleqa --format png pdf

Without a kind of graph, all of them are drawn. Graphs go to experiments/exports/graphs/<benchmark>/. By default every seed with a result is shown, so a benchmark can be plotted while its runs are still coming in; seeds run on another number of queries than the rest are left out. The threshold and the reference come from SCOPE's result, or from the saved reference when SCOPE has no result for the seed. Accuracy is measured on the search queries.

quality and cost: every configuration the three systems measured on all queries, as a point at the search spend where that measurement was complete: its accuracy, or its billed cost per query on a logarithmic y axis. A point is filled if the configuration reaches SCOPE's threshold and hollow if not. The thin line joins SCOPE's and Ebocs's points in order; LLMSelector measures several configurations at once, one for every model at the module a step tunes, so its points share a spend and are not joined. Configurations dropped before all queries are left out. The dashed line is the reference's accuracy or cost.

quality-time: quality against the time spent optimizing, in minutes, instead of the search spend. It is the time the run logs show from the start of the search until the configuration was first measured on all queries, added up over every attempt of a resumed run, leaving out gaps over 15 minutes (a sleeping computer) and the time between attempts. SCOPE's reference run is not included. It depends on how fast the model APIs answered when the run was made.

accuracy-cost: every configuration the three systems measured on all queries, with its billed cost per query on a logarithmic x axis and its accuracy on the y axis; search spend and time do not show. The diamond is the reference and the dashed line SCOPE's threshold.

llambo: LLAMBO and Ebocs alone, quality against search spend: every configuration each measured on all queries (filled if it reaches SCOPE's threshold, hollow if not), and as a line the most accurate one so far. LLAMBO's spend is as its result records it, its own LLM calls included; a dotted line marks where its random starting configurations end. A second graph puts the same configurations' billed cost per query on a logarithmic x axis against their accuracy. Graphs go to experiments/exports/graphs/LLAMBO/, two per benchmark; they are also drawn with all graphs of a benchmark.

best-quality: the accuracy of the configuration each system holds against its search spend. The dashed line is SCOPE's threshold.

- SCOPE: the configuration it would return at that moment, from the result's trajectory. It minimises cost above a threshold, so its line may go down.
- Ebocs: the most accurate configuration measured on all queries so far.
- LLMSelector: the allocation after its last finished step, which is what it returns when its spending cap is reached.

Spend: SCOPE's is its own count and leaves out the reference run; Ebocs's is read from the run logs and includes the load estimator; LLMSelector's is read from the run logs and includes the diagnoser. LLMSelector saves nothing about the configurations it tries on the way, so they are rebuilt by replaying its logged replies through the pipeline, without calling a model.

Nothing is cut off: every graph shows each system's whole run. The search budget Ebocs and SCOPE were given is marked in each; LLMSelector may spend twice that. In quality, cost and best-quality a line stands at the budget and the spend beyond it is shaded. In quality-time a green line stands where LLMSelector had spent that budget. In accuracy-cost LLMSelector's configurations measured after it are faded.

A new kind of graph is a function (benchmark, seeds) -> matplotlib figure, added to GRAPHS."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from functools import lru_cache, partial
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, PercentFormatter

EXPERIMENTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXPERIMENTS))  # for the benchmarks, which replaying LLMSelector's logs runs
EPS = 0.01  # the share of the reference's accuracy the threshold gives up, as in the SCOPE adapter
RESULTS, LOGS, OUT = EXPERIMENTS / "results", EXPERIMENTS / "logs", EXPERIMENTS / "exports" / "graphs"
STYLES = {"ebocs": {"label": "Ebocs", "color": "#2a78d6", "marker": "o"}, "scope": {"label": "SCOPE", "color": "#eb6834", "marker": "s"}, "llmselector": {"label": "LLMSelector", "color": "#1baf7a", "marker": "^"}}
TEST = re.compile(r"^\s*(\S+ \S+ -> [^\s,:]+(?:, \S+ \S+ -> [^\s,:]+)*): \d+ queries, fixed ")
POINT = re.compile(r"^\s*(?:start|staircase point \d+): (.+?), accuracy [\d.]+%")
IDLE = 900  # a gap in a log longer than this many seconds is not counted as optimization time
KINDS = ("run_start", "queries", "message", "phase", "llm_call", "load_estimate", "stop", "search_done", "spend", "run_end")  # every kind of log event, for the clock


def load(system: str, benchmark: str, seed: int) -> dict | None:  # The saved result of one run, or None if there is none
    path = RESULTS / system / f"{benchmark}_seed{seed}_result.json"
    return json.loads(path.read_text()) if path.exists() else None


def goal(benchmark: str, seed: int) -> dict | None:  # The threshold and the reference's model, accuracy and cost per query: as SCOPE used them for the seed, else from the newest saved reference
    scope = load("scope", benchmark, seed)
    if scope:
        return {"threshold": scope["threshold"], "model": scope["reference"]["model"], "accuracy": scope["reference"]["accuracy"], "cost": scope["reference"]["mean_cost"]}
    saved = sorted((RESULTS / "reference").glob(f"{benchmark}_*.json"), key=lambda p: p.stat().st_mtime)
    if not saved:
        return None
    reference = json.loads(saved[-1].read_text())
    return {"threshold": (1 - EPS) * reference["summary"]["accuracy"], "model": reference["model"], "accuracy": reference["summary"]["accuracy"], "cost": reference["summary"]["mean_cost"]}


def events(path: Path, kinds: tuple):  # The log's events of the given kinds, in order
    wanted = tuple(f'"event": "{kind}"' for kind in kinds)
    with open(path, encoding="utf-8") as f:
        for line in f:
            if any(w in line[:60] for w in wanted):
                yield json.loads(line)


def log_chain(system: str, benchmark: str, result: dict) -> list:  # The logs of every attempt that makes up the saved run: same run id, up to the result's own log, starting over after --fresh or a finished run
    last = LOGS / Path(result["run_log"]).name
    run_id = next(events(last, ("run_start",)))["run_id"]
    chain = []
    for path in sorted(LOGS.glob(f"{system}_{benchmark}_2*.jsonl"), key=lambda p: p.name[-28:]):
        if path.name.endswith("_dry.jsonl") or path.name[-28:] > last.name[-28:]:
            continue
        start = next(events(path, ("run_start",)), None)
        if not start or start.get("run_id") != run_id:
            continue
        if start["args"].get("fresh"):
            chain = []
        chain.append(path)
        if path != last and any(e.get("status") == "ok" for e in events(path, ("run_end",))):
            chain = []
    return chain


def attempts(system: str, benchmark: str, result: dict) -> list:  # log_chain, or, when its calls do not add up to what was billed (a run whose id changed on the way), every paid log of the seed up to the result's own
    def billed_in(paths):
        return sum(e.get("cost_usd") or 0.0 for path in paths for e in events(path, ("llm_call",)))

    billed = result["billed"]["search" if system == "scope" else "total"]
    chain = log_chain(system, benchmark, result)
    if abs(billed_in(chain) - billed) <= 0.05 * billed:
        return chain
    last = LOGS / Path(result["run_log"]).name
    seed = next(events(last, ("run_start",)))["args"].get("seed", 42)
    by_seed = []
    for path in sorted(LOGS.glob(f"{system}_{benchmark}_2*.jsonl"), key=lambda p: p.name[-28:]):
        start = None if path.name.endswith("_dry.jsonl") or path.name[-28:] > last.name[-28:] else next(events(path, ("run_start",)), None)
        if start and start["args"].get("seed", 42) == seed:
            by_seed = [] if start["args"].get("fresh") else by_seed
            if path == last or billed_in([path]) > 0:
                by_seed.append(path)
    return min((chain, by_seed), key=lambda paths: abs(billed_in(paths) - billed))


def timeline(paths: list):  # (minutes of optimization so far, event) for every event of the attempts, in order
    clock = 0.0
    for path in paths:
        before = 0.0
        for e in events(path, KINDS):
            if 0 <= e["elapsed_s"] - before < IDLE:
                clock += e["elapsed_s"] - before
            before = e["elapsed_s"]
            yield clock / 60, e


def ebocs_measurements(benchmark: str, result: dict) -> tuple:  # [(USD billed so far, minutes so far, measured configuration)] for each configuration measured on all queries, when first measured, and the total billed in the logs
    agents = result["agent_names"]
    measured = {tuple(p["config"]): p for p in result["measured"]}
    spent, found, current = 0.0, {}, None
    for minutes, e in timeline(attempts("ebocs", benchmark, result)):
        if e["event"] == "run_start":
            current = None
        elif e["event"] == "llm_call":
            spent += e.get("cost_usd") or 0.0
        elif e["event"] == "message":
            config = None
            if point := POINT.match(e["text"]):
                config = current = tuple(m.strip() for m in point.group(1).split(","))
            elif current and (test := TEST.match(e["text"])):
                changes = {agent: new for agent, _, _, new in (change.split() for change in test.group(1).split(", "))}
                config = tuple(changes.get(agent, model) for agent, model in zip(agents, current))
            if config in measured and config not in found:
                found[config] = (spent, minutes)
    if missing := len(measured) - len(found):
        print(f"  warning: {benchmark}: {missing} of Ebocs's {len(measured)} measured configurations were not found in its logs")
    return sorted(((usd, minutes, measured[config]) for config, (usd, minutes) in found.items()), key=lambda item: item[0]), spent


def ebocs_line(benchmark: str, seed: int) -> list:  # [(USD, accuracy, cost per query)] steps: the most accurate configuration measured so far
    result = load("ebocs", benchmark, seed)
    if result is None:
        return []
    measurements, logged = ebocs_measurements(benchmark, result)
    total = result["billed"]["total"]
    if abs(logged - total) > 0.03 * total:
        print(f"  warning: {benchmark} seed {seed}: Ebocs's logs add up to ${logged:.2f}, its result says ${total:.2f}")
    line, held = [], None
    for usd, _, point in measurements:
        if held is None or point["accuracy"] > held["accuracy"]:
            held = point
            line.append((usd, point["accuracy"], point["mean_cost"]))
    return line + [(total, *line[-1][1:])] if line else []


def scope_line(benchmark: str, seed: int) -> list:  # [(USD, accuracy, cost per query)] steps
    result = load("scope", benchmark, seed)
    if result is None:
        return []
    line = [(t["search_spend"], t["observed_accuracy"], t["observed_mean_cost"]) for t in result["trajectory"]]
    return line + [(max(result["scope_counted_spend"], line[-1][0]), result["final"]["observed_accuracy"], result["final"]["observed_mean_cost"])]


@lru_cache(maxsize=None)
def scope_configs(benchmark: str, seed: int) -> list:  # [(USD, accuracy, cost per query, minutes)] of every configuration SCOPE measured on all queries, when its last query was done; the reference is left out
    result = load("scope", benchmark, seed)
    if result is None:
        return []
    first, last = {}, {}  # configuration -> query -> minutes of its first full result; configuration -> minutes of its last call
    for minutes, e in timeline(attempts("scope", benchmark, result)):
        if e["event"] == "llm_call" and e.get("phase", "").startswith("scope "):
            config = tuple(m.strip() for m in e["phase"].split(": ", 1)[1].split(","))
            last[config] = minutes
            if e["module"] == result["modules"][-1] and not e.get("error"):
                first.setdefault(config, {}).setdefault(e["query"], minutes)
    queries = len(result["queries"]) if isinstance(result["queries"], list) else result["queries"]
    reference = result["reference"]["mean_cost"] * queries  # the history holds the reference's calls too, which the search does not pay for
    total, seen, points = 0.0, {}, []
    for entry in result["history"]:
        total += entry["cost"]
        done = seen.setdefault(tuple(sorted(entry["config"].items())), {})
        if entry["query"] in done:
            continue
        done[entry["query"]] = (entry["cost"], entry["score"])
        if len(done) == queries and set(dict(entry["config"]).values()) != {result["reference"]["model"]}:
            config = tuple(entry["config"][module] for module in result["modules"])
            full = len(first.get(config, {})) >= queries  # the first time every query had a result, as a resumed run may call some again
            finished = max(first[config].values()) if full else last.get(config)
            if finished is None:
                print(f"  warning: {benchmark} seed {seed}: no calls in SCOPE's logs for a measured configuration, so it has no time")
            points.append((max(total - reference, 0.0), sum(score for _, score in done.values()) / queries, sum(cost for cost, _ in done.values()) / queries, finished))
    return points


@lru_cache(maxsize=None)
def ebocs_configs(benchmark: str, seed: int) -> list:  # [(USD, accuracy, cost per query, minutes)] of every configuration Ebocs measured on all queries
    result = load("ebocs", benchmark, seed)
    return [(usd, p["accuracy"], p["mean_cost"], minutes) for usd, minutes, p in ebocs_measurements(benchmark, result)[0]] if result else []


@lru_cache(maxsize=None)
def llmselector_run(benchmark: str, seed: int) -> tuple:  # LLMSelector's run as two lists of (USD, accuracy, cost per query, minutes): every configuration it measured on all queries (in each finished step, every model at the module it tuned), and the allocation it held after each step
    result = load("llmselector", benchmark, seed)
    if result is None:
        return [], []
    import abstract_graph as ag
    import benchmarks
    b = benchmarks.get(benchmark)
    if b.version() != result["version"]:
        print(f"  warning: {benchmark} seed {seed}: the pipeline has changed since LLMSelector ran, so only its returned configuration is shown")
        last = max(minutes for minutes, _ in timeline(attempts("llmselector", benchmark, result)))
        only = [(result["billed"]["total"], result["final"]["observed_accuracy"], result["final"]["observed_mean_cost"], last)]
        return only, only
    replies, ids = {}, []  # (query, model, system prompt, prompt) -> [(reply, billed USD)] in the order of the calls
    spent, at = 0.0, {}  # step number -> (USD billed, minutes) at its last call
    for minutes, e in timeline(attempts("llmselector", benchmark, result)):
        if e["event"] == "llm_call":
            spent += e.get("cost_usd") or 0.0
            if step := re.match(r"llmselector step (\d+):", e.get("phase") or ""):
                at[int(step.group(1))] = (spent, minutes)
        if e["event"] == "queries":
            ids = e["ids"]
        elif e["event"] == "llm_call" and e.get("role") == "agent" and not e.get("error"):
            replies.setdefault((e["query"], e["model"], e.get("system_prompt"), e["prompt"]), []).append((e.get("response") or "", e.get("cost_usd") or 0.0))
    queries = {q.id: q for split in b.splits for q in b.load(split)}
    done, asking = {}, {}  # (query, module, model, inputs) -> (output, USD), or None when a reply was never logged

    def replay(llm, user_prompt, sys_prompt=None, tags=None):  # stands in for LLM.call: the logged reply to this prompt
        logged = replies[(asking["query"], llm.model_name, sys_prompt, user_prompt)]
        asking["used"] = reply = logged[min(asking["attempt"], len(logged) - 1)]
        return ag.LLMResponse(text=reply[0], usage=ag.Usage(llm.model_name))

    def module_output(query, module, model, outputs):  # As LLMSelector ran it: normalised, and a broken reply asked for once more
        state = {**benchmarks.initial_state(query), **{i: outputs[i] for i in module.inputs}}
        key = (query.id, module.name, model, tuple(outputs[i] for i in module.inputs))
        if key not in done:
            usd = 0.0
            try:
                for attempt in range(2):
                    asking.update(query=query.id, attempt=attempt)
                    raw, _ = benchmarks.run_module(b, module.name, model, state)
                    usd += asking["used"][1]
                    output = b.normalize(module.name, raw) if b.normalize else raw
                    if b.valid is None or b.valid(module.name, output):
                        break
                done[key] = (output, usd)
            except KeyError:
                done[key] = None
        return done[key]

    steps = len(result["steps"])
    after = [None] * (steps + 1)  # (USD, minutes) once step n was done; a step whose calls were all cached costs nothing, so it ends where the one before did
    for number in range(1, steps + 1):
        after[number] = at.get(number)
    for number in range(steps, 0, -1):  # never later than a following step, as a resumed run may repeat a failed call of an earlier one
        following = after[number + 1] if number < steps else None
        if after[number] and following:
            after[number] = (min(after[number][0], following[0]), min(after[number][1], following[1]))
    for number in range(1, steps + 1):
        after[number] = after[number] or after[number - 1] or (0.0, 0.0)
    pool = [m["name"] for m in result["model_pool"]]
    final = tuple(result["final"]["config"][name] for name in result["modules"])
    tried = {}  # configuration -> the first step that measured it
    for number, step in enumerate(result["steps"], 1):
        position = result["modules"].index(step["module"])
        for model in pool:
            tried.setdefault(tuple(model if i == position else m for i, m in enumerate(step["from"])), number)
    tried.setdefault(final, steps)
    real, points, lost = ag.LLM.call, {}, 0
    ag.LLM.call = replay
    try:
        for config in tried:
            correct, total = 0, 0.0
            for query_id in ids:
                outputs = {}
                for module, model in zip(b.modules, config):
                    answer = module_output(queries[query_id], module, model, outputs)
                    if answer is None:
                        break
                    outputs[module.name] = answer[0]
                    total += answer[1]
                if len(outputs) < len(b.modules):
                    break
                correct += bool(b.is_correct(queries[query_id], outputs[b.output_module]))
            else:
                usd, minutes = after[tried[config]]
                points[config] = (usd, correct / len(ids), total / len(ids), minutes)
                continue
            lost += 1
    finally:
        ag.LLM.call = real
    if lost:
        print(f"  warning: {benchmark} seed {seed}: {lost} of LLMSelector's {len(tried)} configurations could not be rebuilt from its logs")
    returned = points.get(final)
    if returned and (abs(returned[1] - result["final"]["observed_accuracy"]) > 1e-9 or abs(returned[2] - result["final"]["observed_mean_cost"]) > 0.01 * result["final"]["observed_mean_cost"]):
        print(f"  warning: {benchmark} seed {seed}: the rebuilt returned configuration ({returned[1]:.4f}, ${returned[2]:.6f}) differs from the result ({result['final']['observed_accuracy']:.4f}, ${result['final']['observed_mean_cost']:.6f})")
    if steps and abs(after[steps][0] - result["billed"]["total"]) > 0.03 * result["billed"]["total"]:
        print(f"  warning: {benchmark} seed {seed}: LLMSelector's logs add up to ${after[steps][0]:.2f} at its last step, its result says ${result['billed']['total']:.2f}")
    held = []
    for number in range(1, steps + 1):
        config = tuple(result["steps"][number]["from"]) if number < steps else final
        if config in points:
            held.append((after[number][0], points[config][1], points[config][2], after[number][1]))
    return sorted(points.values()), held


def search_budget(benchmark: str, seed: int) -> float:  # The USD Ebocs and SCOPE were given in this seed's runs, else the one in settings.py
    if ebocs := load("ebocs", benchmark, seed):
        return ebocs["args"]["max_price"]
    if scope := load("scope", benchmark, seed):
        return scope["search"]["budget"]
    import settings
    return settings.max_price(benchmark)


def accuracy_cost(benchmark: str, seeds: list) -> plt.Figure:  # One panel per seed: accuracy against cost per query of every configuration measured
    fig, axes = plt.subplots(1, len(seeds), figsize=(max(8.0, 4.6 * len(seeds)), 4.8), sharex=True, sharey=True, squeeze=False)
    handles = {}
    for ax, seed in zip(axes[0], seeds):
        if target := goal(benchmark, seed):
            handles["threshold"] = ax.axhline(target["threshold"], color="#8a8982", linewidth=1, linestyle=(0, (5, 4)), label="SCOPE threshold")
            handles["reference"] = ax.plot(target["cost"], target["accuracy"], "D", color="#1b1b19", markersize=7, linestyle="none", zorder=4, label=f"Reference ({target['model']} everywhere)")[0]
        scope = load("scope", benchmark, seed)
        ebocs = load("ebocs", benchmark, seed)
        points = {"ebocs": [(p["accuracy"], p["mean_cost"]) for p in ebocs["measured"]] if ebocs else [],
                  "scope": [(p[1], p[2]) for p in scope_configs(benchmark, seed)],
                  "llmselector": [(p[1], p[2]) for p in llmselector_run(benchmark, seed)[0] if p[0] <= search_budget(benchmark, seed)]}
        late = [(p[1], p[2]) for p in llmselector_run(benchmark, seed)[0] if p[0] > search_budget(benchmark, seed)]
        if late:
            handles["late"] = ax.plot([c for _, c in late], [a for a, _ in late], STYLES["llmselector"]["marker"], color=STYLES["llmselector"]["color"], markersize=6, markeredgecolor="white", markeredgewidth=0.6, linestyle="none", alpha=0.35, zorder=3, label="LLMSelector, after the search budget")[0]
        for system, found in points.items():
            if found:
                style = STYLES[system]
                handles[system] = ax.plot([c for _, c in found], [a for a, _ in found], style["marker"], color=style["color"], markersize=6, markeredgecolor="white", markeredgewidth=0.6, linestyle="none", alpha=0.85, zorder=3, label=style["label"])[0]
        style_axes(ax, seed)
        ax.set_xlabel("Cost per query (USD, log scale)")
    first = axes[0][0]
    first.set_xscale("log")
    first.xaxis.set_major_locator(LogLocator(subs=(1.0, 3.0)))
    first.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "$" + f"{v:.5f}".rstrip("0")))
    first.xaxis.set_minor_formatter(NullFormatter())
    first.set_ylabel("Accuracy on search queries")
    low, high = first.get_ylim()
    first.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1 if high - low < 0.05 else 0))
    fig.suptitle(f"{benchmark}: accuracy against cost per query of every configuration measured", fontsize=12)
    order = [handles[k] for k in ("ebocs", "scope", "llmselector", "late", "reference", "threshold") if k in handles]
    fig.legend(handles=order, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    return fig


def all_configs(benchmark: str, seeds: list, metric: str = "cost", against: str = "spend") -> plt.Figure:  # One panel per seed: the accuracy or the cost per query of every configuration measured, against the search spend or the optimization time when it was measured
    column, across = {"accuracy": 1, "cost": 2}[metric], {"spend": 0, "time": 3}[against]
    fig, axes = plt.subplots(1, len(seeds), figsize=(max(8.0, 4.6 * len(seeds)), 4.8), sharex=True, sharey=True, squeeze=False)
    handles, spends = {}, []
    for ax, seed in zip(axes[0], seeds):
        target, budget = goal(benchmark, seed), search_budget(benchmark, seed)
        threshold = target["threshold"] if target else None
        if target:
            handles["level"] = ax.axhline(target[metric], color="#8a8982", linewidth=1, linestyle=(0, (5, 4)), label=f"Reference ({target['model']} everywhere)")
        found = {"llmselector": llmselector_run(benchmark, seed)[0], "scope": scope_configs(benchmark, seed), "ebocs": ebocs_configs(benchmark, seed)}
        for system, points in found.items():
            points = sorted((p for p in points if p[across] is not None), key=lambda p: p[across])
            if points:
                style = STYLES[system]
                spends += [budget * 1.08] + [p[0] * 1.03 for p in points]
                if system != "llmselector":
                    ax.plot([p[across] for p in points], [p[column] for p in points], color=style["color"], linewidth=0.8, alpha=0.35)
                for passes in (True, False):
                    chosen = [p for p in points if threshold is None or (p[1] >= threshold) == passes]
                    if chosen:
                        ax.plot([p[across] for p in chosen], [p[column] for p in chosen], style["marker"], linestyle="none", markersize=6, markeredgewidth=1.4, markeredgecolor=style["color"], markerfacecolor=style["color"] if passes else "white")
                handles[system] = Line2D([], [], color=style["color"], marker=style["marker"], linestyle="none", markersize=7, label=style["label"])
        style_axes(ax, seed)
        if against == "spend":
            handles["budget"] = budget_line(ax, budget)
        else:
            ax.set_xlabel("Optimization time (minutes)")
            if (spent_at := budget_minutes(benchmark, seed, budget)) is not None:
                handles["budget"] = ax.axvline(spent_at, color="#0f6b4a", linewidth=1.3, linestyle=(0, (4, 2)), label="LLMSelector has spent the search budget")
    if metric == "cost":
        cost_axis(axes[0][0])
    else:
        accuracy_axis(axes[0][0])
    if against == "spend":
        axes[0][0].set_xlim(0, max(spends, default=None))  # set after the shading, which would widen it
    else:
        axes[0][0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))  # minutes, not the dollars the other graphs have
    handles["passes"] = Line2D([], [], color="#55544f", marker="D", linestyle="none", markersize=6, label="filled: reaches the threshold")
    handles["fails"] = Line2D([], [], color="#55544f", marker="D", linestyle="none", markersize=6, markerfacecolor="white", label="hollow: below it")
    what = "cost per query" if metric == "cost" else "accuracy"
    fig.suptitle(f"{benchmark}: {what} of every configuration measured, in the order of {'search spend' if against == 'spend' else 'optimization time'}", fontsize=12)
    order = [handles[k] for k in ("ebocs", "scope", "llmselector", "passes", "fails", "level", "budget") if k in handles]
    fig.legend(handles=order, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    return fig


def budget_line(ax: plt.Axes, budget: float) -> Line2D:  # Marks where the search budget is spent: a line, its amount, and shading beyond it; call before the x limit is set
    ax.axvspan(budget, budget * 100, color="#55544f", alpha=0.07, linewidth=0, zorder=0)
    ax.annotate(f"budget ${budget:g}", xy=(budget, 0), xycoords=("data", "axes fraction"), xytext=(-3, 4), textcoords="offset points", rotation=90, ha="right", va="bottom", fontsize=8.5, color="#33322f")
    return ax.axvline(budget, color="#33322f", linewidth=1.3, linestyle=(0, (4, 2)), label="Search budget (beyond it shaded)")


def budget_minutes(benchmark: str, seed: int, budget: float) -> float | None:  # The optimization time at which LLMSelector had spent the search budget, or None if it never spent more
    result = load("llmselector", benchmark, seed)
    if not result:
        return None
    spent = 0.0
    for minutes, e in timeline(attempts("llmselector", benchmark, result)):
        if e["event"] == "llm_call":
            spent += e.get("cost_usd") or 0.0
            if spent > budget:
                return minutes
    return None


def style_axes(ax: plt.Axes, seed: int) -> None:
    ax.set_title(f"Seed {seed}", fontsize=11)
    ax.grid(color="#ecebe5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Search budget spent (USD)")


def money_axis(ax: plt.Axes) -> None:  # The x axis, shared by the panels
    ax.set_xlim(left=0)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))


def cost_axis(ax: plt.Axes) -> None:  # A logarithmic cost per query, with the x axis
    money_axis(ax)
    ax.set_yscale("log")
    ax.set_ylabel("Cost per query (USD, log scale)")
    ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "$" + f"{v:.5f}".rstrip("0")))
    ax.yaxis.set_minor_formatter(NullFormatter())


def accuracy_axis(ax: plt.Axes) -> None:  # The accuracy in percent, with the x axis
    money_axis(ax)
    ax.set_ylabel("Accuracy on search queries")
    low, high = ax.get_ylim()
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1 if high - low < 0.05 else 0))  # a narrow range needs a decimal, or ticks repeat


def best_quality(benchmark: str, seeds: list) -> plt.Figure:  # One panel per seed: the accuracy of the configuration each system holds against its search spend
    fig, axes = plt.subplots(1, len(seeds), figsize=(max(7.0, 4.6 * len(seeds)), 4.6), sharex=True, sharey=True, squeeze=False)
    handles, spends = {}, []
    for ax, seed in zip(axes[0], seeds):
        budget = search_budget(benchmark, seed)
        if target := goal(benchmark, seed):
            handles["level"] = ax.axhline(target["threshold"], color="#8a8982", linewidth=1, linestyle=(0, (5, 4)), label="SCOPE threshold")
        for system, line in (("llmselector", llmselector_run(benchmark, seed)[1]), ("scope", scope_line(benchmark, seed)), ("ebocs", ebocs_line(benchmark, seed))):
            if line:
                style = STYLES[system]
                x, y = [p[0] for p in line], [p[1] for p in line]
                spends += [budget * 1.08, x[-1] * 1.03]
                handles[system] = ax.step(x, y, where="post", color=style["color"], linewidth=2, marker=None, label=style["label"])[0]
                ax.plot(x[-1], y[-1], style["marker"], color=style["color"], markersize=9 if system == "llmselector" else 7, markeredgecolor="white", zorder=4)
        style_axes(ax, seed)
        handles["budget"] = budget_line(ax, budget)
    accuracy_axis(axes[0][0])
    axes[0][0].set_xlim(0, max(spends, default=None))
    fig.suptitle(f"{benchmark}: quality of the configuration held against search spend (Ebocs: most accurate so far)", fontsize=12)
    order = [handles[k] for k in ("ebocs", "scope", "llmselector", "level", "budget") if k in handles]
    fig.legend(handles=order, loc="lower center", ncol=len(order), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    return fig


LLAMBO_STYLE = {"label": "LLAMBO", "color": "#d4437f", "marker": "D"}
LLAMBO_FOLDER = "LLAMBO"  # the folder of the LLAMBO graphs, beside the benchmarks'


def llambo_seeds(benchmark: str) -> list:  # The seeds LLAMBO has a result for on the benchmark
    return sorted(int(re.match(rf"{benchmark}_seed(\d+)_result\.json", path.name).group(1)) for path in (RESULTS / "llambo").glob(f"{benchmark}_seed*_result.json"))


def llambo_quality(benchmark: str, seeds: list) -> plt.Figure:  # One panel per seed: the accuracy of what LLAMBO and Ebocs measured, and the best so far, against search spend
    fig, axes = plt.subplots(1, len(seeds), figsize=(max(9.0, 4.8 * len(seeds)), 5.2), sharex=True, sharey=True, squeeze=False)
    handles, spends = {}, []
    for ax, seed in zip(axes[0], seeds):
        result, ebocs, target = load("llambo", benchmark, seed), load("ebocs", benchmark, seed), goal(benchmark, seed)
        if ebocs and len(ebocs["query_ids"]) != result["queries"]:
            print(f"  warning: {benchmark} seed {seed}: LLAMBO searched on {result['queries']} queries and Ebocs on {len(ebocs['query_ids'])}, so their accuracies do not compare")
        threshold = target["threshold"] if target else None
        if target:
            handles["level"] = ax.axhline(target["accuracy"], color="#8a8982", linewidth=1, linestyle=(0, (5, 4)), label=f"Reference ({target['model']} everywhere)")
        trials = [t for t in result["trials"] if t["new"]]
        own = [(t["spend_after"], t["accuracy"]) for t in trials]
        best, held = [], 0.0
        for usd, accuracy in own:
            held = max(held, accuracy)
            best.append((usd, held))
        best.append((result["billed"]["total"], held))
        runs = {"llambo": (LLAMBO_STYLE, own, best), "ebocs": (STYLES["ebocs"], [(p[0], p[1]) for p in ebocs_configs(benchmark, seed)], [(p[0], p[1]) for p in ebocs_line(benchmark, seed)])}
        for system, (style, points, line) in runs.items():
            if not points:
                continue
            spends += [line[-1][0] * 1.03]
            ax.step([p[0] for p in line], [p[1] for p in line], where="post", color=style["color"], linewidth=1.8, alpha=0.75)
            for passes in (True, False):
                chosen = [p for p in points if threshold is None or (p[1] >= threshold) == passes]
                if chosen:
                    ax.plot([p[0] for p in chosen], [p[1] for p in chosen], style["marker"], linestyle="none", markersize=7, markeredgewidth=1.5, markeredgecolor=style["color"], markerfacecolor=style["color"] if passes else "white", zorder=4)
            handles[system] = Line2D([], [], color=style["color"], marker=style["marker"], markersize=7, linewidth=1.8, label=style["label"])
        initial = [t["spend_after"] for t in trials if t["initial"]]
        if initial:
            handles["initial"] = ax.axvline(max(initial), color=LLAMBO_STYLE["color"], linewidth=1.1, linestyle=(0, (1, 2)), label="LLAMBO's random start ends")
        budget = result["search"]["budget"]
        spends.append(budget * 1.08)
        handles["budget"] = budget_line(ax, budget)
        style_axes(ax, seed)
    accuracy_axis(axes[0][0])
    axes[0][0].set_xlim(0, max(spends))
    fig.suptitle(f"{benchmark}: quality against search budget spent, LLAMBO and Ebocs", fontsize=12)
    handles["passes"] = Line2D([], [], color="#55544f", marker="o", linestyle="none", markersize=6, label="filled: reaches the threshold")
    handles["fails"] = Line2D([], [], color="#55544f", marker="o", linestyle="none", markersize=6, markerfacecolor="white", label="hollow: below it")
    order = [handles[k] for k in ("ebocs", "llambo", "passes", "fails", "level", "budget", "initial") if k in handles]
    fig.legend(handles=order, loc="lower center", ncol=2 if len(seeds) == 1 else 4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.19 if len(seeds) == 1 else 0.14, 1, 0.95))
    return fig


def llambo_accuracy_cost(benchmark: str, seeds: list) -> plt.Figure:  # One panel per seed: accuracy against cost per query of every configuration LLAMBO and Ebocs measured
    fig, axes = plt.subplots(1, len(seeds), figsize=(max(9.0, 4.8 * len(seeds)), 5.0), sharex=True, sharey=True, squeeze=False)
    handles = {}
    for ax, seed in zip(axes[0], seeds):
        if target := goal(benchmark, seed):
            handles["threshold"] = ax.axhline(target["threshold"], color="#8a8982", linewidth=1, linestyle=(0, (5, 4)), label="SCOPE threshold")
            handles["reference"] = ax.plot(target["cost"], target["accuracy"], "D", color="#1b1b19", markersize=8, linestyle="none", zorder=4, label=f"Reference ({target['model']} everywhere)")[0]
        result, ebocs = load("llambo", benchmark, seed), load("ebocs", benchmark, seed)
        found = {"ebocs": (STYLES["ebocs"], [(p["mean_cost"], p["accuracy"]) for p in ebocs["measured"]] if ebocs else []), "llambo": ({**LLAMBO_STYLE, "marker": "^"}, [(t["mean_cost"], t["accuracy"]) for t in result["trials"] if t["new"]])}
        for system, (style, points) in found.items():
            if points:
                handles[system] = ax.plot([p[0] for p in points], [p[1] for p in points], style["marker"], color=style["color"], markersize=7, markeredgecolor="white", markeredgewidth=0.7, linestyle="none", alpha=0.9, zorder=3, label=style["label"])[0]
        style_axes(ax, seed)
        ax.set_xlabel("Cost per query (USD, log scale)")
    first = axes[0][0]
    first.set_xscale("log")
    first.xaxis.set_major_locator(LogLocator(subs=(1.0, 3.0)))
    first.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "$" + f"{v:.5f}".rstrip("0")))
    first.xaxis.set_minor_formatter(NullFormatter())
    first.set_ylabel("Accuracy on search queries")
    low, high = first.get_ylim()
    first.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1 if high - low < 0.05 else 0))
    fig.suptitle(f"{benchmark}: accuracy against cost per query, LLAMBO and Ebocs", fontsize=12)
    order = [handles[k] for k in ("ebocs", "llambo", "reference", "threshold") if k in handles]
    fig.legend(handles=order, loc="lower center", ncol=2 if len(seeds) == 1 else 4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.12 if len(seeds) == 1 else 0.09, 1, 0.95))
    return fig


def draw_llambo(benchmark: str, seeds: list, args) -> None:  # Draws the LLAMBO graphs of a benchmark into the LLAMBO folder
    folder = args.out / LLAMBO_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    for name, draw in (("quality", llambo_quality), ("accuracy-cost", llambo_accuracy_cost)):
        fig = draw(benchmark, seeds)
        for ext in args.format:
            path = folder / f"{name}_{benchmark}.{ext}"
            fig.savefig(path, dpi=180)
            print(path)
        plt.close(fig)


GRAPHS = {"quality": partial(all_configs, metric="accuracy"), "quality-time": partial(all_configs, metric="accuracy", against="time"), "cost": partial(all_configs, metric="cost"), "accuracy-cost": accuracy_cost, "best-quality": best_quality}


def searched(system: str, result: dict) -> int:  # How many queries a saved run searched on
    if system == "llmselector":
        return result["final"]["observed_queries"]
    queries = result["query_ids"] if system == "ebocs" else result["queries"]
    return queries if isinstance(queries, int) else len(queries)


def available(benchmark: str | None = None) -> dict:  # benchmark -> seeds with a result on the benchmark's usual number of queries
    found = {}
    for system in STYLES:
        for path in (RESULTS / system).glob("*_seed*_result.json"):
            name, seed = re.match(r"(.+)_seed(\d+)_result\.json", path.name).groups()
            if benchmark in (None, name):
                found.setdefault(name, []).append((int(seed), searched(system, json.loads(path.read_text()))))
    usual = {name: Counter(n for _, n in runs).most_common(1)[0][0] for name, runs in found.items()}
    return {name: sorted({seed for seed, n in runs if n == usual[name]}) for name, runs in sorted(found.items())}


def draw_graph(graph: str, benchmark: str, seeds: list, args) -> None:  # Draws one graph and saves it in the benchmark's folder, replacing the earlier one
    fig = GRAPHS[graph](benchmark, seeds)
    folder = args.out / benchmark
    folder.mkdir(parents=True, exist_ok=True)
    for ext in args.format:
        path = folder / f"{graph}_{benchmark}.{ext}"
        fig.savefig(path, dpi=180)
        print(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Graphs from the experiment results")
    ap.add_argument("what", nargs="*", help=f"kinds of graph ({', '.join(GRAPHS)}, llambo; default: all) and benchmarks (default: every benchmark with results), in any order")
    ap.add_argument("--seeds", type=int, nargs="+", help="default: every seed with a result")
    ap.add_argument("--format", nargs="+", default=["png"], choices=("png", "pdf", "svg"))
    ap.add_argument("--out", type=Path, default=OUT, help="the folder that gets one subfolder per benchmark")
    args = ap.parse_args()
    found = available()
    kinds = [word for word in args.what if word in GRAPHS or word == "llambo"]
    benchmarks = [word for word in args.what if word not in kinds]
    if unknown := [b for b in benchmarks if b not in found]:
        raise SystemExit(f"{', '.join(unknown)}: neither a kind of graph ({', '.join(GRAPHS)}, llambo) nor a benchmark with results ({', '.join(found)})")
    for benchmark in benchmarks or found:
        for graph in kinds or GRAPHS:
            if graph != "llambo":
                draw_graph(graph, benchmark, args.seeds or found[benchmark], args)
        if (not kinds or "llambo" in kinds) and (seeds := [s for s in llambo_seeds(benchmark) if not args.seeds or s in args.seeds]):
            draw_llambo(benchmark, seeds, args)


if __name__ == "__main__":
    main()
