"""Graphs from the experiment results.

    python experiments/analysis/plot.py                              # every graph: the side-by-side figures, and cost for every benchmark with results
    python experiments/analysis/plot.py simpleqa                     # cost and cost-time for one benchmark
    python experiments/analysis/plot.py cost-time unidm_dt           # cost against optimization time
    python experiments/analysis/plot.py quality-all                  # the three benchmarks' quality side by side, in quality_all.png at the top of the output folder
    python experiments/analysis/plot.py quality-time-all             # the same against optimization time, in quality-time_all.png
    python experiments/analysis/plot.py quality-stack-all            # quality-all above quality-time-all in one figure, in quality_stack_all.png
    python experiments/analysis/plot.py current                      # cost, quality and quality-time of the configuration Ebocs and SCOPE measured last, without LLMSelector, in experiments/exports/graphs/current/
    python experiments/analysis/plot.py frontier-all                 # the three benchmarks' mean frontiers side by side, in frontier_all_mean.png at the top of the output folder
    python experiments/analysis/plot.py cost unidm_dt --seeds 42 43
    python experiments/analysis/plot.py simpleqa --format png pdf

Without a kind of graph, all of them are drawn. quality-all, quality-time-all and frontier-all put every benchmark side by side in one figure at the top of the output folder; cost is one figure per benchmark. Graphs go to resources/ in the thesis folder (C:\\Users\\jonac\\Documents\\OneDrive\\Thesis Report\\resources), one subfolder per benchmark, or to experiments/exports/graphs/ when that folder is not there; --out chooses another. By default every seed with a result is shown, so a benchmark can be plotted while its runs are still coming in; seeds run on another number of queries than the rest are left out. The threshold and the reference come from SCOPE's result, or from the saved reference when SCOPE has no result for the seed. Accuracy is measured on the search queries.

quality and cost: one panel with a line for each system: the best accuracy measured on all queries so far, or the billed cost per query, on a logarithmic y axis, of the configuration the run measured last on all queries, against the search spend, averaged over the seeds. Each seed's run is a step function that changes when a configuration's measurement on all queries is complete and keeps its last value after its last one; the line is the mean of those step functions from where every seed has measured a configuration, with a band from the lowest seed to the highest, and ends with the system's marker where the last seed's last configuration was measured. Configurations dropped before all queries are left out. The dashed line is the reference's accuracy or cost, averaged over the seeds.

In quality, LLMSelector's best so far is over every configuration it measured, one for every model at the module each step tunes. In cost, its line is the allocation it holds after each finished step, which is what it returns when its spending cap is reached, rather than the configurations it tries on the way. It turns dotted where at least one seed has spent more than the search budget: at the budget in quality and cost, and at the first seed's time of doing so in quality-time.

quality-time: quality against the time spent optimizing, in minutes, instead of the search spend; a configuration's time is the time the run logs show from the start of the search until the configuration was first measured on all queries, added up over every attempt of a resumed run, leaving out gaps over 15 minutes (a sleeping computer) and the time between attempts. SCOPE's reference run is not included. It depends on how fast the model APIs answered when the run was made.

frontier-all: one panel per benchmark, side by side, of every configuration the three systems measured on all queries, by billed cost per query and accuracy. The diamond is the reference and the dashed line SCOPE's threshold. Each run's Pareto frontier is the highest accuracy it measured at or below each cost per query; each system gets the mean of its runs' frontiers, with cost shown per 1,000 queries, as a line (an attainment curve) and a band from the worst run to the best. A run that has measured nothing as cheap counts as reaching nothing there, so the line starts where every run has a configuration and never goes down; it ends, with the system's marker, at the cost where it reaches its highest accuracy, and the band ends where neither the best nor the worst run improves any more; the band's lower edge follows the line until every run has one. A system with one seed shows that seed. LLMSelector's configurations beyond the search budget are included.

Spend: SCOPE's is its own count and leaves out the reference run; Ebocs's is read from the run logs and includes the load estimator; LLMSelector's is read from the run logs and includes the diagnoser. LLMSelector saves nothing about the configurations it tries on the way, so they are rebuilt by replaying its logged replies through the pipeline, without calling a model.

Nothing is cut off: every graph shows each system's whole run. In quality and cost a line stands at the search budget Ebocs and SCOPE were given and the spend beyond it is shaded.

A new kind of graph is a function (benchmark, seeds) -> matplotlib figure, added to GRAPHS."""
from __future__ import annotations

import argparse
import json
import math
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
RESULTS, LOGS = EXPERIMENTS / "results", EXPERIMENTS / "logs"
THESIS = Path("/mnt/c/Users/jonac/Documents/OneDrive/Thesis Report")  # the thesis folder on Windows (C:\\Users\\jonac\\Documents\\OneDrive\\Thesis Report), seen from WSL
OUT = THESIS / "resources" if (THESIS / "resources").is_dir() else EXPERIMENTS / "exports" / "graphs"  # where every graph goes: one subfolder per benchmark, the combined frontier at the top; the exports folder when the thesis folder is not there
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


def measured_points(system: str, benchmark: str, seed: int) -> list:  # [(cost per query, accuracy)] of every configuration a run measured on all queries
    if system == "ebocs":
        result = load("ebocs", benchmark, seed)
        return [(p["mean_cost"], p["accuracy"]) for p in result["measured"]] if result else []
    if system == "scope":
        return [(p[2], p[1]) for p in scope_configs(benchmark, seed)]
    return [(p[2], p[1]) for p in llmselector_run(benchmark, seed)[0]]


def frontier_at(points: list, costs: list) -> list:  # The run's Pareto frontier as a step function: the best accuracy measured at or below each cost, None below its cheapest configuration
    points = sorted(points)
    best, out, i = None, [], 0
    for cost in costs:
        while i < len(points) and points[i][0] <= cost:
            best = points[i][1] if best is None else max(best, points[i][1])
            i += 1
        out.append(best)
    return out


def frontier_panel(ax: plt.Axes, benchmark: str, seeds: list) -> dict:  # Draws each system's mean frontier over the seeds, with a band from its worst run to its best, on one axis; returns the legend handles
    handles = {}
    if target := goal(benchmark, seeds[0]):
        handles["threshold"] = ax.axhline(target["threshold"], color="#8a8982", linewidth=1, linestyle=(0, (5, 4)), label="SCOPE threshold")
        handles["reference"] = ax.plot(target["cost"], target["accuracy"], "D", color="#1b1b19", markersize=7, linestyle="none", zorder=5, label="Reference")[0]
    runs = {system: {s: pts for s in seeds if (pts := measured_points(system, benchmark, s))} for system in STYLES}
    every = [c for per in runs.values() for pts in per.values() for c, _ in pts]
    low, high = min(every), max(every)
    costs = sorted(set(every) | {low * (high / low) ** (i / 400) for i in range(401)})
    for system, per in runs.items():
        if not per:
            continue
        style = STYLES[system]
        curves = [frontier_at(pts, costs) for pts in per.values()]
        xs, mid, lo, hi = [], [], [], []
        for k, cost in enumerate(costs):
            values = sorted((curve[k] if curve[k] is not None else -math.inf) for curve in curves)  # a run that has measured nothing this cheap counts as reaching nothing, so the mean only ever rises
            middle = sum(values) / len(values)  # -inf, and so no line, until every run has a configuration this cheap
            if math.isfinite(middle):
                xs.append(cost)
                mid.append(middle)
                lo.append(values[0] if math.isfinite(values[0]) else middle)
                hi.append(values[-1])
        if not xs:
            continue
        line_end = next(k for k in range(len(mid)) if mid[k] == mid[-1])  # the line stops where it reaches its highest accuracy, as no costlier configuration did better
        band_end = max(line_end, next(k for k in range(len(hi)) if hi[k] == hi[-1] and lo[k] == lo[-1]))  # the band stops where neither its best nor its worst run improves any more
        ax.fill_between(xs[:band_end + 1], lo[:band_end + 1], hi[:band_end + 1], step="post", color=style["color"], alpha=0.15, linewidth=0)
        label = style["label"] + ("" if len(per) == len(seeds) else f" ({len(per)} of {len(seeds)} seeds)")
        handles[system] = ax.step(xs[:line_end + 1], mid[:line_end + 1], where="post", color=style["color"], linewidth=2.0, label=label)[0]
        ax.plot(xs[line_end], mid[line_end], STYLES[system]["marker"], color=style["color"], markersize=6, markeredgecolor="white", zorder=4)
    ax.grid(color="#ecebe5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(subs=(1.0, 3.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${1000 * v:g}"))  # per 1,000 queries, so the numbers are readable
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Cost per 1,000 queries (USD, log scale)")
    low_y, high_y = ax.get_ylim()
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1 if high_y - low_y < 0.05 else 0))
    return handles


def frontier_legend(fig: plt.Figure, handles: dict) -> None:
    order = [handles[k] for k in ("ebocs", "scope", "llmselector", "reference", "threshold") if k in handles]
    fig.legend(handles=order, loc="lower center", ncol=len(order), frameon=False, fontsize=9)


PANEL_TITLES = {"unidm_di": "UniDM-DI", "unidm_dt": "UniDM-DT", "simpleqa": "SimpleQA"}
COMBINED = "frontier_all_mean"  # the file name of the three benchmarks' mean frontiers side by side, at the top of the output folder


def frontier_all(found: dict, args) -> None:  # The mean frontiers of every benchmark side by side in one figure, for the thesis: cost per 1,000 queries, and UniDM-DI on a scale like UniDM-DT's, so its flatness shows
    names = [b for b in PANEL_TITLES if b in found] + [b for b in found if b not in PANEL_TITLES]
    fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 4.3), squeeze=False)
    handles = {}
    for ax, benchmark in zip(axes[0], names):
        handles.update(frontier_panel(ax, benchmark, args.seeds or found[benchmark]))
        ax.set_title(PANEL_TITLES.get(benchmark, benchmark), fontsize=12)
        if benchmark == "unidm_di":
            ax.set_ylim(0.22, 0.86)
            ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[0][0].set_ylabel("Accuracy")
    frontier_legend(fig, handles)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save_top(fig, COMBINED, args)


def mean_steps(runs: list) -> tuple:  # Each run as a step function, the value of the configuration it measured last at or before each x, kept after its last one; returns the x values and the mean, lowest and highest value over the runs, from where every run has measured one
    xs = sorted({x for run in runs for x, _ in run})
    out_x, out_y, out_lo, out_hi = [], [], [], []
    for x in xs:
        values = [next((y for px, y in reversed(run) if px <= x), None) for run in runs]
        if None not in values:
            out_x.append(x)
            out_y.append(sum(values) / len(values))
            out_lo.append(min(values))
            out_hi.append(max(values))
    return out_x, out_y, out_lo, out_hi


def configs_panel(ax: plt.Axes, benchmark: str, seeds: list, metric: str = "cost", against: str = "spend", current: bool = False) -> dict:  # Draws each system's mean over the seeds of the best accuracy so far or the cost per query of the configuration measured last, against the search spend or the optimization time, on one axis; returns the legend handles
    column, across = {"accuracy": 1, "cost": 2}[metric], {"spend": 0, "time": 3}[against]
    handles, spends = {}, []
    budgets = {search_budget(benchmark, seed) for seed in seeds}
    if targets := [t for seed in seeds if (t := goal(benchmark, seed))]:
        handles["level"] = ax.axhline(sum(t[metric] for t in targets) / len(targets), color="#8a8982", linewidth=1, linestyle=(0, (5, 4)), label="Reference")
    best = metric == "accuracy" and not current  # quality shows the best accuracy measured so far, cost and the current graphs the configuration measured last
    systems = (("scope", scope_configs), ("ebocs", ebocs_configs))
    for system, configs in systems if current else (("llmselector", lambda b, seed: llmselector_run(b, seed)[0 if best else 1]), *systems):
        runs, ends = [], []
        for seed in seeds:
            run = sorted((p[across], p[column]) for p in configs(benchmark, seed) if p[across] is not None)
            if best:
                run = [(x, max(y for _, y in run[:k + 1])) for k, (x, _) in enumerate(run)]
            if run:
                runs.append(run)
                if system == "llmselector":
                    ends.append(search_budget(benchmark, seed) if against == "spend" else budget_minutes(benchmark, seed, search_budget(benchmark, seed)))
        if not runs:
            continue
        xs, ys, lo, hi = mean_steps(runs)
        if not xs:
            continue
        style = STYLES[system]
        ax.fill_between(xs, lo, hi, step="post", color=style["color"], alpha=0.15, linewidth=0)
        spends += [x * 1.03 for x in xs]
        label = style["label"] + ("" if len(runs) == len(seeds) else f" ({len(runs)} of {len(seeds)} seeds)")
        cut = min((e for e in ends if e is not None), default=math.inf)  # beyond this, at least one seed has spent more than the search budget
        inside = [k for k, x in enumerate(xs) if x <= cut]
        if inside:
            solid_x, solid_y = [xs[k] for k in inside], [ys[k] for k in inside]
            if cut < xs[-1]:
                solid_x, solid_y = solid_x + [cut], solid_y + solid_y[-1:]
            handles[system] = ax.step(solid_x, solid_y, where="post", color=style["color"], linewidth=2.0, label=label)[0]
        if cut < xs[-1]:
            before = inside[-1] if inside else None
            late_x = ([cut] if before is not None else []) + [x for x in xs if x > cut]
            late_y = ([ys[before]] if before is not None else []) + [y for x, y in zip(xs, ys) if x > cut]
            handles["late"] = ax.step(late_x, late_y, where="post", color=style["color"], linewidth=2.0, linestyle=(0, (1, 1)), label=label)[0]  # dotted, and not in the legend
            handles.setdefault(system, handles["late"])
        ax.plot(xs[-1], ys[-1], style["marker"], color=style["color"], markersize=7, markeredgecolor="white", zorder=4)
    style_axes(ax)
    if against == "spend":
        for budget in sorted(budgets):
            handles["budget"] = budget_line(ax, budget)
        spends.append(max(budgets) * 1.08)
    else:
        ax.set_xlabel("Optimization time (minutes)")
    if metric == "cost":
        cost_axis(ax)
    else:
        accuracy_axis(ax)
    if against == "spend":
        ax.set_xlim(0, max(spends, default=None))  # set after the shading, which would widen it
    else:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))  # minutes, not the dollars the other graphs have
    return handles


def configs_legend(fig: plt.Figure, handles: dict, ncol: int) -> None:
    order = [handles[k] for k in ("ebocs", "scope", "llmselector", "level", "budget") if k in handles]
    fig.legend(handles=order, loc="lower center", ncol=ncol, frameon=False, fontsize=9)


def all_configs(benchmark: str, seeds: list, metric: str = "cost", against: str = "spend") -> plt.Figure:  # One panel of configs_panel, for one benchmark
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    configs_legend(fig, configs_panel(ax, benchmark, seeds, metric, against), ncol=3)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    return fig


def side_by_side(found: dict, args, metric: str, against: str, name: str, current: bool = False, folder: Path | None = None) -> None:  # configs_panel for every benchmark side by side in one figure, for the thesis, saved at the top of the output folder or in the given one
    names = [b for b in PANEL_TITLES if b in found] + [b for b in found if b not in PANEL_TITLES]
    fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 4.3), squeeze=False)
    handles = {}
    for k, (ax, benchmark) in enumerate(zip(axes[0], names)):
        handles.update(configs_panel(ax, benchmark, args.seeds or found[benchmark], metric, against, current))
        ax.set_title(PANEL_TITLES.get(benchmark, benchmark), fontsize=12)
        if k:
            ax.set_ylabel("")
    configs_legend(fig, handles, ncol=len(handles))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save_top(fig, name, args, folder)


def quality_stack(found: dict, args) -> None:  # quality-all above quality-time-all in one figure: every benchmark side by side, against search spend in the top row and optimization time in the bottom one
    names = [b for b in PANEL_TITLES if b in found] + [b for b in found if b not in PANEL_TITLES]
    fig, axes = plt.subplots(2, len(names), figsize=(4.6 * len(names), 8.2), squeeze=False)
    handles = {}
    for row, against in enumerate(("spend", "time")):
        for k, (ax, benchmark) in enumerate(zip(axes[row], names)):
            handles.update(configs_panel(ax, benchmark, args.seeds or found[benchmark], "accuracy", against))
            if row == 0:
                ax.set_title(PANEL_TITLES.get(benchmark, benchmark), fontsize=12)
            if k:
                ax.set_ylabel("")
    configs_legend(fig, handles, ncol=len(handles))
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=3.0)
    fig.canvas.draw()
    above = min(ax.get_tightbbox().transformed(fig.transFigure.inverted()).y0 for ax in axes[0])  # below the top row's axis labels
    below = max(ax.get_tightbbox().transformed(fig.transFigure.inverted()).y1 for ax in axes[1])
    fig.add_artist(Line2D([0.01, 0.99], [(above + below) / 2] * 2, transform=fig.transFigure, color="#8a8982", linewidth=0.8))  # a thin line between the rows
    save_top(fig, "quality_stack_all", args)


def save_top(fig: plt.Figure, name: str, args, folder: Path | None = None) -> None:  # Saves a figure of every benchmark at the top of the output folder, or in the given one
    folder = folder or args.out
    folder.mkdir(parents=True, exist_ok=True)
    for ext in args.format:
        path = folder / f"{name}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(path)
    plt.close(fig)


def budget_line(ax: plt.Axes, budget: float) -> Line2D:  # Marks where the search budget is spent: a line, its amount, and shading beyond it; call before the x limit is set
    ax.axvspan(budget, budget * 100, color="#55544f", alpha=0.07, linewidth=0, zorder=0)
    ax.annotate(f"budget ${budget:g}", xy=(budget, 0), xycoords=("data", "axes fraction"), xytext=(-3, 4), textcoords="offset points", rotation=90, ha="right", va="bottom", fontsize=8.5, color="#33322f")
    return ax.axvline(budget, color="#33322f", linewidth=1.3, linestyle=(0, (4, 2)), label="Search budget")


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


def style_axes(ax: plt.Axes) -> None:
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
    ax.set_ylabel("Accuracy")
    low, high = ax.get_ylim()
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1 if high - low < 0.05 else 0))  # a narrow range needs a decimal, or ticks repeat


GRAPHS = {"cost": partial(all_configs, metric="cost"), "cost-time": partial(all_configs, metric="cost", against="time")}  # one figure per benchmark
ALL = {"frontier-all": frontier_all, "quality-all": partial(side_by_side, metric="accuracy", against="spend", name="quality_all"), "quality-time-all": partial(side_by_side, metric="accuracy", against="time", name="quality-time_all")}  # one figure of every benchmark side by side
CURRENT = EXPERIMENTS / "exports" / "graphs" / "current"  # where the current graphs go


def current_all(found: dict, args) -> None:  # The configuration Ebocs and SCOPE measured last, without LLMSelector: cost, quality and quality-time, each with every benchmark side by side
    for metric, against, name in (("cost", "spend", "cost_all"), ("accuracy", "spend", "quality_all"), ("accuracy", "time", "quality-time_all")):
        side_by_side(found, args, metric, against, name, current=True, folder=CURRENT)


ALL["current"] = current_all
ALL["quality-stack-all"] = quality_stack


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
    ap.add_argument("what", nargs="*", help=f"kinds of graph ({', '.join([*GRAPHS, *ALL])}; default: all) and benchmarks (default: every benchmark with results), in any order")
    ap.add_argument("--seeds", type=int, nargs="+", help="default: every seed with a result")
    ap.add_argument("--format", nargs="+", default=["png"], choices=("png", "pdf", "svg"))
    ap.add_argument("--out", type=Path, default=OUT, help=f"the folder that gets one subfolder per benchmark (default {OUT})")
    args = ap.parse_args()
    found = available()
    combined = [word for word in args.what if word in ALL]
    for word in combined or ([w for w in ALL if w != "current"] if not args.what else []):  # current only when named
        ALL[word](found, args)
    args.what = [word for word in args.what if word not in ALL]
    if combined and not args.what:
        return
    kinds = [word for word in args.what if word in GRAPHS]
    benchmarks = [word for word in args.what if word not in kinds]
    if unknown := [b for b in benchmarks if b not in found]:
        raise SystemExit(f"{', '.join(unknown)}: neither a kind of graph ({', '.join(GRAPHS)}) nor a benchmark with results ({', '.join(found)})")
    for benchmark in benchmarks or found:
        for graph in kinds or GRAPHS:
            draw_graph(graph, benchmark, args.seeds or found[benchmark], args)


if __name__ == "__main__":
    main()
