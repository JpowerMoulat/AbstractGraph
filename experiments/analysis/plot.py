"""Graphs from the experiment results.

    python experiments/analysis/plot.py                              # every graph of every benchmark with results
    python experiments/analysis/plot.py simpleqa                     # every graph of one benchmark
    python experiments/analysis/plot.py quality simpleqa             # one kind of graph
    python experiments/analysis/plot.py quality-time simpleqa        # quality against optimization time
    python experiments/analysis/plot.py cost unidm_dt --seeds 42 43
    python experiments/analysis/plot.py quality unidm_dt --llmselector   # with LLMSelector's returned configuration
    python experiments/analysis/plot.py simpleqa --format png pdf

Without a kind of graph, all of them are drawn. Graphs go to experiments/exports/graphs/<benchmark>/. By default every seed with a result is shown, so a benchmark can be plotted while its runs are still coming in; seeds run on another number of queries than the rest are left out. The threshold and the reference come from SCOPE's result, or from the saved reference when SCOPE has no result for the seed. Accuracy is measured on the search queries.

quality and cost: every configuration SCOPE and Ebocs measured on all queries, as a point at the search spend where that measurement was complete: its accuracy, or its billed cost per query on a logarithmic y axis. A point is filled if the configuration reaches SCOPE's threshold and hollow if not; the thin line joins the points in order. Configurations dropped before all queries are left out. The dashed line is the reference's accuracy or cost. LLMSelector is left out, as its spend stretches the x axis far beyond the others; --llmselector adds its returned configuration.

quality-time: quality against the time spent optimizing, in minutes, instead of the search spend. It is the time the run logs show from the start of the search until the configuration was first measured on all queries, added up over every attempt of a resumed run, leaving out gaps over 15 minutes (a sleeping computer) and the time between attempts. SCOPE's reference run is not included. It depends on how fast the model APIs answered when the run was made.

best-quality: the accuracy of the configuration each system holds against its search spend. SCOPE and Ebocs are lines, because they have an answer throughout the search; LLMSelector is one point, its returned configuration. The dashed line is SCOPE's threshold.

- SCOPE: the configuration it would return at that moment, from the result's trajectory. It minimises cost above a threshold, so its line may go down.
- Ebocs: the most accurate configuration measured on all queries so far.

Spend: SCOPE's is its own count and leaves out the reference run; Ebocs's is read from the run logs and includes the load estimator; LLMSelector's includes the diagnoser.

A new kind of graph is a function (benchmark, seeds, llmselector) -> matplotlib figure, added to GRAPHS."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from functools import lru_cache, partial
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, PercentFormatter

EXPERIMENTS = Path(__file__).resolve().parent.parent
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


def llmselector_point(benchmark: str, seed: int) -> tuple | None:  # (USD, accuracy, cost per query)
    result = load("llmselector", benchmark, seed)
    return (result["billed"]["total"], result["final"]["observed_accuracy"], result["final"]["observed_mean_cost"]) if result else None


def llmselector_minutes(benchmark: str, seed: int) -> float:  # The optimization time of LLMSelector's whole run
    return max(minutes for minutes, _ in timeline(attempts("llmselector", benchmark, load("llmselector", benchmark, seed))))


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


def all_configs(benchmark: str, seeds: list, llmselector: bool = False, metric: str = "cost", against: str = "spend") -> plt.Figure:  # One panel per seed: the accuracy or the cost per query of every configuration measured, against the search spend or the optimization time when it was measured
    column, across = {"accuracy": 1, "cost": 2}[metric], {"spend": 0, "time": 3}[against]
    fig, axes = plt.subplots(1, len(seeds), figsize=(max(8.0, 4.6 * len(seeds)), 4.6), sharex=True, sharey=True, squeeze=False)
    handles = {}
    for ax, seed in zip(axes[0], seeds):
        target = goal(benchmark, seed)
        threshold = target["threshold"] if target else None
        if target:
            handles["level"] = ax.axhline(target[metric], color="#8a8982", linewidth=1, linestyle=(0, (5, 4)), label=f"Reference ({target['model']} everywhere)")
        for system, points in (("scope", scope_configs(benchmark, seed)), ("ebocs", ebocs_configs(benchmark, seed))):
            points = sorted((p for p in points if p[across] is not None), key=lambda p: p[across])
            if points:
                style = STYLES[system]
                ax.plot([p[across] for p in points], [p[column] for p in points], color=style["color"], linewidth=0.8, alpha=0.35)
                for passes in (True, False):
                    chosen = [p for p in points if threshold is None or (p[1] >= threshold) == passes]
                    if chosen:
                        ax.plot([p[across] for p in chosen], [p[column] for p in chosen], style["marker"], linestyle="none", markersize=6, markeredgewidth=1.4, markeredgecolor=style["color"], markerfacecolor=style["color"] if passes else "white")
                handles[system] = Line2D([], [], color=style["color"], marker=style["marker"], linestyle="none", markersize=7, label=style["label"])
        if llmselector and (point := llmselector_point(benchmark, seed)):
            style = STYLES["llmselector"]
            x = llmselector_minutes(benchmark, seed) if against == "time" else point[0]
            handles["llmselector"] = ax.plot(x, point[column], style["marker"], color=style["color"], markersize=10, markeredgecolor="white", linestyle="none", zorder=5, label=style["label"] + " (returned)")[0]
        style_axes(ax, seed)
        if against == "time":
            ax.set_xlabel("Optimization time (minutes)")
    if metric == "cost":
        cost_axis(axes[0][0])
    else:
        accuracy_axis(axes[0][0])
    if against == "time":
        axes[0][0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))  # minutes, not the dollars the other graphs have
    handles["passes"] = Line2D([], [], color="#55544f", marker="D", linestyle="none", markersize=6, label="filled: reaches the threshold")
    handles["fails"] = Line2D([], [], color="#55544f", marker="D", linestyle="none", markersize=6, markerfacecolor="white", label="hollow: below it")
    what = "cost per query" if metric == "cost" else "accuracy"
    fig.suptitle(f"{benchmark}: {what} of every configuration measured, in the order of {'search spend' if against == 'spend' else 'optimization time'}", fontsize=12)
    order = [handles[k] for k in ("ebocs", "scope", "llmselector", "passes", "fails", "level") if k in handles]
    fig.legend(handles=order, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    return fig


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


def best_quality(benchmark: str, seeds: list, llmselector: bool = False) -> plt.Figure:  # One panel per seed: the accuracy of the configuration each system holds against its search spend; LLMSelector is always shown
    fig, axes = plt.subplots(1, len(seeds), figsize=(max(7.0, 4.6 * len(seeds)), 4.4), sharex=True, sharey=True, squeeze=False)
    handles = {}
    for ax, seed in zip(axes[0], seeds):
        if target := goal(benchmark, seed):
            handles["level"] = ax.axhline(target["threshold"], color="#8a8982", linewidth=1, linestyle=(0, (5, 4)), label="SCOPE threshold")
        for system, line in (("scope", scope_line(benchmark, seed)), ("ebocs", ebocs_line(benchmark, seed))):
            if line:
                style = STYLES[system]
                x, y = [p[0] for p in line], [p[1] for p in line]
                handles[system] = ax.step(x, y, where="post", color=style["color"], linewidth=2, label=style["label"])[0]
                ax.plot(x[-1], y[-1], style["marker"], color=style["color"], markersize=7, markeredgecolor="white", zorder=4)
        if point := llmselector_point(benchmark, seed):
            style = STYLES["llmselector"]
            handles["llmselector"] = ax.plot(point[0], point[1], style["marker"], color=style["color"], markersize=10, markeredgecolor="white", linestyle="none", zorder=5, label=style["label"] + " (returned)")[0]
        style_axes(ax, seed)
    accuracy_axis(axes[0][0])
    fig.suptitle(f"{benchmark}: quality of the configuration found against search spend (Ebocs: most accurate so far)", fontsize=12)
    order = [handles[k] for k in ("ebocs", "scope", "llmselector", "level") if k in handles]
    fig.legend(handles=order, loc="lower center", ncol=len(order), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    return fig


GRAPHS = {"quality": partial(all_configs, metric="accuracy"), "quality-time": partial(all_configs, metric="accuracy", against="time"), "cost": partial(all_configs, metric="cost"), "best-quality": best_quality}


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
    fig = GRAPHS[graph](benchmark, seeds, llmselector=args.llmselector)
    folder = args.out / benchmark
    folder.mkdir(parents=True, exist_ok=True)
    for ext in args.format:
        suffix = "_llmselector" if args.llmselector and graph != "best-quality" else ""
        path = folder / f"{graph}_{benchmark}{suffix}.{ext}"
        fig.savefig(path, dpi=180)
        print(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Graphs from the experiment results")
    ap.add_argument("what", nargs="*", help=f"kinds of graph ({', '.join(GRAPHS)}; default: all) and benchmarks (default: every benchmark with results), in any order")
    ap.add_argument("--seeds", type=int, nargs="+", help="default: every seed with a result")
    ap.add_argument("--llmselector", action="store_true", help="include LLMSelector in the quality, quality-time and cost graphs; best-quality always shows it")
    ap.add_argument("--format", nargs="+", default=["png"], choices=("png", "pdf", "svg"))
    ap.add_argument("--out", type=Path, default=OUT, help="the folder that gets one subfolder per benchmark")
    args = ap.parse_args()
    found = available()
    kinds = [word for word in args.what if word in GRAPHS]
    benchmarks = [word for word in args.what if word not in GRAPHS]
    if unknown := [b for b in benchmarks if b not in found]:
        raise SystemExit(f"{', '.join(unknown)}: neither a kind of graph ({', '.join(GRAPHS)}) nor a benchmark with results ({', '.join(found)})")
    for benchmark in benchmarks or found:
        for graph in kinds or GRAPHS:
            draw_graph(graph, benchmark, args.seeds or found[benchmark], args)


if __name__ == "__main__":
    main()
