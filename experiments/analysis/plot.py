"""Graphs from the experiment results.

    python experiments/analysis/plot.py quality                                  # every benchmark with results
    python experiments/analysis/plot.py quality unidm_dt --seeds 42 43
    python experiments/analysis/plot.py quality unidm_dt --ebocs-line threshold  # Ebocs by SCOPE's goal instead of its best accuracy
    python experiments/analysis/plot.py cost unidm_dt                            # the price of every configuration tried, over the search
    python experiments/analysis/plot.py cost unidm_dt --llmselector              # with LLMSelector's returned configuration
    python experiments/analysis/plot.py best-cost unidm_dt                       # only the price of the configuration each system holds
    python experiments/analysis/plot.py quality --format png pdf

quality: the accuracy of the configuration each system holds (y) against the search budget it has spent (x). SCOPE and Ebocs are lines, because they have an answer throughout the search; LLMSelector is one point, its returned configuration. Accuracy is measured on the search queries. Graphs go to experiments/exports/graphs/.

cost: every configuration SCOPE and Ebocs measured on all queries, as a point at the spend where that measurement was complete, with its billed cost per query on a logarithmic y axis: filled if it reaches SCOPE's threshold, hollow if not. Configurations dropped before all queries are left out. The dashed line is the reference's cost. LLMSelector is left out, as its spend stretches the x axis far beyond the others; --llmselector adds its returned configuration.

best-cost: like quality, but with the cost per query of the configuration held. Ebocs defaults to --ebocs-line threshold here, the goal SCOPE optimises; the line then only ever goes down.

The lines of quality and best-cost:

- SCOPE: the configuration it would return at that moment, from the result's trajectory. It minimises cost above a threshold, so its line may go down. The spend is SCOPE's own count and leaves out the reference run.
- Ebocs: with --ebocs-line best (default for quality) the most accurate configuration measured on all queries so far; with threshold, the cheapest one so far that reaches SCOPE's threshold. The spend is read from the run logs and includes the load estimator.
- LLMSelector: its spend includes the diagnoser.

A new kind of graph is a function (benchmark, seeds, ebocs_line_mode) -> matplotlib figure, added to GRAPHS."""
from __future__ import annotations

import argparse
import json
import re
from functools import partial
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, PercentFormatter

EXPERIMENTS = Path(__file__).resolve().parent.parent
RESULTS, LOGS, OUT = EXPERIMENTS / "results", EXPERIMENTS / "logs", EXPERIMENTS / "exports" / "graphs"
STYLES = {"ebocs": {"label": "Ebocs", "color": "#2a78d6", "marker": "o"}, "scope": {"label": "SCOPE", "color": "#eb6834", "marker": "s"}, "llmselector": {"label": "LLMSelector", "color": "#1baf7a", "marker": "^"}}
TEST = re.compile(r"^\s*(\S+ \S+ -> [^\s,:]+(?:, \S+ \S+ -> [^\s,:]+)*): \d+ queries, fixed ")
POINT = re.compile(r"^\s*(?:start|staircase point \d+): (.+?), accuracy [\d.]+%")


def load(system: str, benchmark: str, seed: int) -> dict | None:  # The saved result of one run, or None if there is none
    path = RESULTS / system / f"{benchmark}_seed{seed}_result.json"
    return json.loads(path.read_text()) if path.exists() else None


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


def ebocs_measurements(benchmark: str, result: dict) -> tuple:  # [(USD billed so far, measured configuration)] for each configuration measured on all queries, when first measured, and the total billed in the logs
    agents = result["agent_names"]
    measured = {tuple(p["config"]): p for p in result["measured"]}
    spent, found = 0.0, {}
    for path in log_chain("ebocs", benchmark, result):
        current = None
        for e in events(path, ("llm_call", "message")):
            if e["event"] == "llm_call":
                spent += e.get("cost_usd") or 0.0
                continue
            config = None
            if point := POINT.match(e["text"]):
                config = current = tuple(m.strip() for m in point.group(1).split(","))
            elif current and (test := TEST.match(e["text"])):
                changes = {agent: new for agent, _, _, new in (change.split() for change in test.group(1).split(", "))}
                config = tuple(changes.get(agent, model) for agent, model in zip(agents, current))
            if config in measured and config not in found:
                found[config] = spent
    if missing := len(measured) - len(found):
        print(f"  warning: {benchmark}: {missing} of Ebocs's {len(measured)} measured configurations were not found in its logs")
    return sorted(((usd, measured[config]) for config, usd in found.items()), key=lambda item: item[0]), spent


def ebocs_line(benchmark: str, seed: int, mode: str, threshold: float | None) -> list:  # [(USD, accuracy, cost per query)] steps
    result = load("ebocs", benchmark, seed)
    if result is None:
        return []
    measurements, logged = ebocs_measurements(benchmark, result)
    total = result["billed"]["total"]
    if abs(logged - total) > 0.03 * total:
        print(f"  warning: {benchmark} seed {seed}: Ebocs's logs add up to ${logged:.2f}, its result says ${total:.2f}")
    line, held = [], None
    for usd, point in measurements:
        if mode == "best":
            better = held is None or point["accuracy"] > held["accuracy"]
        else:
            better = threshold is not None and point["accuracy"] >= threshold and (held is None or point["mean_cost"] < held["mean_cost"])
        if better:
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


def scope_configs(benchmark: str, seed: int) -> list:  # [(USD, accuracy, cost per query)] of every configuration SCOPE measured on all queries, when its last query was done; the reference is left out
    result = load("scope", benchmark, seed)
    if result is None:
        return []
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
            points.append((max(total - reference, 0.0), sum(score for _, score in done.values()) / queries, sum(cost for cost, _ in done.values()) / queries))
    return points


def ebocs_configs(benchmark: str, seed: int) -> list:  # [(USD, accuracy, cost per query)] of every configuration Ebocs measured on all queries
    result = load("ebocs", benchmark, seed)
    return [(usd, p["accuracy"], p["mean_cost"]) for usd, p in ebocs_measurements(benchmark, result)[0]] if result else []


def all_configs(benchmark: str, seeds: list, mode: str, llmselector: bool = False) -> plt.Figure:  # One panel per seed: the cost per query of every configuration measured, against the search spend when it was measured
    fig, axes = plt.subplots(1, len(seeds), figsize=(max(8.0, 4.6 * len(seeds)), 4.6), sharex=True, sharey=True, squeeze=False)
    handles = {}
    for ax, seed in zip(axes[0], seeds):
        scope = load("scope", benchmark, seed)
        threshold = scope["threshold"] if scope else None
        if scope:
            handles["level"] = ax.axhline(scope["reference"]["mean_cost"], color="#8a8982", linewidth=1, linestyle=(0, (5, 4)), label=f"Reference ({scope['reference']['model']} everywhere)")
        for system, points in (("scope", scope_configs(benchmark, seed)), ("ebocs", ebocs_configs(benchmark, seed))):
            if points:
                style = STYLES[system]
                ax.plot([p[0] for p in points], [p[2] for p in points], color=style["color"], linewidth=0.8, alpha=0.35)
                for passes in (True, False):
                    chosen = [p for p in points if threshold is None or (p[1] >= threshold) == passes]
                    if chosen:
                        ax.plot([p[0] for p in chosen], [p[2] for p in chosen], style["marker"], linestyle="none", markersize=6, markeredgewidth=1.4, markeredgecolor=style["color"], markerfacecolor=style["color"] if passes else "white")
                handles[system] = Line2D([], [], color=style["color"], marker=style["marker"], linestyle="none", markersize=7, label=style["label"])
        if llmselector and (point := llmselector_point(benchmark, seed)):
            style = STYLES["llmselector"]
            handles["llmselector"] = ax.plot(point[0], point[2], style["marker"], color=style["color"], markersize=10, markeredgecolor="white", linestyle="none", zorder=5, label=style["label"] + " (returned)")[0]
        style_axes(ax, seed)
    cost_axis(axes[0][0])
    handles["passes"] = Line2D([], [], color="#55544f", marker="D", linestyle="none", markersize=6, label="filled: reaches the threshold")
    handles["fails"] = Line2D([], [], color="#55544f", marker="D", linestyle="none", markersize=6, markerfacecolor="white", label="hollow: below it")
    fig.suptitle(f"{benchmark}: cost per query of every configuration measured, in the order of search spend", fontsize=12)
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


def over_spend(benchmark: str, seeds: list, mode: str, metric: str) -> plt.Figure:  # One panel per seed: the accuracy or the cost per query of each system's configuration against its search spend
    column = {"accuracy": 1, "cost": 2}[metric]
    fig, axes = plt.subplots(1, len(seeds), figsize=(max(7.0, 4.6 * len(seeds)), 4.4), sharex=True, sharey=True, squeeze=False)
    handles = {}
    for ax, seed in zip(axes[0], seeds):
        scope = load("scope", benchmark, seed)
        threshold = scope["threshold"] if scope else None
        if scope:
            level, label = (threshold, "SCOPE threshold") if metric == "accuracy" else (scope["reference"]["mean_cost"], f"Reference ({scope['reference']['model']} everywhere)")
            handles["level"] = ax.axhline(level, color="#8a8982", linewidth=1, linestyle=(0, (5, 4)), label=label)
        for system, line in (("scope", scope_line(benchmark, seed)), ("ebocs", ebocs_line(benchmark, seed, mode, threshold))):
            if line:
                style = STYLES[system]
                x, y = [p[0] for p in line], [p[column] for p in line]
                handles[system] = ax.step(x, y, where="post", color=style["color"], linewidth=2, label=style["label"])[0]
                ax.plot(x[-1], y[-1], style["marker"], color=style["color"], markersize=7, markeredgecolor="white", zorder=4)
        if point := llmselector_point(benchmark, seed):
            style = STYLES["llmselector"]
            handles["llmselector"] = ax.plot(point[0], point[column], style["marker"], color=style["color"], markersize=10, markeredgecolor="white", linestyle="none", zorder=5, label=style["label"] + " (returned)")[0]
        style_axes(ax, seed)
    first = axes[0][0]
    if metric == "accuracy":
        money_axis(first)
        first.set_ylabel("Accuracy on search queries")
        first.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    else:
        cost_axis(first)
    what = "most accurate so far" if mode == "best" else "cheapest above the threshold so far"
    title = "quality of the configuration found" if metric == "accuracy" else "cost per query of the configuration found (lower is cheaper)"
    fig.suptitle(f"{benchmark}: {title} against search spend (Ebocs: {what})", fontsize=12)
    order = [handles[k] for k in ("ebocs", "scope", "llmselector", "level") if k in handles]
    fig.legend(handles=order, loc="lower center", ncol=len(order), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    return fig


GRAPHS = {"quality": (partial(over_spend, metric="accuracy"), "best"), "cost": (all_configs, None), "best-cost": (partial(over_spend, metric="cost"), "threshold")}  # name -> (the function, its default --ebocs-line, None if it has no Ebocs line)


def available(benchmark: str | None = None) -> dict:  # benchmark -> seeds that at least two systems have a result for
    found = {}
    for system in STYLES:
        for path in (RESULTS / system).glob("*_seed*_result.json"):
            name, seed = re.match(r"(.+)_seed(\d+)_result\.json", path.name).groups()
            found.setdefault(name, {}).setdefault(int(seed), set()).add(system)
    return {name: sorted(s for s, systems in seeds.items() if len(systems) > 1) for name, seeds in sorted(found.items()) if benchmark in (None, name)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Graphs from the experiment results")
    ap.add_argument("graph", choices=sorted(GRAPHS))
    ap.add_argument("benchmarks", nargs="*", help="default: every benchmark with results")
    ap.add_argument("--seeds", type=int, nargs="+", help="default: every seed that at least two systems have a result for")
    ap.add_argument("--ebocs-line", choices=("best", "threshold"), help="default: best for quality, threshold for best-cost; cost shows every configuration and ignores it")
    ap.add_argument("--llmselector", action="store_true", help="include LLMSelector in the cost graph; quality and best-cost always show it")
    ap.add_argument("--format", nargs="+", default=["png"], choices=("png", "pdf", "svg"))
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    found = available()
    if unknown := [b for b in args.benchmarks if b not in found]:
        raise SystemExit(f"no results for {', '.join(unknown)}; there are results for {', '.join(found)}")
    args.out.mkdir(parents=True, exist_ok=True)
    for benchmark in args.benchmarks or found:
        seeds = args.seeds or found[benchmark]
        if not seeds:
            print(f"{benchmark}: no seed has results from two systems, skipped")
            continue
        draw, default_mode = GRAPHS[args.graph]
        mode = default_mode and (args.ebocs_line or default_mode)
        fig = draw(benchmark, seeds, mode, **({"llmselector": True} if args.llmselector and args.graph == "cost" else {}))
        for ext in args.format:
            path = args.out / (f"{args.graph}_{benchmark}" + (f"_ebocs-{mode}" if mode else "") + ("_llmselector" if args.llmselector and args.graph == "cost" else "") + f".{ext}")
            fig.savefig(path, dpi=180)
            print(path)
        plt.close(fig)


if __name__ == "__main__":
    main()
