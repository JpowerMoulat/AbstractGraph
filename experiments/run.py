"""Runs one optimizer on one benchmark, or the reference configuration of a benchmark.

    python experiments/run.py --list                                         # the optimizers, benchmarks, splits and references

    python experiments/run.py ebocs unidm_di --dry-run                # checks the plumbing, no API calls

    python experiments/run.py ebocs unidm_di --queries 30 --max-price 0.1
    
    python experiments/run.py ebocs unidm_di --split test --help      # the optimizer's own options

    python experiments/run.py --reference unidm_di                           # every module on the most expensive model; SCOPE needs it first

    python experiments/run.py --all unidm_di                                 # Ebocs, SCOPE and LLMSelector on one pipeline in turn, running a missing reference first

Every option after the benchmark, apart from --split, goes to the optimizer (or to the reference run). The model pool and the reasoning effort are in settings.py; the data comes from fetch_data.py."""
import argparse
import sys
import time
import traceback

import benchmarks
import optimizers
import settings


def reference_status(b) -> str:  # Whether the search split's reference exists for the current settings
    from optimizers.reference import load_reference, strongest_model
    try:
        ref = load_reference(b, b.default_split)
    except SystemExit:
        return f"reference on {strongest_model()}: not run yet"
    return f"reference on {ref['model']}: accuracy {100 * ref['summary']['accuracy']:.1f}%"


def finished(system, benchmark, split, seed) -> bool:  # Whether the system has already saved a result for this pipeline, split and seed; an unfinished run has none, so it is resumed
    from optimizers.caching import result_path
    name = benchmark.name if split == benchmark.default_split else f"{benchmark.name}_{split}"
    return result_path(system, name, seed).exists()


def run_all(argv):  # Every system on one pipeline, one after the other; the reference is run first if it is missing, and a system that fails does not stop the next
    from optimizers import reference
    ap = argparse.ArgumentParser(prog="run.py --all", description="Runs every system on one pipeline in turn, running its reference first if it is missing. Budgets and the rest come from settings.py, because the systems have different options.")
    ap.add_argument("--all", required=True, metavar="BENCHMARK", choices=benchmarks.NAMES)
    ap.add_argument("--dry-run", action="store_true", help="fake every LLM call: checks the plumbing, costs nothing")
    ap.add_argument("--fresh", action="store_true", help="discard unfinished runs instead of resuming them")
    ap.add_argument("--workers", type=int, help="calls run in parallel (default: settings.WORKERS)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[settings.SEED], metavar="SEED", help=f"run every system once per seed, one seed after the other (default: {settings.SEED}, from settings.py), e.g. --seeds 42 43 44; every system gets the same seed, and each seed has its own result files")
    ap.add_argument("--rerun", action="store_true", help="run every system again, even those that already have a result for this pipeline and seed")
    args = ap.parse_args(argv)
    options = (["--dry-run"] if args.dry_run else []) + (["--fresh"] if args.fresh else []) + (["--workers", str(args.workers)] if args.workers else [])
    benchmark = benchmarks.get(args.all)
    split = benchmark.default_split
    outcomes, started = [], time.monotonic()

    def step(name, call):  # Runs one step; False when it did not finish, and Ctrl+C ends everything
        began = time.monotonic()
        print(f"\n===== {name} on {benchmark.name} =====", flush=True)
        try:
            call()
            status = "done"
        except SystemExit as stop:
            status = "done" if stop.code in (0, None) else f"stopped: {stop}"
        except KeyboardInterrupt:
            outcomes.append((name, "interrupted", time.monotonic() - began, ""))
            raise
        except Exception as error:
            status = f"failed: {type(error).__name__}: {error}"
            traceback.print_exc()
        outcomes.append((name, status, time.monotonic() - began, ""))
        return status == "done"

    try:
        try:
            reference.load_reference(benchmark, split)
            outcomes.append(("reference", "already there", 0.0, ""))
        except SystemExit:
            step("reference", lambda: reference.main(benchmark, split, options))
        for seed in dict.fromkeys(args.seeds):  # a seed's three systems finish before the next seed starts, so an interrupted batch holds complete sets
            for system in optimizers.SYSTEMS:
                label = f"{system} seed {seed}"
                if not args.rerun and finished(system, benchmark, split, seed):
                    print(f"\n===== {label} on {benchmark.name}: already has a result, skipped (--rerun runs it again) =====", flush=True)
                    outcomes.append((label, "done", 0.0, "already has a result"))
                    continue
                step(label, lambda system=system, seed=seed: optimizers.get(system).main(benchmark, split, options + ["--seed", str(seed)]))
    except KeyboardInterrupt:
        print("\ninterrupted; the systems after this one are not run")
    print(f"\n===== {benchmark.name}: {len(optimizers.SYSTEMS)} systems x {len(set(args.seeds))} seed(s), {(time.monotonic() - started) / 60:.1f} min =====")
    for name, status, seconds, note in outcomes:
        print(f"  {name:22s} {seconds / 60:6.1f} min  {(note or status)[:140]}")
    ran = [status for name, status, _, _ in outcomes if name != "reference"]
    return 0 if len(ran) == len(optimizers.SYSTEMS) * len(set(args.seeds)) and all(status == "done" for status in ran) else 1  # a failed reference shows in the table; the systems then say so themselves


def main():
    if any(a == "--all" or a.startswith("--all=") for a in sys.argv[1:]):
        return run_all(sys.argv[1:])  # its own, strict parser: the options after it are not the optimizers' own
    ap = argparse.ArgumentParser(description="Runs one optimizer on one benchmark, or a benchmark's reference configuration.", epilog="Options after the benchmark, apart from --split, go to the optimizer or the reference run; add --help after the benchmark to see them.", add_help=False)
    ap.add_argument("optimizer", nargs="?", choices=optimizers.NAMES)
    ap.add_argument("benchmark", nargs="?", choices=benchmarks.NAMES)
    ap.add_argument("--reference", metavar="BENCHMARK", choices=benchmarks.NAMES, help="run every module of BENCHMARK on the most expensive model (or --model), to see the all-strongest quality; SCOPE needs it before it runs")
    ap.add_argument("--all", metavar="BENCHMARK", choices=benchmarks.NAMES, help=f"run every system ({', '.join(optimizers.SYSTEMS)}) on BENCHMARK in turn, first running its reference if it is missing; only --seeds, --dry-run, --fresh, --workers and --rerun can follow")
    ap.add_argument("--split", help="the benchmark's split; default: the one it searches on")
    ap.add_argument("--list", action="store_true", help="list the optimizers, benchmarks, splits and references")
    ap.add_argument("-h", "--help", action="store_true", help="this help, or the optimizer's options when an optimizer and benchmark are named")
    args, rest = ap.parse_known_args()
    target = args.reference or args.benchmark
    named = bool(args.reference or (args.optimizer and args.benchmark))
    if args.reference and (args.optimizer or args.benchmark):
        ap.error("--reference takes the benchmark itself: run.py --reference <benchmark>, without an optimizer")
    if args.help and not named:
        ap.print_help()
        return
    if args.help:
        rest.append("--help")  # the optimizer or the reference run prints its own options
    if args.list or not named:
        print("optimizers: " + ", ".join(optimizers.NAMES))
        for name in benchmarks.NAMES:
            b = benchmarks.get(name)
            print(f"{name}: {len(b.modules)} modules ({', '.join(m.name for m in b.modules)}); splits " + ", ".join(f"{s} ({n})" for s, n in b.splits.items()) + f"; {reference_status(b)}")
        if not args.list:
            ap.print_usage()
        return
    benchmark = benchmarks.get(target)
    split = args.split or benchmark.default_split
    if split not in benchmark.splits:
        ap.error(f"{benchmark.name} has no split {split!r}; choose from {', '.join(benchmark.splits)}")
    if args.reference:
        from optimizers import reference
        reference.main(benchmark, split, rest)
    else:
        optimizers.get(args.optimizer).main(benchmark, split, rest)


if __name__ == "__main__":
    sys.exit(main())
