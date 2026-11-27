"""Checks every benchmark without calling an LLM, for automated test runs; the exit status is 0 only when every check passes.

    python experiments/check_benchmarks.py               # every check, with a sample of the gold SQL
    python experiments/check_benchmarks.py --full        # every gold SQL query too, a few minutes
    python experiments/check_benchmarks.py din_sql       # one benchmark
    python experiments/check_benchmarks.py --skip-data   # skip hashing the data files

What is checked:
- the data files match data_manifest.json (fetch_data.py --check);
- each split has the expected number of queries, with unique ids;
- is_correct accepts the gold output, so the scoring and the data agree (for din_sql the gold SQL is run on the database; a few gold queries run past the timeout, so GOLD_MIN allows for them);
- a dry run of the first queries through run_query and evaluate, and through the AbstractGraph graph, reaches every module without errors;
- the Ebocs adapter builds its pipeline from the benchmark with the same version, when that package is installed."""
import argparse
import importlib.util
import os
import random
import sys

os.environ["MSP_DRY_RUN"] = "1"  # every LLM call in this process is faked

import benchmarks
import fetch_data
from benchmarks.core import evaluate, initial_state, run_query

GOLD_MIN = 0.99  # share of the checked gold outputs is_correct must accept
GOLD_SAMPLE = 25  # gold SQL queries checked per split without --full; running SQL is the slow part
DRY_QUERIES = 3

failures = []


def report(ok, what, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'}  {what}" + (f": {detail}" if detail else ""))
    if not ok:
        failures.append(what)


def check_benchmark(b, full):
    print(f"{b.name}")
    for split, size in b.splits.items():
        queries = b.load(split)
        report(len(queries) == size, f"{split}: {size} queries", f"found {len(queries)}")
        report(len({q.id for q in queries}) == len(queries), f"{split}: unique query ids")
        checked = queries if full or b.name != "din_sql" else random.Random(0).sample(queries, min(GOLD_SAMPLE, len(queries)))
        accepted = sum(bool(b.is_correct(q, b.gold_output(q))) for q in checked)
        report(accepted >= GOLD_MIN * len(checked), f"{split}: is_correct accepts the gold output", f"{accepted} of {len(checked)}")
    assignment = {m.name: next(iter(benchmarks.core.POOL)) for m in b.modules}
    queries = b.queries(n=DRY_QUERIES)
    results = evaluate(b, queries, assignment, workers=DRY_QUERIES)
    errors = [r.error for r in results if r.error]
    report(not errors, "dry run through evaluate", "; ".join(errors[:2]))
    report(all(set(r.outputs) == {m.name for m in b.modules} for r in results), "dry run reaches every module")
    single = run_query(b, queries[0], assignment)
    report(single.outputs == results[0].outputs, "run_query and evaluate agree")
    state = b.graph().run(initial_state(queries[0]), assignment)
    report(len(state["path"]) == sum(len(s) for s in b.stages.values()), "dry run through the AbstractGraph graph")
    if importlib.util.find_spec("ebocs") is None:  # an optimizer is optional for the benchmarks
        print("  skip  Ebocs adapter: the ebocs package is not installed")
        return
    try:
        from optimizers.ebocs import to_pipeline
        report(to_pipeline(b).version == b.version(), "Ebocs pipeline builds", b.version())
    except Exception as error:
        report(False, "Ebocs pipeline builds", f"{type(error).__name__}: {error}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("names", nargs="*", help=f"benchmarks to check; default: all of {', '.join(benchmarks.NAMES)}")
    ap.add_argument("--full", action="store_true", help="check every gold SQL query, not a sample")
    ap.add_argument("--skip-data", action="store_true", help="do not hash the data files")
    args = ap.parse_args()
    if not args.skip_data:
        print("data")
        manifest = fetch_data.json.loads(fetch_data.MANIFEST.read_text())
        report(fetch_data.check(manifest, fetch_data.SOURCES), "every file matches data_manifest.json")
    for name in args.names or benchmarks.NAMES:
        check_benchmark(benchmarks.get(name), args.full)
    print(f"\n{'all checks passed' if not failures else f'{len(failures)} check(s) failed: ' + ', '.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
