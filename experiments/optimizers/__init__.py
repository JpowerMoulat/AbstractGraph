"""The optimizers, by name. Each one is a module here with main(benchmark, split, argv), which parses its own options from argv and runs on the benchmark; see benchmarks/core.py for what a benchmark offers."""
import importlib

SYSTEMS = ("ebocs", "scope", "llmselector")  # the optimizers proper, in the order run.py --all runs them
NAMES = SYSTEMS + ("llambo", "evaluate")  # LLAMBO runs only when named, not with --all


def get(name: str):
    if name not in NAMES:
        raise ValueError(f"unknown optimizer {name!r}; choose from {', '.join(NAMES)}")
    return importlib.import_module(f"optimizers.{name}")
