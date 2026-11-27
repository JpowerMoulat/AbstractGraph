"""The benchmarks, by name. Each one is a module here that defines BENCHMARK, a benchmarks.core.Benchmark; core.py describes the interface."""
import importlib

from .core import Benchmark, Module, Query, QueryResult, evaluate, initial_state, run_module, run_query, summarize

NAMES = ("din_sql", "unidm_di", "unidm_dt", "simpleqa")


def get(name: str) -> Benchmark:
    if name not in NAMES:
        raise ValueError(f"unknown benchmark {name!r}; choose from {', '.join(NAMES)}")
    return importlib.import_module(f"benchmarks.{name}").BENCHMARK
