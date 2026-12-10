# Experiments

Benchmarks for choosing one LLM per module of a compound AI pipeline, and the optimizers that make that choice. The benchmarks depend only on AbstractGraph, so every optimizer runs exactly the same pipelines, prompts, data and scoring.

## Setup

```bash
python experiments/fetch_data.py              # downloads every dataset from its publisher then checks it
python experiments/check_benchmarks.py        # checks every benchmark without calling an LLM; exit status 0 means all passed
```

API keys go in `AbstractGraph/.env`. The model pool, reasoning effort and Ebocs defaults are in `settings.py`. A model can carry its own effort (`Model(..., effort="none")`), which wins over `EFFORT`; Qwen runs with thinking off.

## Running

```bash
python experiments/run.py --list                                     # optimizers, benchmarks, splits, and whether each reference exists
python experiments/run.py --reference unidm_di                       # every module on the most expensive model; SCOPE needs it first
python experiments/run.py --all unidm_di                               # Ebocs, SCOPE and LLMSelector on one pipeline in turn, running its reference first if it is missing; a system that already has a result for the pipeline is skipped (--rerun runs it again); only --seeds, --dry-run, --fresh, --workers and --rerun can follow
python experiments/run.py --all unidm_di --seeds 42 43 44            # the same three seeds for every system, one seed after the other; each seed has its own result files (<pipeline>_seed<seed>_result.json) and the reference is run once
python experiments/run.py scope unidm_di                             # SCOPE on the whole split, until the budget is spent or an early stop (best configuration unchanged for 15 x queries evaluations; SCOPE's own default is 30) fires; the reason is logged. --iterations limits the iterations, and --early-stop-patience 0 turns the early stop off
python experiments/run.py llmselector unidm_di                       # LLMSelector with its diagnoser, up to twice the benchmark's budget in settings.MAX_PRICES
python experiments/run.py llambo unidm_di                            # LLAMBO, searching for the most accurate configuration until the budget in settings.MAX_PRICES is spent, its own LLM calls (settings.LLAMBO_SURROGATE_MODEL) included; --trials limits the trials
python experiments/run.py ebocs unidm_di --dry-run            # fake LLM calls: checks the plumbing, costs nothing
python experiments/run.py ebocs unidm_di --queries 30 --max-price 0.1
python experiments/run.py ebocs unidm_di --split test         # a held-out split
python experiments/run.py ebocs unidm_di --help               # the optimizer's own options
python experiments/run.py evaluate unidm_di --model qwen3.7-flash    # no search: one fixed assignment, e.g. a chosen configuration on a held-out split
python experiments/run.py evaluate unidm_di --split test --model qwen3.7-flash --assign imputation=gpt-6.1-sol
```

Every optimizer shows the same live bar: the running batch's queries done, the spend so far against the budget, elapsed time and time left, LLM calls and cache hits.

Results go to `results/<optimizer>/<pipeline>_seed<seed>_result.json`, run logs to `logs/`.

### Caching and cost

Each optimizer keeps its caches in its own folder, `results/<optimizer>/`, and never reads another's (`optimizers/caching.py`):

- `estimates.sqlite` persists across runs: estimates such as Ebocs's load estimates and measured costs, keyed by the settings they were made with, so the same optimizer with the same settings does not estimate again. SCOPE, LLMSelector and LLAMBO make no estimates.
- `runs/<run id>.sqlite` holds the results made during one run, for that run's own reuse. The identical command resumes an unfinished run after a crash; `--fresh` starts over. When the run concludes, the file is deleted, so no later run reuses it.

The reported cost is what was billed: tokens actually paid for, over every attempt of a run. Cache hits cost nothing. Ebocs's `--max-price` covers the whole run, its load-estimator calls included. Stopping a run (Ctrl+C) cancels the queries not yet started; the ones already running finish and are cached and counted, so a resume pays for nothing twice.

### Prices and results made before 25 November 2026

Costs use the prices in `settings.py`, which are the on-peak prices, so a cost or a budget never depends on the hour a run happened. DeepSeek V4.1 Flash has an off-peak half price (10 PM to 8 AM UTC+8, which is 3 PM to 1 AM in Denmark in winter, 4 PM to 2 AM in summer); it is ignored on purpose, and only the real bill is lower.

Until 25 November 2026 `settings.py` held the off-peak price for DeepSeek ($0.15 in, $0.60 out per million tokens, now $0.30 and $1.20). Every result made before then, including all of the first UniDM-DI and UniDM-DT runs, books its DeepSeek calls at the off-peak price. Their cost per query and search cost are too low for configurations that use DeepSeek, and the runs that happened during the peak hours were actually billed about twice as much for those calls. The results have not been recalculated. A run that was started before the change and finished after it mixes both prices; the Ebocs UniDM-DT seed 43 run is one. The token counts in the run logs are exact, so the old costs can be recalculated from them.

### The reference configuration

`run.py --reference <benchmark>` runs every module on the most expensive model in `settings.MODELS` (or `--model`) over the whole split, and saves the accuracy, cost and per-query results to `results/reference/` (`optimizers/reference.py`). It shows the all-strongest quality, as in the SCOPE paper; it is a reference point, not an upper bound, since mixed configurations can score higher. SCOPE stops before spending anything if the reference for its current settings is missing, and says which command to run. It sets its quality threshold from the reference and starts from its per-query results, whose cost the paper leaves out of the search budget; the reference's own cost is reported when it runs. A reference is tied to the benchmark's version (prompts and effort) and the model's prices, so changing either needs a new one. It is saved only when every query has a result: a crash or failed queries resume with the same command. Each reference run writes the same full run log to `logs/` as an optimizer run.

## Benchmarks

| Name | Pipeline | Modules | Splits (search, held-out) | Data | Scoring |
|---|---|---|---|---|---|
| `unidm_di` | UniDM data imputation | data_parsing, prompt_engineering, imputation | valid 156, test 86 | Restaurant (FM) | true city in the reply |
| `unidm_dt` | UniDM data transformation | pattern_summary, task_extraction, pattern_merge, prompt_engineering, transformation | bing 102, stackoverflow 710 | TDE (FM) | expected output in the reply |
| `simpleqa` | generate and verify: a question analysis, candidate answers, a choice among them, a short answer | analyst, generator, verifier, formatter | valid `settings.QUERIES`, test the rest of 4161 | SimpleQA | normalised answer match |

`unidm_di` and `unidm_dt` follow the SCOPE paper (Huang et al., KDD 2026): the same modules, datasets, splits and scoring. Each file's docstring lists where it departs from SCOPE. SCOPE never released its UniDM code, so the UniDM prompts are rebuilt from the UniDM paper, sized to the token counts in SCOPE's result cache.

### Data sources

| Folder | Source | Used by |
|---|---|---|
| `data/fm` | the FM data-wrangling benchmarks (Narayan et al., VLDB 2023), as used by UniDM and SCOPE | unidm_di, unidm_dt |
| `data/simpleqa` | OpenAI's SimpleQA test set | simpleqa |

`data/` is not versioned. `data_manifest.json` holds the SHA-256 of every file, so `fetch_data.py --check` tells you whether a machine has exactly the data the results were produced on.

## Layout

```
benchmarks/core.py       the Benchmark interface, plus run_module, run_query and evaluate for any optimizer
benchmarks/<name>.py     one benchmark each; defines BENCHMARK
optimizers/<name>.py     one optimizer each; defines main(benchmark, split, argv)
optimizers/progress.py   the shared progress bar and running spend (Tracker)
optimizers/evaluate.py   no search: one fixed assignment
optimizers/reference.py  the all-strongest reference configuration (run.py --reference)
optimizers/scope.py      adapter for SCOPE, whose code stays in its own repository (SCOPE_PATH, default: a SCOPE folder next to AbstractGraph); needs torch
optimizers/llmselector.py adapter for the released LLMSelector, also in its own repository (LLMSELECTOR_PATH, default: an LLLMSelector folder next to AbstractGraph); needs pandas, tqdm and sqlitedict
optimizers/llambo.py     adapter for the released LLAMBO, also in its own repository (LLAMBO_PATH, default: a LLAMBO folder next to AbstractGraph); needs langchain-core, tiktoken, aiohttp and scipy
optimizers/caching.py    each system's caches: persistent estimates, run-scoped results
run.py                   run.py <optimizer> <benchmark> [--split S] [optimizer options]
check_benchmarks.py      checks without LLM calls, for automated runs
fetch_data.py            downloads and checks the data
settings.py              model pool, effort, Ebocs defaults
```

## Adding an optimizer

Optimizers are separate projects: Ebocs is an installed package, and SCOPE, LLMSelector and LLAMBO stay in their own repositories. `optimizers/` holds only the adapters that connect them to the benchmarks, plus what they share (progress bar, caching, the reference run). Only an optimizer's own adapter imports it, so the benchmarks, `evaluate` and `--reference` run without any optimizer installed.

Create `optimizers/<name>.py` with `main(benchmark, split, argv)`, and add the name to `NAMES` in `optimizers/__init__.py`. What a benchmark offers:

- `benchmark.modules`: the modules to assign models to, in order, each with the modules it reads.
- `benchmark.queries(split, n)`: the first n queries after a fixed shuffle.
- `evaluate(benchmark, queries, assignment)`: runs whole queries under `{module: model}` in parallel and returns one `QueryResult` per query, with correctness, cost in USD, latency, every module's output, and any error. Use this for optimizers that test configurations query by query, such as SCOPE or random search.
- `run_module(benchmark, module, model, state)`: one module at a time, for optimizers that cache or reuse module outputs, such as Ebocs.

Both paths normalise outputs and retry broken ones the same way, so results are comparable across optimizers.

For progress and running cost, evaluate through `optimizers.progress.Tracker` instead of calling `evaluate` directly: `tracker.evaluate(benchmark, queries, assignment, label)` draws the shared bar, keeps the spend in `tracker.spent`, and `tracker.over_budget()` says when a USD budget is used up. Pass `cached=n` for queries the optimizer took from its own cache, so they show as done and cost nothing. `optimizers/evaluate.py` is the smallest example.

## Adding a benchmark

Create `benchmarks/<name>.py` that defines `BENCHMARK = Benchmark(...)`, and add the name to `NAMES` in `benchmarks/__init__.py`. Each module is a list of AbstractGraph nodes holding exactly one `LLMNode` named after the module; its output is the state slot of that name. Add the data to `fetch_data.py`, run `fetch_data.py --write-manifest <source>` once you have checked the files, and run `check_benchmarks.py`.
