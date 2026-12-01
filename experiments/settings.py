# Shared settings for every experiment: the model pool, the reasoning effort and where the API keys are loaded from.
import os
from pathlib import Path

from dotenv import load_dotenv

import abstract_graph
from abstract_graph import Model

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


MODELS = [ 
   Model("qwen3.7-flash", "Dashscope", price_in=0.03, price_out=0.13, effort="none"), # thinking off: with any other effort it always thinks, which made it dearer than Haiku in practice (about 2,200 reasoning tokens a call)
   Model("deepseek-v4.1-flash", "Dashscope", price_in=0.30, price_out=1.20), # the peak price (8 AM-10 PM UTC+8); the off-peak half price (10 PM-8 AM UTC+8, 3 PM-1 AM in Denmark in winter) is deliberately ignored, so costs and search budgets never depend on the time of day and only the real bill is lower
   Model("claude-haiku-5-5", "Anthropic", price_in=0.10, price_out=0.50), 
   Model("gpt-6.1-sol", "OpenAI", price_in=2.00, price_out=10.00), 
]
EFFORT = "low"  # sent to every model that reasons, of either vendor; reasoning bills as output tokens, so higher effort costs more
ESTIMATOR_MODEL = "gpt-6.1-sol"  # reads the failed traces and estimates the load; must be in MODELS
LLMSELECTOR_DIAGNOSER_MODEL = "claude-haiku-5-5"  # judges which module caused a wrong answer during LLMSelector's search; must be in MODELS, or None (or "NONE") to run LLMSelector without a diagnoser
QUERIES = 120  # queries the search runs on in each run; --queries overrides it

MAX_PRICES = {"unidm_di": 2, "unidm_dt": 5, "simpleqa":3}  # USD the search may spend on each benchmark, agent calls and load-estimator calls together; no new test starts after this, a running one finishes, so it can overshoot. --max-price overrides it
MAX_PRICE_OTHER = 2  # the budget of a benchmark not listed above
def max_price(benchmark: str) -> float:  # The default search budget of a benchmark
    return MAX_PRICES.get(benchmark, MAX_PRICE_OTHER)

SEED = 42  # the random seed of every optimizer, so a repeat of a run uses the next seeds (run.py --all --seeds 42 43 44); --seed overrides it
WORKERS = 30  # agent calls run in parallel threads within a test; --workers overrides it

abstract_graph.EFFORT_OVERRIDES.update({m.name: m.effort for m in MODELS if m.effort})  # a model's own effort wins over EFFORT

KEY_FOR_VENDOR = {"OpenAI": "OPENAI_API_KEY", "Anthropic": "ANTHROPIC_API_KEY", "Dashscope": "DASHSCOPE_API_KEY"}
TYPICAL_TOKENS_IN, TYPICAL_TOKENS_OUT = 400, 150  # only used to rank the models and for the list price shown on each point; real costs come from token counts

def load_api_keys():  # Loads ../.env, which wins over any key already set in the shell, and stops if a key the pool needs is missing
    load_dotenv(ENV_FILE, override=True)
    missing = sorted({KEY_FOR_VENDOR[m.vendor] for m in MODELS if not os.getenv(KEY_FOR_VENDOR[m.vendor])})
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)}: copy .env.example to {ENV_FILE} and fill it in")
