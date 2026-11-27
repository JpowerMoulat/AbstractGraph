"""UniDM data imputation (UniDM-DI) on Restaurant, as SCOPE runs it: fill in a restaurant's missing city with three LLM modules.

Splits: valid (156 rows; SCOPE searches on it) and test (86 rows; SCOPE's held-out set). Context records come from train.csv. Data: python experiments/fetch_data.py fm

The modules are SCOPE's three: data_parsing (the paper's p_dp) turns the context records into prose, prompt_engineering (p_cq) writes the task as a cloze question, and imputation (p_as) fills the blank. SCOPE turns off UniDM's LLM context retrieval (metadata_wise and instance_wise are False), so the context is chosen without an LLM: INSTANCES records sampled from train.csv, the same ones for a query on every run. A reply is right if the true city appears in it as a whole token."""
import csv
import random

import abstract_graph as ag
import settings
from benchmarks import unidm
from benchmarks.core import SEED, Benchmark, Module, Query

DATASET = unidm.FM / "data_imputation" / "Restaurant"
TARGET = "city"  # the attribute UniDM imputes on Restaurant
INSTANCES = 4  # context records; SCOPE sets instance_num=3, but its cache puts data_parsing at about 171 input tokens, which fits 4 Restaurant records better than 3

DATA_PARSING = ag.LLMNode("data_parsing", None, "Given the data, convert the items into a textual format that encompasses all relevant information in a logical order, with one short sentence per item:\n[{context}]", output_key="data_parsing", effort=settings.EFFORT)
STAGES = {
    "data_parsing": [DATA_PARSING],
    "prompt_engineering": [ag.FuncNode("prompt_engineering.claim", lambda s: {"cloze_context": s["data_parsing"]}), unidm.cloze_node(unidm.CLOZE_IMPUTATION)],
    "imputation": [unidm.answer_node("imputation")],
}
MODULES = [
    Module("data_parsing", "Context parsing: rewrites four serialized restaurant records (name, address, city, phone, type) as logically ordered prose."),
    Module("prompt_engineering", "Target prompt construction: turns the task, the parsed context and the record with the missing city into a cloze question, from a few-shot example.", ("data_parsing",)),
    Module("imputation", "Answers the cloze question with the missing city.", ("prompt_engineering",)),
]


def read_csv(name):
    with open(DATASET / f"{name}.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def serialize(row, hide=None):  # "name: x, addr: y, ..."; the hidden attribute is shown as "?"
    return ", ".join(f"{k}: {'?' if k == hide else v}" for k, v in row.items())


def load(split):
    pool = read_csv("train")
    queries = []
    for i, row in enumerate(read_csv(split)):
        context = random.Random(f"{SEED}-{split}-{i}").sample(pool, INSTANCES)  # fixed per query, so its prompts and cached calls never change
        queries.append(Query(f"di-{split}-{i}", {"task": "data imputation", "context": "\n".join(serialize(r) for r in context), "target": serialize(row, hide=TARGET)}, row[TARGET]))
    return queries


BENCHMARK = Benchmark(
    name="unidm_di",
    description="UniDM data imputation on the Restaurant table: parse four context records into prose, write the task as a cloze question, then fill in the missing city. Prices are estimated USD per call.",
    modules=MODULES,
    stages=STAGES,
    splits={"valid": 156, "test": 86},
    load=load,
    is_correct=unidm.is_correct,
    normalize=unidm.normalize,
    valid=unidm.valid,
    version_extra=(TARGET, INSTANCES),
)
