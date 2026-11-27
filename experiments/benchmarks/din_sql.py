"""DIN-SQL (Pourreza & Rafiei, NeurIPS 2023) on BIRD, as SCOPE runs it: four LLM modules, schema linking, classification, SQL generation and self-correction.

Splits: minidev (BIRD mini-dev, 500 questions; SCOPE searches on it) and dev (BIRD-dev, 1534 questions; SCOPE's held-out set). Both use the 11 BIRD-dev SQLite databases. Data: python experiments/fetch_data.py bird

A port of SCOPE's src/workflows/din_sql/DIN_SQL.py. The few-shot prompts in prompts/din_sql are copied from it unchanged. Each module is a FuncNode that builds the prompt, the LLMNode, and a FuncNode that parses the reply. Scoring is execution accuracy: the predicted and gold SQL must return the same set of rows on the BIRD SQLite database.

Where this port differs from SCOPE, on purpose:
- The few-shot examples refer to Spider's college_2 schema, which SCOPE looks up in BIRD's tables.json, where it is missing; its prompts then hold a stray "Foreign_keys = ]" line. Here the college_2 schema is taken from the schema-linking examples, as in the original DIN-SQL.
- SCOPE stops generation at "Q:" (and at "#", ";" or a blank line when debugging) on models that accept stop sequences. AbstractGraph has no stop sequences, so the replies are cut at those strings afterwards, and code fences are removed.
- USE_EVIDENCE adds BIRD's hint to the question. SCOPE leaves it out, so it is off here too.
- The mini-dev questions are BIRD's own archived file. SCOPE's copy differs only in the gold SQL of question 879, which BIRD corrected to sort a text column as a number."""
import hashlib
import json
import re
import sqlite3
import threading
import time
from functools import lru_cache

import abstract_graph as ag
import settings
from benchmarks.core import DATA, PROMPTS, Benchmark, Module, Query

BIRD = DATA / "bird"
SPLIT_FILES = {"minidev": "minidev.json", "dev": "dev.json"}
USE_EVIDENCE = False  # SCOPE leaves out BIRD's evidence; True appends it to the question as a hint
QUERY_TIMEOUT_S = 30.0  # SCOPE uses 5 s; some gold queries on the larger BIRD databases are slower than that, and a gold query that times out scores 0 for every assignment
INSTRUCTION_PREFIX = "Follow the instructions and example format below exactly.\n"

EXAMPLES = {name: (PROMPTS / "din_sql" / f"{name}_examples.txt").read_text(encoding="utf-8") for name in ("schema_linking", "classification", "easy", "medium", "hard")}
COLLEGE_2 = EXAMPLES["schema_linking"][: EXAMPLES["schema_linking"].index("\nQ:") + 1]  # the first example's schema is college_2, which the other examples are written against


# ---------------------------------------------------------------------------
# Schemas, in DIN-SQL's "Table t, columns = [*,a,b]" form
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def schemas():  # {db_id: (fields, foreign_keys, primary_keys)} from BIRD's dev_tables.json
    out = {}
    for db in json.loads((BIRD / "dev_tables.json").read_text(encoding="utf-8")):
        tables, cols = db["table_names_original"], db["column_names_original"]
        columns = {t: ["*"] for t in tables}
        for table_index, name in cols:
            if table_index >= 0:
                columns[tables[table_index]].append(name)
        fields = "".join(f"Table {t}, columns = [{','.join(columns[t])}]\n" for t in sorted(tables))  # SCOPE groups with pandas, which sorts the table names
        fks = "[" + ",".join(f"{tables[cols[a][0]]}.{cols[a][1]} = {tables[cols[b][0]]}.{cols[b][1]}" for a, b in db["foreign_keys"]) + "]"
        pk_ids = [k for key in db["primary_keys"] for k in (key if isinstance(key, list) else [key])]  # a composite key is a list of column ids; SCOPE's copy of the file lists them one by one
        pks = "[" + ",".join(f"{tables[cols[k][0]]}.{cols[k][1]}" for k in pk_ids) + "]\n"
        out[db["db_id"]] = (fields, fks, pks)
    return out


def college_and(db_id, with_fks=True):  # The college_2 schema the examples use, then the target database's
    fields, fks, _ = schemas()[db_id]
    if not with_fks:
        return re.sub(r"Foreign_keys = .*\n", "", COLLEGE_2) + fields + "\n"
    return COLLEGE_2 + fields + f"Foreign_keys = {fks}\n\n"


# ---------------------------------------------------------------------------
# Prompt builders and reply parsers, one pair per module
# ---------------------------------------------------------------------------

def strip_fences(text):  # Removes ```sql fences that chat models add despite the instructions
    return re.sub(r"```(?:sql|sqlite)?", "", text, flags=re.I)


def cut_at(text, stops):  # What a stop sequence would have left: the text before the first of `stops`
    ends = [i for i in (text.find(s) for s in stops) if i >= 0]
    return text[: min(ends)] if ends else text


def schema_linking_prompt(state):
    fields, fks, _ = schemas()[state["db_id"]]
    instruction = INSTRUCTION_PREFIX + "# Find the schema_links for generating SQL queries for each question based on the database schema and Foreign keys.\n# Strictly follow the example format; do not add extra text.\n"
    return {"schema_linking_prompt": instruction + EXAMPLES["schema_linking"] + fields + f"Foreign_keys = {fks}\n" + f'Q: "{state["question"]}"\nA: Let\'s think step by step.'}


def schema_linking_parse(state):  # SCOPE keeps the text after "Schema_links: ", or "[]"
    raw = cut_at(state["schema_linking_raw"], ["Q:"])
    links = raw.split("Schema_links: ")[1].strip() if "Schema_links: " in raw else "[]"
    return {"schema_linking": links.splitlines()[0] if links else "[]"}


def classification_prompt(state):
    instruction = INSTRUCTION_PREFIX + "# For the given question, classify it as EASY, NON-NESTED, or NESTED based on nested queries and JOIN.\n\nif need nested queries: predict NESTED\nelif need JOIN and don't need nested queries: predict NON-NESTED\nelif don't need JOIN and don't need nested queries: predict EASY\n\nReturn outputs strictly in the example format; do not add extra text.\n"
    return {"classification_prompt": instruction + college_and(state["db_id"]) + EXAMPLES["classification"] + f'Q: "{state["question"]}"\nschema_links: {state["schema_linking"][1:]}\nA: Let\'s think step by step.'}  # [1:] drops the opening bracket, as SCOPE and the original DIN-SQL do


def label_of(classification):  # EASY, NON-NESTED or NESTED; NESTED when the reply has no label, as in SCOPE
    found = re.search(r"Label:\s*\"?([A-Z-]+)", classification)
    return found.group(1) if found and found.group(1) in ("EASY", "NON-NESTED", "NESTED") else "NESTED"


def sub_question_of(classification):
    found = re.search(r'questions = \["(.*?)"\]', classification)
    return found.group(1) if found else ""


def classification_parse(state):  # Keeps only the label and the sub-question, in the reply's own format, so equal decisions compare equal
    raw = cut_at(state["classification_raw"], ["Q:"])
    return {"classification": f'Label: "{label_of(raw)}"\nquestions = ["{sub_question_of(raw)}"]'}


def execution_prompt(state):  # The classification picks one of DIN-SQL's three generation prompts; all three run on the "execution" module's model, as in SCOPE
    q, links, db = state["question"], state["schema_linking"], state["db_id"]
    label = label_of(state["classification"])
    if label == "EASY":
        instruction = INSTRUCTION_PREFIX + "# Use the the schema links to generate the SQL queries for each of the questions.\n# Strictly follow the example format; do not add extra text.\n"
        prompt = instruction + college_and(db, with_fks=False) + EXAMPLES["easy"] + f'Q: "{q}"\nSchema_links: {links}\nSQL:'
    elif label == "NON-NESTED":
        instruction = INSTRUCTION_PREFIX + "# Use the the schema links and Intermediate_representation to generate the SQL queries for each of the questions.\n# Strictly follow the example format; do not add extra text.\n"
        prompt = instruction + college_and(db) + EXAMPLES["medium"] + f'Q: "{q}"\nSchema_links: {links}\nA: Let\'s think step by step.'
    else:
        instruction = INSTRUCTION_PREFIX + "# Use the intermediate representation and the schema links to generate the SQL queries for each of the questions.\n# Strictly follow the example format; do not add extra text.\n"
        stepping = f'\nA: Let\'s think step by step. "{q}" can be solved by knowing the answer to the following sub-question "{sub_question_of(state["classification"])}".'
        prompt = instruction + college_and(db) + EXAMPLES["hard"] + f'Q: "{q}"\nschema_links: {links}' + stepping + '\nThe SQL query for the sub-question"'
    return {"execution_prompt": prompt, "execution_branch": label}


def execution_parse(state):  # EASY replies are the SQL itself; the others reason first and end with "SQL: ..."; a reply without it becomes "SELECT", as in SCOPE
    raw = strip_fences(cut_at(state["execution_raw"], ["Q:"]))
    if state["execution_branch"] != "EASY":
        raw = raw.split("SQL: ")[1] if "SQL: " in raw else "SELECT"
    return {"execution": " ".join(raw.split())}


def debug_prompt(state):
    fields, fks, pks = schemas()[state["db_id"]]
    instruction = INSTRUCTION_PREFIX + "#### For the given question, use the provided tables, columns, foreign keys, and primary keys to fix the given SQLite SQL QUERY for any issues. If there are any problems, fix them. If there are no issues, return the SQLite SQL QUERY as is.\n#### Use the following instructions for fixing the SQL QUERY:\n1) Use the database values that are explicitly mentioned in the question.\n2) Pay attention to the columns that are used for the JOIN by using the Foreign_keys.\n3) Use DESC and DISTINCT when needed.\n4) Pay attention to the columns that are used for the GROUP BY statement.\n5) Pay attention to the columns that are used for the SELECT statement.\n6) Only change the GROUP BY clause when necessary (Avoid redundant columns in GROUP BY).\n7) Use GROUP BY on one column only.\n\n"
    return {"debug_prompt": instruction + fields + f"Foreign_keys = {fks}\n" + f"Primary_keys = {pks}" + f"#### Question: {state['question']}\n#### SQLite SQL QUERY\n{state['execution']}\n#### SQLite FIXED SQL QUERY:\nReturn only the fixed SQL in one line; do not add extra text.\n"}


def debug_parse(state):  # SCOPE stops at "#", ";" or a blank line; header lines the model echoes are dropped first, and an empty reply keeps the SQL it was given
    lines = [l for l in strip_fences(state["debug_raw"]).strip().splitlines() if not l.lstrip().startswith("#")]
    sql = " ".join(cut_at("\n".join(lines).strip(), [";", "\n\n"]).split())
    return {"debug": sql or state["execution"]}


def llm(name):  # The module's LLMNode: the whole prompt comes from the slot its FuncNode filled
    return ag.LLMNode(name, None, "{" + name + "_prompt}", output_key=f"{name}_raw", effort=settings.EFFORT)


STAGES = {
    "schema_linking": [ag.FuncNode("schema_linking.prompt", schema_linking_prompt), llm("schema_linking"), ag.FuncNode("schema_linking.parse", schema_linking_parse)],
    "classification": [ag.FuncNode("classification.prompt", classification_prompt), llm("classification"), ag.FuncNode("classification.parse", classification_parse)],
    "execution": [ag.FuncNode("execution.prompt", execution_prompt), llm("execution"), ag.FuncNode("execution.parse", execution_parse)],
    "debug": [ag.FuncNode("debug.prompt", debug_prompt), llm("debug"), ag.FuncNode("debug.parse", debug_parse)],
}
MODULES = [
    Module("schema_linking", "Finds the tables, columns, foreign keys and cell values the question needs, from the database schema and few-shot examples."),
    Module("classification", "Classifies the question as EASY (no JOIN), NON-NESTED (JOIN) or NESTED, and writes a sub-question for nested ones.", ("schema_linking",)),
    Module("execution", "Writes the SQL with one of three few-shot prompts picked by the class; the NESTED prompt reasons through the sub-question first.", ("schema_linking", "classification")),
    Module("debug", "Self-correction: checks the SQL against the schema and question and returns a fixed one-line query.", ("execution",)),
]


# ---------------------------------------------------------------------------
# Scoring: execution accuracy, as in SCOPE's DINSQLBenchmark
# ---------------------------------------------------------------------------

_gold = {}
_gold_lock = threading.Lock()


def execute(sql, db_id):  # (ok, rows) on a read-only connection; a query running past QUERY_TIMEOUT_S is aborted
    conn = sqlite3.connect(f"file:{BIRD / 'databases' / db_id / f'{db_id}.sqlite'}?mode=ro", uri=True, timeout=1.0)
    conn.text_factory = bytes  # compares TEXT as bytes, as SCOPE does
    started = time.time()
    conn.set_progress_handler(lambda: int(time.time() - started > QUERY_TIMEOUT_S), 10000)
    try:
        cursor = conn.execute(sql.strip().rstrip(";"))
        return True, cursor.fetchall() if cursor.description is not None else None
    except Exception as error:
        return False, str(error)
    finally:
        conn.close()


def is_correct(query, output):  # Same row count and the same set of rows
    key = (query.input["db_id"], query.expected)
    with _gold_lock:
        gold = _gold.get(key)
    if gold is None:
        gold = execute(query.expected, query.input["db_id"])
        with _gold_lock:
            _gold[key] = gold
    ok, rows = execute(output, query.input["db_id"])
    if not (gold[0] and ok) or rows is None or gold[1] is None:
        return False
    return len(rows) == len(gold[1]) and set(map(tuple, rows)) == set(map(tuple, gold[1]))


def valid(module, output):  # A generation that never reached "SQL: " is broken, and is called again
    return not (module == "execution" and output == "SELECT")


def load(split):
    rows = json.loads((BIRD / SPLIT_FILES[split]).read_text(encoding="utf-8"))
    return [Query(f"bird-{split}-{r['question_id']}", {"question": r["question"] + (f" Hint: {r['evidence']}" if USE_EVIDENCE and r.get("evidence") else ""), "db_id": r["db_id"], "difficulty": r["difficulty"]}, r["SQL"]) for r in rows]


BENCHMARK = Benchmark(
    name="din_sql",
    description="DIN-SQL text-to-SQL on BIRD: schema linking, classification, SQL generation by class, then self-correction. The answer is right if it returns the same rows as the gold SQL. Prices are estimated USD per call.",
    modules=MODULES,
    stages=STAGES,
    splits={"minidev": 500, "dev": 1534},
    load=load,
    is_correct=is_correct,
    valid=valid,
    version_extra=tuple(hashlib.sha256(text.encode()).hexdigest() for text in EXAMPLES.values()) + (USE_EVIDENCE, "din-sql-port-1"),  # the last item names the parsing code's version; change it when a parser changes
)
