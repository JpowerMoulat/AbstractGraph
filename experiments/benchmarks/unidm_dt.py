"""UniDM data transformation (UniDM-DT) on the TDE benchmark, as SCOPE runs it: learn a transformation from a few input/output examples, then apply it to a new input, with five LLM modules.

Splits: bing (Bing-QueryLogs, 102 queries; SCOPE searches on it) and stackoverflow (710 queries; SCOPE's held-out set). Data: python experiments/fetch_data.py fm

The module names are SCOPE's: pattern_summary, task_extraction, pattern_merge, prompt_engineering and transformation. SCOPE's code for them was never released, so their prompts are a reconstruction: pattern_summary and task_extraction read the examples independently, pattern_merge combines them into one rule (together, UniDM's context parsing), prompt_engineering writes the cloze question (p_cq) and transformation fills the blank (p_as).

Each file is one task: a comment line, then "input<TAB><TAB>output" pairs. The first DEMOS pairs are the examples, and every later pair is a query (at least one per file). DEMOS is 4 for Bing-QueryLogs and 3 for StackOverflow, the only rules that give SCOPE's counts: 102 queries and 710. A reply is right if the expected output appears in it as a whole token."""
import re

import abstract_graph as ag
import settings
from benchmarks import unidm
from benchmarks.core import Benchmark, Module, Query

FOLDERS = {"bing": "benchmark-bing-query-logs", "stackoverflow": "benchmark-stackoverflow"}
DEMOS = {"bing": 4, "stackoverflow": 3}

PATTERN_SUMMARY = ag.LLMNode("pattern_summary", None, "Given the examples, describe in one or two short sentences how each output is derived from its input, including any format, unit or rounding.\n\nExamples:\n{examples}", output_key="pattern_summary", effort=settings.EFFORT)
TASK_EXTRACTION = ag.LLMNode("task_extraction", None, "State in one short sentence what transformation these examples perform.\n\n{examples_brief}", output_key="task_extraction", effort=settings.EFFORT)
PATTERN_MERGE = ag.LLMNode("pattern_merge", None, "Combine the task and the pattern into one precise rule that turns any input into its output, and check it against the examples. Write only the rule, in one or two sentences.\n\nTask: {task_extraction}\n\nPattern: {pattern_summary}\n\nExamples:\n{examples}", output_key="pattern_merge", effort=settings.EFFORT)
STAGES = {
    "pattern_summary": [PATTERN_SUMMARY],
    "task_extraction": [TASK_EXTRACTION],
    "pattern_merge": [PATTERN_MERGE],
    "prompt_engineering": [ag.FuncNode("prompt_engineering.claim", lambda s: {"cloze_context": f"{s['pattern_merge']} The examples are: {s['examples_inline']}."}), unidm.cloze_node(unidm.CLOZE_TRANSFORMATION)],
    "transformation": [unidm.answer_node("transformation", "Examples:\n{examples}\n\n{prompt_engineering}")],
}
MODULES = [
    Module("pattern_summary", "Describes, in one or two short sentences, how each output in the examples is derived from its input."),
    Module("task_extraction", "Names the transformation task in one sentence, from the first two examples."),
    Module("pattern_merge", "Combines the task and the pattern description into one rule, checked against the examples.", ("pattern_summary", "task_extraction")),
    Module("prompt_engineering", "Turns the rule, the examples and the new input into a cloze question, from a few-shot example.", ("pattern_merge",)),
    Module("transformation", "Answers the cloze question with the transformed value, with the examples in view.", ("prompt_engineering",)),
]


def read_task(path):  # The (input, output) pairs of one file; the comment line is skipped, and one file separates with a single tab
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return [tuple(re.split(r"\t+", line.strip("\r\n"), maxsplit=1)) for line in lines if line.strip() and not line.startswith("//")]


def load(split):
    folder = FOLDERS[split]
    queries = []
    for path in sorted((unidm.FM / "data_transformation" / folder).glob("*.txt")):
        pairs = read_task(path)
        k = min(DEMOS[split], len(pairs) - 1)
        demos = pairs[:k]
        for i, (value, expected) in enumerate(pairs[k:]):
            queries.append(Query(f"dt-{folder}-{path.stem}-{i}", {"task": "data transformation", "examples": "\n".join(f"{a} -> {b}" for a, b in demos), "examples_brief": "\n".join(f"{a} -> {b}" for a, b in demos[:2]), "examples_inline": "; ".join(f"{a} becomes {b}" for a, b in demos), "target": value}, expected))
    return queries


BENCHMARK = Benchmark(
    name="unidm_dt",
    description="UniDM data transformation on the TDE benchmark: each task gives a few input/output examples and one new input. Two modules read the examples independently (a short description of the pattern, and the task in one sentence), a third merges them into one rule, a fourth writes a cloze question from the rule, and the last fills the blank, with the examples in view. The answer counts as right if the expected output appears in it as a whole token.",
    modules=MODULES,
    stages=STAGES,
    splits={"bing": 102, "stackoverflow": 710},
    load=load,
    is_correct=unidm.is_correct,
    normalize=unidm.normalize,
    valid=unidm.valid,
    version_extra=(tuple(sorted(DEMOS.items())),),
)
