"""OpenAI's SimpleQA, which asks for obscure facts without web search, so a model cannot reason its way to a fact it does not know.

Split: test, the questions whose expected answer has at most MAX_ANSWER_WORDS words. Data: python experiments/fetch_data.py simpleqa

Two modules answer independently and a third decides, a smaller form of LLMSelector's debate. The prompts and query ids are unchanged from the earlier simpleqa_pipeline.py, so the outputs it cached are reused."""
import csv
import re
import unicodedata

import abstract_graph as ag
import settings
from benchmarks.core import DATA, Benchmark, Module, Query

MAX_ANSWER_WORDS = 5  # keep questions with short expected answers, which simple scoring can judge reliably
MAX_EXTRA_WORDS = 4  # a reply may hold this many words beyond the expected answer, such as a title before a name
MONTHS = {name: i + 1 for i, name in enumerate("january february march april may june july august september october november december".split())}
MONTH = "(" + "|".join(MONTHS) + ")"
ONE_LINE = 'Reply with one line only, exactly of the form "Answer: <short answer>". If you are unsure, give your best guess.'

ANSWER_1 = ag.LLMNode("answer_1", "You answer factual questions precisely.", "{question}\n\n" + ONE_LINE, output_key="answer_1", effort=settings.EFFORT)
ANSWER_2 = ag.LLMNode("answer_2", "You answer factual questions precisely, and you think about which specific fact is being asked for.", "{question}\n\n" + ONE_LINE, output_key="answer_2", effort=settings.EFFORT)
DECIDE = ag.LLMNode("decide", "You compare answers to a factual question and give the final answer, using your own knowledge too.", "Question: {question}\n\nFirst answer: {answer_1}\n\nSecond answer: {answer_2}\n\n" + ONE_LINE, output_key="decide", effort=settings.EFFORT)
STAGES = {"answer_1": [ANSWER_1], "answer_2": [ANSWER_2], "decide": [DECIDE]}
MODULES = [
    Module("answer_1", "Answers the factual question from memory."),
    Module("answer_2", "Answers the same question independently, from memory."),
    Module("decide", "Compares both answers and gives the final answer, using its own knowledge too.", ("answer_1", "answer_2")),
]


def final_answer(output):  # The text after the last "Answer:" in a reply, or None
    found = re.findall(r"answer\W*?:\W*?\s*(.+)", output, re.I)
    return found[-1].strip(" `*") if found else None


def _date(match):  # A matched date as "year month day", so that reading "june 2004" in an answer also matches "june 5, 2004"
    parts = match.groupdict()
    return " ".join(str(p) for p in (parts["year"], MONTHS[parts["month"]], parts.get("day")) if p)


def canon(text):  # Lower case, no accents, articles or punctuation, thousands separators removed, and dates in one form
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).lower()
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(rf"\b(?P<month>{MONTH[1:-1]})\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<year>\d{{4}})\b", _date, text)
    text = re.sub(rf"\b(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<month>{MONTH[1:-1]}),?\s+(?P<year>\d{{4}})\b", _date, text)
    text = re.sub(rf"\b(?P<month>{MONTH[1:-1]}),?\s+(?P<year>\d{{4}})\b", _date, text)
    text = re.sub(r"(?<!\d)\.|\.(?!\d)|[^\w\s.]", " ", text)
    return " ".join(word for word in text.split() if word not in ("a", "an", "the"))


def matches(expected, reply):  # A year or text must appear whole in a short reply; any other number must be the only number there
    want, got = canon(expected), canon(reply)
    if re.fullmatch(r"\d+(\.\d+)?", want) and not re.fullmatch(r"\d{4}", want):
        return re.findall(r"\d+(?:\.\d+)?", got) == [want]
    return f" {want} " in f" {got} " and len(got.split()) <= len(want.split()) + MAX_EXTRA_WORDS


def is_correct(query, output):
    text = final_answer(output)
    return text is not None and matches(query.expected, text)


def valid(module, output):  # A reply without an answer line is broken, and is called again
    return final_answer(output) is not None


def normalize(module, output):  # Keeps only the answer line, so equal answers compare equal and the cache can reuse the modules after them
    text = final_answer(output)
    return f"Answer: {text}" if text else output.strip()


def load(split):
    with open(DATA / "simpleqa" / "simple_qa_test_set.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [Query(f"sq-{i}", r["problem"], r["answer"]) for i, r in enumerate(rows) if len(r["answer"].split()) <= MAX_ANSWER_WORDS]  # the input stays a plain string, as before, so cached outputs keep their keys


BENCHMARK = Benchmark(
    name="simpleqa",
    description="Answers obscure factual questions from memory: two independent answers, then a decision. Prices are estimated USD per call.",
    modules=MODULES,
    stages=STAGES,
    splits={"test": 4161},
    load=load,
    is_correct=is_correct,
    gold_output=lambda q: f"Answer: {q.expected}",
    normalize=normalize,
    valid=valid,
)
