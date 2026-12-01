"""OpenAI's SimpleQA, which asks for obscure facts without web search, so a model cannot reason its way to a fact it does not know.

Splits, of the questions whose expected answer has at most MAX_ANSWER_WORDS words, shuffled once with a fixed seed: valid, the first settings.QUERIES of them, which every optimizer and the reference run on; and test, all the others, held out. Raising settings.QUERIES keeps the earlier valid questions and moves more from test. Data: python experiments/fetch_data.py simpleqa

Generate and verify, in four modules:
- analyst states what the question asks for, without answering it;
- generator proposes up to MAX_CANDIDATES answers from memory;
- verifier weighs the candidates and picks one by its number;
- formatter writes the picked candidate as a short answer.
The verifier cannot bring in an answer of its own: code turns its reply into the answer of the candidate it numbered, and anything else it wrote is dropped. The formatter is shown only that answer, neither the question nor the candidate's note."""
import csv
import random
import re
import unicodedata

import abstract_graph as ag
import settings
from benchmarks.core import DATA, SEED, Benchmark, Module, Query

MAX_ANSWER_WORDS = 5  # keep questions with short expected answers, which simple scoring can judge reliably
USABLE = 4161  # the questions of the data file with such an answer
SEARCH = min(settings.QUERIES, USABLE)  # the size of the valid split
MAX_EXTRA_WORDS = 4  # a reply may hold this many words beyond the expected answer, such as a title before a name
MAX_CANDIDATES = 5  # the most answers the generator passes on to the verifier
MONTHS = {name: i + 1 for i, name in enumerate("january february march april may june july august september october november december".split())}
MONTH = "(" + "|".join(MONTHS) + ")"
LIST_ITEM = re.compile(r"^\s*(?:\d+\s*[.)]|[-*•])\s+(.+?)\s*$", re.M)
NOTE = re.compile(r"\s*(?:--|—|\s–\s)")  # what separates a candidate from the note after it

ANALYST = ag.LLMNode("analyst", "You analyse factual questions. You never answer them.", "Question: {question}\n\nState what is being asked for, in at most three short lines:\nType: the kind of answer, such as a person, date, number, place or title.\nConditions: everything the answer must satisfy.\nPrecision: how exact the answer must be, such as a full date or only a year.\nDo not answer the question or suggest an answer.", output_key="analyst", effort=settings.EFFORT)
GENERATOR = ag.LLMNode("generator", "You recall facts and propose possible answers to factual questions.", "Question: {question}\n\nAnalysis of the question:\n{analyst}\n\nPropose up to " + str(MAX_CANDIDATES) + " different possible answers from your own knowledge, the most likely first. Reply with a numbered list only, one candidate a line, exactly of the form \"1. <short answer> -- <a few words on what you know about it>\". Always propose at least one.", output_key="generator", effort=settings.EFFORT)
VERIFIER = ag.LLMNode("verifier", "You check candidate answers to a factual question against what you know and pick the best one.", "Question: {question}\n\nAnalysis of the question:\n{analyst}\n\nCandidate answers:\n{generator}\n\nFor each candidate, say in one line which facts you know that support or contradict it. Judge by the facts, not by the order of the list. You may only choose among these candidates. End with a line exactly of the form \"Choice: <number>\". If you are unsure, choose the most likely one.", output_key="verifier", effort=settings.EFFORT)
FORMATTER = ag.LLMNode("formatter", "You rewrite a chosen answer in a short, exact form. You never change what it says.", "Chosen answer:\n{verifier}\n\nReply with one line only, exactly of the form \"Answer: <short answer>\". Keep the answer as it is written, leaving out only explanations around it, such as text in brackets.", output_key="formatter", effort=settings.EFFORT)


def candidates(output):  # The candidates of a numbered or bulleted list, without repeats, at most MAX_CANDIDATES
    found = {}
    for item in LIST_ITEM.findall(output):
        item = item.replace("**", "").strip(" `*")
        found.setdefault(canon(NOTE.split(item)[0]), item)
    return [item for key, item in found.items() if key][:MAX_CANDIDATES]


def pick_candidate(state):  # Turns the verifier's reply into the answer of the candidate it chose, without its note, or "" if it chose none of them
    choices = re.findall(r"choice\W*?:\W*?\s*(\d+)", state["verifier"], re.I)
    listed = candidates(state["generator"])
    number = int(choices[-1]) if choices else 0
    return {"verifier": NOTE.split(listed[number - 1])[0].strip(" `*") if 1 <= number <= len(listed) else ""}


STAGES = {"analyst": [ANALYST], "generator": [GENERATOR], "verifier": [VERIFIER, ag.FuncNode("pick_candidate", pick_candidate)], "formatter": [FORMATTER]}
MODULES = [
    Module("analyst", "States the type of answer and the conditions it must satisfy, without answering."),
    Module("generator", "Proposes up to five candidate answers from memory.", ("analyst",)),
    Module("verifier", "Checks the candidates against what it knows and picks one of them; it cannot add an answer.", ("analyst", "generator")),
    Module("formatter", "Rewrites the picked candidate as a short answer, without seeing the question.", ("verifier",)),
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


def valid(module, output):  # A broken reply is called again: no analysis, no list of candidates, no valid choice or no answer line
    if module == "generator":
        return bool(candidates(output))
    if module == "formatter":
        return final_answer(output) is not None
    return bool(output.strip())


def normalize(module, output):  # Keeps only what later modules need, so equal outputs compare equal and the cache can reuse the modules after them
    if module == "generator":
        listed = candidates(output)
        return "\n".join(f"{i}. {item}" for i, item in enumerate(listed, 1)) if listed else output.strip()
    if module == "formatter":
        text = final_answer(output)
        return f"Answer: {text}" if text else output.strip()
    return output.strip()


def load(split):
    with open(DATA / "simpleqa" / "simple_qa_test_set.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    queries = [Query(f"sq-{i}", r["problem"], r["answer"]) for i, r in enumerate(rows) if len(r["answer"].split()) <= MAX_ANSWER_WORDS]
    random.Random(SEED).shuffle(queries)
    return queries[:SEARCH] if split == "valid" else queries[SEARCH:]


BENCHMARK = Benchmark(
    name="simpleqa",
    description="Answers obscure factual questions from memory: the question is analysed, candidate answers are proposed, one is picked and written short.",
    modules=MODULES,
    stages=STAGES,
    splits={"valid": SEARCH, "test": USABLE - SEARCH},
    load=load,
    is_correct=is_correct,
    gold_output=lambda q: f"Answer: {q.expected}",
    normalize=normalize,
    valid=valid,
    version_extra=("pick_candidate", MAX_CANDIDATES),
)
