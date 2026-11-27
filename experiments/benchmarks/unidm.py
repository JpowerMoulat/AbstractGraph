"""What the two UniDM benchmarks share: the prompt that turns a claim into a cloze question, the answer step and the scoring.

UniDM (Qian et al., MLSys 2024) has no public code, and SCOPE's version of it (src/workflows/UniDM) is missing from SCOPE's repository. The module names and the scoring come from SCOPE: its result files name the modules, and src/benchmarks/unidm/unidm_benchmark.py holds the scoring. The prompt wording follows the templates in section 4 of the UniDM paper: p_dp for context parsing, p_cq for the cloze question and p_as for the answer. The prompt and reply sizes are calibrated on real GPT 6.1 Sol calls against the per-module token counts SCOPE recorded for GPT-5.2, so costs are roughly comparable."""
import re

import abstract_graph as ag
import settings
from benchmarks.core import DATA

FM = DATA / "fm"  # the FM data-wrangling benchmarks (Narayan et al., VLDB 2023), which UniDM and SCOPE use; python experiments/fetch_data.py fm

# p_cq: write the claim as a cloze question from one short task-specific demonstration, as in the paper's Figure 2 and section 4.4. SCOPE's cache puts this module's input at about 250 tokens including the parsed context, which leaves room for one demonstration and no system prompt; the paper's p_cq has none either
CLOZE_IMPUTATION = "Claim: The task is [data imputation]. The context is [Florence is a city of Italy in the Central European Time timezone.]. The target query is [city: Copenhagen, country: Denmark, timezone: ?].\nCloze question: The task is to impute the missing value. Florence is a city of Italy in the Central European Time timezone. Copenhagen is a city of Denmark in the timezone __.\n\n"
CLOZE_TRANSFORMATION = "Claim: The task is [data transformation]. The context is [Each Roman numeral becomes the number it stands for. The examples are: I becomes 1; IV becomes 4.]. The target query is [III].\nCloze question: The roman numeral III can be transformed to normal number __.\n\n"
CLOZE_CLAIM = "Claim: The task is [{task}]. The context is [{cloze_context}]. The target query is [{target}].\nCloze question:"

# p_as: the cloze question is the target prompt; the system prompt only asks for a bare answer, which the paper's completion model gave without being told
ANSWER_SYSTEM = "Fill in the blank __. Reply with the missing value only."


def cloze_node(demonstration):  # The prompt_engineering module of both benchmarks, with the task's own demonstration
    return ag.LLMNode("prompt_engineering", None, "Write the claim as a cloze question.\n\n" + demonstration + CLOZE_CLAIM, output_key="prompt_engineering", effort=settings.EFFORT)


def answer_node(name, prompt="{prompt_engineering}"):  # The last module: answers the cloze question
    return ag.LLMNode(name, ANSWER_SYSTEM, prompt, output_key=name, effort=settings.EFFORT)


def label_match(prediction, label):  # SCOPE's _label_boundary_match: the gold value appears in the reply as a whole token, ignoring case
    label, prediction = str(label).strip(), str(prediction or "")
    if not label or not prediction.strip():
        return False
    if prediction.strip().lower() == label.lower():
        return True
    return bool(re.search(rf"(?<![0-9A-Za-z]){re.escape(label)}(?![0-9A-Za-z])", prediction.replace("[EOF]", " "), re.I))


def is_correct(query, output):
    return label_match(output, query.expected)


def normalize(module, output):  # Trims whitespace, so replies that differ only in it compare equal
    return output.strip()


def valid(module, output):  # An empty reply is broken, and is called again
    return bool(output.strip())
