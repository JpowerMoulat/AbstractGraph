from __future__ import annotations
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Set
from dotenv import find_dotenv, load_dotenv
from openai import BadRequestError, OpenAI
import run_log # Every LLM.call is logged to the open run, if any; see run_log.py

State = Dict[str, Any] # Every node reads a shared `State` dict and returns a *partial* dict that gets merged into it. 

END = "__end__" # Sentinel meaning "stop here". Used as an edge target.

# ---------------------------------------------------------------------------
# Client and LLM
# ---------------------------------------------------------------------------

_client = None # Define OpenAI client variable

def _get_client(): # Single shared OpenAI client for this process. NOTE: Hardcoded OpenAI
    global _client # Update global level variable 
    if _client is None:
        load_dotenv(find_dotenv(usecwd=True)) # searches cwd upwards; without usecwd it would search from this file's folder instead
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError( "OPENAI_API_KEY is not set — put it in a .env file in your pipeline's directory" )
        _client = OpenAI(max_retries=5) 
    return _client

_anthropic_client = None # Define Anthropic client variable

def _get_anthropic_client(): # Single shared Anthropic client for this process. Imported here so OpenAI-only use does not need the package
    global _anthropic_client
    if _anthropic_client is None:
        import anthropic
        load_dotenv(find_dotenv(usecwd=True))
        _anthropic_client = anthropic.Anthropic(max_retries=5)
    return _anthropic_client

QWEN_BASE_URL = "https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1" # Alibaba's OpenAI-compatible endpoint in Singapore; set DASHSCOPE_BASE_URL in .env for another region
_qwen_client = None # Define Qwen client variable

def _get_qwen_client(): # Single shared client for Qwen models: the OpenAI SDK pointed at Alibaba's endpoint, with its own key
    global _qwen_client
    if _qwen_client is None:
        load_dotenv(find_dotenv(usecwd=True))
        if not os.getenv("DASHSCOPE_API_KEY"):
            raise RuntimeError("DASHSCOPE_API_KEY is not set — put it in a .env file in your pipeline's directory")
        _qwen_client = OpenAI(api_key=os.getenv("DASHSCOPE_API_KEY"), base_url=os.getenv("DASHSCOPE_BASE_URL") or QWEN_BASE_URL, max_retries=5)
    return _qwen_client

@dataclass
class RunContext: # Contains per-run settings that don't belong on individual nodes. Currently carries model assignments. This allows multiple threaded runs to run simultanously.
    assignment: Dict[str, str] = field(default_factory=dict)
    tags: Dict[str, Any] = field(default_factory=dict) # Added to the run log entry of every call in this run, such as the query id

@dataclass
class Usage: # What one call consumed. Kept per node so cost can be attributed
    model: str
    input_tokens: int = 0
    output_tokens: int = 0

@dataclass
class LLMResponse: # A call's answer plus what it cost to get it.
    text: str
    usage: Usage
    stop_reason: str | None = None # Why the model stopped, e.g. "stop" or "end_turn"; "length" or "max_tokens" means the reply was cut off
    details: Dict[str, int] = field(default_factory=dict) # Extra token counts the vendor reports, such as reasoning or cached input tokens


OPENAI_REASONING_PREFIXES = ("gpt-5", "gpt-6", "o1", "o3", "o4") # Other OpenAI models reject `reasoning_effort`
EFFORT_OVERRIDES: Dict[str, str] = {} # A model name -> the effort it always runs with, whatever the caller asks for; "none" turns thinking off for Qwen. Filled from Model.effort by the experiments' settings
DASHSCOPE_PREFIXES = ("qwen", "deepseek") # Models served through Alibaba's DashScope (Model Studio), which hosts DeepSeek as well as Qwen; they go to the Qwen client, with DASHSCOPE_API_KEY

class LLM:
    """A model client bound to one model name.

    `temperature` is sent only when it is not None: the reasoning models (the
    o-series, gpt-5) reject the parameter outright, while gpt-4o accepts it
    """

    def __init__(self, model_name: str, temperature: float | None = None, effort: str | None = None): # `effort` is only sent to models that reason (Claude, OpenAI's o-series and gpt-5 family); Qwen only switches thinking on for it, as qwen3.7 takes no effort level; None uses the model's default
        self.model_name = model_name
        self.temperature = temperature
        self.effort = EFFORT_OVERRIDES.get(model_name, effort)

    def call(self, user_prompt: str, sys_prompt: str | None = None, tags: Dict[str, Any] | None = None) -> LLMResponse: # `tags`, such as the node and query, go into the run log with the call
        started = time.perf_counter()
        try:
            response = self._dispatch(user_prompt, sys_prompt)
        except Exception as error: # A failed call is logged too, then raised as before
            run_log.llm_call(self.model_name, latency_s=time.perf_counter() - started, tags=tags, error=error, effort=self.effort, system_prompt=sys_prompt, prompt=user_prompt)
            raise
        run_log.llm_call(self.model_name, input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens, latency_s=time.perf_counter() - started, tags=tags, stop_reason=response.stop_reason, details=response.details, effort=self.effort, system_prompt=sys_prompt, prompt=user_prompt, response=response.text)
        return response

    def _dispatch(self, user_prompt: str, sys_prompt: str | None) -> LLMResponse:

        if os.getenv("MSP_DRY_RUN"): # Dry runs allow us to iterate on graph structure without spending anything.
            last_line = (user_prompt.splitlines() or [""])[-1][:60]
            return LLMResponse(
                text=f"[{self.model_name} output for: {last_line}]",
                usage=Usage(self.model_name),
            )

        if self.model_name.startswith("claude-"):
            return self._call_anthropic(user_prompt, sys_prompt)
        if self.model_name.startswith(DASHSCOPE_PREFIXES): # any other name goes to OpenAI, so a new DashScope model family must be added here
            return self._call_qwen(user_prompt, sys_prompt)

        messages: List[Dict[str, str]] = []
        if sys_prompt:
            messages.append({"role": "system", "content": sys_prompt})
        messages.append({"role": "user", "content": user_prompt})

        kwargs: Dict[str, Any] = {"model": self.model_name, "messages": messages}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.effort is not None and self.model_name.startswith(OPENAI_REASONING_PREFIXES):
            kwargs["reasoning_effort"] = self.effort

        response = _get_client().chat.completions.create(**kwargs)

        used = response.usage
        details = {
            "reasoning_tokens": getattr(getattr(used, "completion_tokens_details", None), "reasoning_tokens", None), # included in output_tokens
            "cached_input_tokens": getattr(getattr(used, "prompt_tokens_details", None), "cached_tokens", None), # included in input_tokens
        }
        return LLMResponse(
            text=response.choices[0].message.content or "",
            usage=Usage(
                model=self.model_name,
                input_tokens=used.prompt_tokens if used else 0,
                output_tokens=used.completion_tokens if used else 0,
            ),
            stop_reason=response.choices[0].finish_reason,
            details={k: v for k, v in details.items() if v is not None},
        )

    def _call_anthropic(self, user_prompt: str, sys_prompt: str | None) -> LLMResponse: # Claude rejects non-default temperatures, so `temperature` is not sent. A refusal comes back as empty text
        kwargs: Dict[str, Any] = {"system": sys_prompt} if sys_prompt else {}
        if self.effort is not None:
            kwargs["output_config"] = {"effort": self.effort}
        response = _get_anthropic_client().messages.create(
            model=self.model_name,
            max_tokens=16000,
            messages=[{"role": "user", "content": user_prompt}],
            **kwargs,
        )
        details = {
            "cache_read_input_tokens": getattr(response.usage, "cache_read_input_tokens", None), # billed apart from input_tokens
            "cache_creation_input_tokens": getattr(response.usage, "cache_creation_input_tokens", None),
        }
        return LLMResponse(
            text="".join(block.text for block in response.content if block.type == "text"),
            usage=Usage(self.model_name, response.usage.input_tokens, response.usage.output_tokens),
            stop_reason=response.stop_reason,
            details={k: v for k, v in details.items() if v is not None},
        )

    def _call_qwen(self, user_prompt: str, sys_prompt: str | None) -> LLMResponse: # Qwen through the Responses API, as Alibaba documents it; the system prompt goes in `instructions`, and thinking is on whenever an effort is set
        kwargs: Dict[str, Any] = {"instructions": sys_prompt} if sys_prompt else {}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.effort is not None:
            kwargs["extra_body"] = {"enable_thinking": self.effort != "none"} # not a standard OpenAI parameter, so the SDK sends it through extra_body
        try:
            response = _get_qwen_client().responses.create(model=self.model_name, input=user_prompt, **kwargs)
        except BadRequestError as error:
            if "DataInspectionFailed" not in str(error) and "data_inspection_failed" not in str(error):
                raise
            # Alibaba's content filter rejected the prompt or the reply; like Claude's refusals, this comes back as an empty reply, so one query fails instead of the whole run. The error carries no token counts, so the call is recorded as free
            return LLMResponse(text="", usage=Usage(self.model_name), stop_reason="content_filter")
        used = response.usage
        details = {
            "reasoning_tokens": getattr(getattr(used, "output_tokens_details", None), "reasoning_tokens", None), # included in output_tokens
            "cached_input_tokens": getattr(getattr(used, "input_tokens_details", None), "cached_tokens", None), # included in input_tokens
        }
        return LLMResponse(
            text=response.output_text or "",
            usage=Usage(self.model_name, used.input_tokens if used else 0, used.output_tokens if used else 0),
            stop_reason=getattr(getattr(response, "incomplete_details", None), "reason", None) or response.status, # "completed", or why it is incomplete, such as "max_output_tokens"
            details={k: v for k, v in details.items() if v is not None},
        )

# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

class Node: # Base node abstract class. A node maps a State to a partial State update
    def __init__(self, name: str):
        self.name = name
    def run(self, state: State, ctx: "RunContext | None" = None) -> State:
        raise NotImplementedError
    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r})"


class LLMNode(Node): # A node defined by a system prompt and a user prompt. Calls a model and stores the answer.

    """ Note: `user_prompt` is a template whose {slot} placeholders are filled from the state on each run; write literal braces as {{ and }}. `output_key` is the slot the answer is written to, "text" by default. Override `output_key` when a node's answer should be kept alongside the text rather than replace it. """

    def __init__(
        self,
        name: str,
        sys_prompt: str,
        user_prompt: str,
        model: str | None = None,
        output_key: str = "text",
        temperature: float | None = None,
        effort: str | None = None,
    ):
        super().__init__(name)
        self.sys_prompt = sys_prompt
        self.user_prompt = user_prompt
        self.model = model  # model name (str); a default, overridable per-run via RunContext
        self.output_key = output_key
        self.effort = effort
        self.temperature = temperature

    def run(self, state: State, ctx: "RunContext | None" = None) -> State:
        # A per-call assignment (see RunContext) always wins over the node's own .model default.
        model = (ctx.assignment.get(self.name) if ctx else None) or self.model
        if model is None:
            raise ValueError(f"Node '{self.name}' has no model assigned")
        user_prompt = self.user_prompt.format_map(state)  # a placeholder naming a missing slot raises KeyError
        response = LLM(model, self.temperature, self.effort).call(user_prompt, self.sys_prompt, tags={"node": self.name, **(ctx.tags if ctx else {})})
        # The usage rides along in the update so the graph can collect it; the prompt is kept so each module's input stays inspectable.
        return {self.output_key: response.text, "usage": response.usage, "prompt": user_prompt}


class FuncNode(Node): # Functionally declared nodes executing some logic

    def __init__(self, name: str, fn: Callable[[State], State | None]):
        super().__init__(name)
        self.fn = fn

    def run(self, state: State, ctx: "RunContext | None" = None) -> State:
        return self.fn(state) or {}


def _declared_targets(path_map: Dict[str, str] | None) -> List[str]: # The node names a conditional edge promised it might go to
    return [] if path_map is None else list(path_map.values())  # labels -> nodes, so the nodes are the values


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
class Graph:
    #Nodes plus the edges between them. A node may have one or the other, not both. A node with no outgoing edge terminates the run (implicit END)

    def __init__(self):
        self.nodes: Dict[str, Node] = {}
        self.edges: Dict[str, str] = {}                       # src -> dst
        self.conditional: Dict[str, tuple] = {}               # src -> (router, path_map|None)
        self.entry: str | None = None

    # -- construction --
    def add_node(self, node: Node) -> "Graph":
        if node.name in self.nodes:
            raise ValueError(f"Duplicate node name: '{node.name}'")
        if node.name == END:
            raise ValueError(f"'{END}' is reserved")
        self.nodes[node.name] = node
        return self  # returned so calls can be chained

    def add_edge(self, src: str, dst: str) -> "Graph":
        if src in self.conditional:
            raise ValueError(f"Node '{src}' already has conditional edges")
        if src in self.edges:
            raise ValueError(f"Node '{src}' already has an outgoing edge")
        self.edges[src] = dst
        return self

    def add_conditional_edges(
        self,
        src: str,
        router: Callable[[State], str],
        path_map: Dict[str, str] | List[str] | Set[str] | None = None,
    ) -> "Graph":
        if src in self.edges:
            raise ValueError(f"Node '{src}' already has a plain edge")
        if src in self.conditional:
            raise ValueError(f"Node '{src}' already has conditional edges")
        if path_map is not None and not isinstance(path_map, dict):
            path_map = {name: name for name in path_map}  # bare list/set: labels == targets
        self.conditional[src] = (router, path_map)
        return self

    def set_entry(self, name: str) -> "Graph":
        self.entry = name
        return self

    # -- checks --
    def _resolve(self, target: str, src: str) -> None:
        if target != END and target not in self.nodes:
            raise ValueError(f"Edge from '{src}' points at unknown node '{target}'")

    def validate(self) -> None:
        #Catch typos and dangling edges before anything is executed
        if self.entry is None:
            raise ValueError("No entry point set (use set_entry)")
        if self.entry not in self.nodes:
            raise ValueError(f"Entry point '{self.entry}' is not a node")
        for src, dst in self.edges.items():
            if src not in self.nodes:
                raise ValueError(f"Edge declared from unknown node '{src}'")
            self._resolve(dst, src)
        for src, (_, path_map) in self.conditional.items():
            if src not in self.nodes:
                raise ValueError(f"Conditional edges declared from unknown node '{src}'")
            for target in _declared_targets(path_map):
                self._resolve(target, src)
        # Targets of a router without a path_map can only be checked at runtime.

    # -- traversal --
    def _next(self, current: str, state: State) -> str:
        if current in self.edges:
            return self.edges[current]
        if current in self.conditional:
            router, path_map = self.conditional[current]
            choice = router(state)
            if path_map is not None:
                if choice not in path_map:
                    raise ValueError(
                        f"Router of '{current}' returned '{choice}', "
                        f"which is not in its path_map {sorted(path_map)}"
                    )
                choice = path_map[choice]
            self._resolve(choice, current)
            return choice
        return END  # no outgoing edge -> terminal node

    def run(
        self,
        user_input: str | State,
        assignment: Dict[str, str] | None = None, # Which model to use?
        max_steps: int = 50,
    ) -> State:
        self.validate()
        state: State = {"text": user_input} if isinstance(user_input, str) else dict(user_input)
        state.setdefault("outputs", {})  # every node's update, keyed by node name
        state.setdefault("usages", [])   # one Usage per LLM call, in call order
        ctx = RunContext(assignment=assignment or {})

        path: List[str] = []
        current = self.entry
        while current != END:
            if len(path) >= max_steps:
                raise RuntimeError(
                    f"Exceeded max_steps={max_steps}; likely a cycle. Path: {' -> '.join(path)}"
                )
            node = self.nodes[current]
            path.append(current)
            update = node.run(state, ctx)
            if not isinstance(update, dict):
                raise TypeError(f"Node '{current}' returned {type(update).__name__}, expected dict")
            state["outputs"][current] = update
            if "usage" in update:
                # Appended rather than read back off `outputs` later, so that a
                # node visited twice (a retry loop) is counted twice.
                state["usages"].append(update["usage"])
            state.update(update)
            current = self._next(current, state)

        state["path"] = path
        return state


# ---------------------------------------------------------------------------
# Models and cost
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Model: # A model available for assignment. Prices are USD per 1M tokens
    name: str
    vendor: str
    price_in: float
    price_out: float
    effort: str | None = None # Runs with this effort instead of the one a node asks for; None leaves it to the caller

def cost_usd(usages: List[Usage], pool: Dict[str, Model]) -> float: #Total dollar cost of a list of Usage records, at `pool`'s prices.
    total = 0.0
    for u in usages:
        model = pool.get(u.model)
        if model is None:
            raise KeyError(f"Unknown model '{u.model}' — not in the pool, can't price it")
        total += u.input_tokens / 1_000_000 * model.price_in
        total += u.output_tokens / 1_000_000 * model.price_out
    return total