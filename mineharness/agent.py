"""Agents and the Ollama client.

The action protocol is plain JSON in the message body rather than native tool
calling. Native tool calling is not reliable on 3B and 7B models, and the point
of this project is that small models work when the harness carries the load.
Forcing a JSON contract keeps every tier comparable across every model.

Three agents ship here.

  OllamaAgent   the real thing
  SolverAgent   plays with the solver only, no model. This is the ceiling.
  RandomAgent   picks a legal hidden cell at random. This is the floor.

Always run the two baselines first. They cost nothing and they tell you whether
a model result is worth reporting.
"""

from __future__ import annotations

import json
import random
import re
import urllib.error
import urllib.request

from .engine import Board
from .solver import solve
from .tools import TOOL_SPECS, objective_list, tools_for_tier

OLLAMA_URL = "http://localhost:11434/api/chat"

SYSTEM_PROMPT = """You are playing Minesweeper. You control the game by emitting one JSON object per message and nothing else.

To use a tool:
{"tool": "<name>", "args": {...}}

To make a move:
{"action": "reveal", "x": <int>, "y": <int>, "reason": "<short>"}
{"action": "flag", "x": <int>, "y": <int>, "reason": "<short>"}

Coordinates are x = column, y = row, both zero indexed from the top left.

The key matters. Tool names go under "tool". Only "reveal" and "flag" go under
"action". Never put a tool name under "action".

Emit raw JSON. No markdown fences, no prose before or after.
You may call tools up to {max_tools} times, then you must make a move."""


class ProtocolError(Exception):
    pass


# ------------------------------------------------------------------- client


def ollama_chat(
    model: str,
    messages: list[dict],
    temperature: float = 0.0,
    num_ctx: int = 8192,
    timeout: int = 180,
    host: str = OLLAMA_URL,
) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature, "num_ctx": num_ctx},
    }
    req = urllib.request.Request(
        host,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.URLError as exc:
        raise ProtocolError(
            f"cannot reach Ollama at {host}. Is 'ollama serve' running? ({exc})"
        ) from exc


def parse_json_object(text: str) -> dict:
    """Pull the first JSON object out of a model reply.

    Small models wrap JSON in fences, add prose, or emit trailing commentary.
    Repairing that here is part of the harness, not cheating. A parse failure
    would otherwise be scored as a reasoning failure, which it is not.
    """
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    depth = 0
    start = None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    start = None
    raise ProtocolError(f"no JSON object found in reply: {text[:200]!r}")


def normalize_intent(obj: dict, tier: int) -> dict:
    """Repair predictable key mix-ups before dispatch.

    Small models routinely put a tool name under "action", or a move under
    "tool", or bury coordinates inside "args". None of that is a reasoning
    mistake, and scoring it as one would attribute a formatting slip to the
    model's Minesweeper ability. Repair it here, the same as the JSON fence
    stripping in parse_json_object.
    """
    if not isinstance(obj, dict):
        return obj

    # Some models use "name" or "function" instead of either key.
    for alias in ("name", "function", "tool_name"):
        if alias in obj and "tool" not in obj and "action" not in obj:
            obj = {**obj, "tool": obj[alias]}
            break

    known_tools = set(TOOL_SPECS)
    moves = {"reveal", "flag", "open", "click", "unflag"}

    verb = obj.get("action")
    if isinstance(verb, str):
        if verb in known_tools:
            # A tool name filed under "action". Its arguments are often at the
            # top level rather than inside "args", so hoist whatever the tool
            # actually declares instead of discarding it.
            args = dict(obj.get("args") or {})
            for param in TOOL_SPECS[verb]["args"]:
                if param not in args and param in obj:
                    args[param] = obj[param]
            return {"tool": verb, "args": args}
        if verb in ("open", "click"):
            obj = {**obj, "action": "reveal"}

    tool = obj.get("tool")
    if isinstance(tool, str) and tool in known_tools:
        # Same hoist for a correctly-keyed tool call with loose arguments.
        args = dict(obj.get("args") or {})
        for param in TOOL_SPECS[tool]["args"]:
            if param not in args and param in obj:
                args[param] = obj[param]
        return {"tool": tool, "args": args}

    if isinstance(tool, str) and tool in moves:
        # A move filed under "tool".
        args = obj.get("args") or {}
        merged = {"action": "reveal" if tool in ("open", "click") else tool}
        for k in ("x", "y", "reason"):
            if k in obj:
                merged[k] = obj[k]
            elif k in args:
                merged[k] = args[k]
        return merged

    # Coordinates nested under args on a move.
    if obj.get("action") in moves and "x" not in obj:
        args = obj.get("args") or {}
        if "x" in args and "y" in args:
            obj = {**obj, "x": args["x"], "y": args["y"]}
        elif isinstance(obj.get("cell"), (list, tuple)) and len(obj["cell"]) == 2:
            obj = {**obj, "x": obj["cell"][0], "y": obj["cell"][1]}

    return obj


# ------------------------------------------------------------------- agents


class SolverAgent:
    """No model. Proven move if one exists, lowest risk guess otherwise."""

    name = "solver-baseline"

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def act(self, board: Board, tier: int, feedback: str = "") -> tuple[dict, int, dict]:
        sol = solve(board, want_probabilities=True)
        if sol.safe:
            c = sol.safe[0]
            return (
                {"action": "reveal", "x": c[0], "y": c[1], "reason": "proven safe"},
                0,
                {},
            )
        if sol.mines:
            c = sol.mines[0]
            return (
                {"action": "flag", "x": c[0], "y": c[1], "reason": "proven mine"},
                0,
                {},
            )
        c = sol.best_guess or self.rng.choice(board.hidden_cells())
        return (
            {
                "action": "reveal",
                "x": c[0],
                "y": c[1],
                "reason": f"guess, risk {sol.best_guess_risk}",
            },
            0,
            {},
        )


class RandomAgent:
    name = "random-baseline"

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def act(self, board: Board, tier: int, feedback: str = "") -> tuple[dict, int, dict]:
        c = self.rng.choice(board.hidden_cells())
        return (
            {"action": "reveal", "x": c[0], "y": c[1], "reason": "random"},
            0,
            {},
        )


class OllamaAgent:
    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        max_tool_calls: int = 3,
        num_ctx: int = 8192,
        host: str = OLLAMA_URL,
        emit=None,
        tool_order: str = "default",
        tool_order_seed: int = 0,
    ):
        self.tool_order = tool_order
        self.tool_order_seed = tool_order_seed
        self.emit = emit
        self.model = model
        self.name = model
        self.temperature = temperature
        self.max_tool_calls = max_tool_calls
        self.num_ctx = num_ctx
        self.host = host

    def _system(self, tier: int) -> str:
        specs = tools_for_tier(tier, self.tool_order, self.tool_order_seed)
        base = SYSTEM_PROMPT.replace("{max_tools}", str(self.max_tool_calls))
        if not specs:
            return base + "\n\nNo tools are available. Make a move immediately."
        lines = ["\n\nTools available:"]
        for name, spec in specs.items():
            args = ", ".join(f"{k}: {v}" for k, v in spec["args"].items()) or "none"
            lines.append(f"- {name}(args: {args}) {spec['doc']}")
        return base + "\n".join(lines)

    def act(
        self, board: Board, tier: int, feedback: str = ""
    ) -> tuple[dict, int, dict]:
        """Returns the chosen action, tool calls used, and token usage.

        `feedback` carries the reason a previous attempt this turn was
        rejected. Without it the conversation restarts clean every move, and a
        model at temperature 0 re-derives the identical refused action forever.
        """
        from .tools import dispatch

        user = f"Board:\n{board.to_text()}\n"
        if tier >= 3:
            user += f"\nObjective:\n{objective_list(board)}\n"
        if feedback:
            user += (
                f"\nYour previous attempt this turn was REJECTED: {feedback}\n"
                f"Pick a different cell. Do not repeat that move.\n"
            )
        user += "\nEmit your JSON now."

        # A refused move at temperature 0 will be regenerated verbatim, so a
        # retry needs some spread to escape the loop.
        temperature = self.temperature
        if feedback:
            temperature = max(self.temperature, 0.0) + 0.5

        messages = [
            {"role": "system", "content": self._system(tier)},
            {"role": "user", "content": user},
        ]
        usage = {"prompt": 0, "completion": 0, "tools": []}
        tool_calls = 0

        for _ in range(self.max_tool_calls + 2):
            resp = ollama_chat(
                self.model,
                messages,
                temperature=temperature,
                num_ctx=self.num_ctx,
                host=self.host,
            )
            usage["prompt"] += resp.get("prompt_eval_count", 0)
            usage["completion"] += resp.get("eval_count", 0)
            content = resp.get("message", {}).get("content", "")
            messages.append({"role": "assistant", "content": content})
            if self.emit:
                self.emit("think", content)

            try:
                obj = parse_json_object(content)
            except ProtocolError as exc:
                messages.append(
                    {
                        "role": "user",
                        "content": f"{exc}. Emit one raw JSON object only.",
                    }
                )
                continue

            obj = normalize_intent(obj, tier)

            if "action" in obj:
                return obj, tool_calls, usage

            if "tool" in obj:
                if tool_calls >= self.max_tool_calls:
                    messages.append(
                        {
                            "role": "user",
                            "content": "Tool budget spent. Emit an action object now.",
                        }
                    )
                    continue
                tool_calls += 1
                usage["tools"].append(str(obj["tool"]))
                result = dispatch(board, obj["tool"], obj.get("args", {}) or {}, tier)
                if self.emit:
                    self.emit(
                        "tool",
                        f"{obj['tool']}({json.dumps(obj.get('args', {}) or {})})",
                        {"result": json.dumps(result)[:400]},
                    )
                messages.append(
                    {
                        "role": "user",
                        "content": f"Tool result:\n{json.dumps(result)}\n\nEmit your next JSON.",
                    }
                )
                continue

            messages.append(
                {
                    "role": "user",
                    "content": "That object had no 'action' or 'tool' key. Try again.",
                }
            )

        return {"error": "no valid action produced"}, tool_calls, usage


def build_agent(spec: str, seed: int | None = None, **kwargs):
    if spec == "solver":
        return SolverAgent(seed)
    if spec == "random":
        return RandomAgent(seed)
    return OllamaAgent(spec, **kwargs)
