"""Sandbox for model-written code.

The loop asks a model to write Python and then runs it. That is a real
execution boundary, not a formality, so candidate code runs in a separate
interpreter with no imports, a restricted builtins table, a wall-clock timeout,
and CPU and address-space limits where the platform provides them.

One subprocess per candidate, not per position. The driver loops over the whole
bank inside the sandbox and returns aggregate claims, which keeps a few thousand
positions to well under a second instead of a few thousand process spawns.

Note for Windows: `resource` is POSIX only, so on Windows the CPU and memory
caps are unavailable and the timeout is the only backstop. That is usually
enough for a rule function, but it is a weaker guarantee and worth knowing.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from dataclasses import dataclass

DRIVER = r'''
import json, sys

try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_LIMIT, CPU_LIMIT))
    resource.setrlimit(resource.RLIMIT_AS, (MEM_LIMIT, MEM_LIMIT))
except Exception:
    pass

payload = json.loads(sys.stdin.read())
code = payload["code"]
positions = payload["positions"]

SAFE = {
    "len": len, "range": range, "enumerate": enumerate, "sorted": sorted,
    "set": set, "list": list, "dict": dict, "tuple": tuple, "frozenset": frozenset,
    "min": min, "max": max, "sum": sum, "abs": abs, "round": round,
    "any": any, "all": all, "zip": zip, "map": map, "filter": filter,
    "int": int, "float": float, "bool": bool, "str": str,
    "reversed": reversed, "isinstance": isinstance, "type": type,
    "Exception": Exception, "ValueError": ValueError, "KeyError": KeyError,
    "IndexError": IndexError, "TypeError": TypeError, "ZeroDivisionError": ZeroDivisionError,
    "True": True, "False": False, "None": None,
}

# No __import__, no open, no eval, no exec, no getattr.
env = {"__builtins__": SAFE}

try:
    exec(compile(code, "<rule>", "exec"), env)
except Exception as exc:
    print(json.dumps({"ok": False, "error": "compile: %s: %s" % (type(exc).__name__, exc)}))
    sys.exit(0)

fn = env.get("rule")
if not callable(fn):
    print(json.dumps({"ok": False, "error": "no callable named 'rule' was defined"}))
    sys.exit(0)

results = []
errors = 0
first_error = ""
for view in positions:
    try:
        r = fn(view) or {}
        safe = [[int(c[0]), int(c[1])] for c in (r.get("safe") or [])]
        mines = [[int(c[0]), int(c[1])] for c in (r.get("mines") or [])]
    except Exception as exc:
        errors += 1
        if not first_error:
            first_error = "%s: %s" % (type(exc).__name__, exc)
        safe, mines = [], []
    results.append({"safe": safe, "mines": mines})

print(json.dumps({
    "ok": True, "results": results,
    "errors": errors, "first_error": first_error,
}))
'''


@dataclass
class SandboxResult:
    ok: bool
    results: list[dict]
    errors: int
    first_error: str
    fatal: str = ""


def run_rule(
    code: str,
    views: list[dict],
    timeout: float = 25.0,
    cpu_seconds: int = 20,
    mem_bytes: int = 512 * 1024 * 1024,
) -> SandboxResult:
    banned = ("import ", "__import__", "open(", "eval(", "exec(", "__builtins__",
              "globals(", "locals(", "getattr(", "setattr(", "compile(")
    lowered = code.lower()
    for token in banned:
        if token in lowered:
            return SandboxResult(
                False, [], 0, "", f"rejected before execution: code contains '{token.strip()}'"
            )

    driver = (
        DRIVER.replace("CPU_LIMIT", str(cpu_seconds)).replace("MEM_LIMIT", str(mem_bytes))
    )
    payload = json.dumps({"code": code, "positions": views})

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", driver],
            input=payload, capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return SandboxResult(False, [], 0, "", f"timed out after {timeout}s")

    if proc.returncode != 0:
        return SandboxResult(
            False, [], 0, "", f"exited {proc.returncode}: {proc.stderr.strip()[:300]}"
        )

    try:
        data = json.loads(proc.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return SandboxResult(False, [], 0, "", f"unreadable output: {proc.stdout[:200]}")

    if not data.get("ok"):
        return SandboxResult(False, [], 0, "", data.get("error", "unknown failure"))

    return SandboxResult(
        True, data["results"], data.get("errors", 0), data.get("first_error", "")
    )


def extract_code(text: str) -> str:
    """Pull a python block out of a model reply."""
    if "```" in text:
        parts = text.split("```")
        for i in range(1, len(parts), 2):
            block = parts[i]
            if block.startswith("python"):
                block = block[len("python"):]
            if "def rule" in block:
                return textwrap.dedent(block).strip()
    return textwrap.dedent(text).strip()
