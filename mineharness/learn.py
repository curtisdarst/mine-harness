"""The induction loop.

Ask a model to write a rule, execute it, grade it against the oracle, keep it
only if it is sound and adds something. Repeat.

Nothing here trains weights. The model writes code, the code gets tested, and
what survives goes into a rulebook. That is worth being precise about on
camera, because "the AI learns to play Minesweeper" suggests gradient descent
and this is closer to a research assistant proposing lemmas that get checked by
a proof checker.

The curriculum is the part that makes it converge. Instead of asking for
another rule, the loop hands over positions where the oracle proved something
the current rulebook missed, with the board drawn out. A targeted failure set
beats "try again" by a wide margin.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field

from .positions import Position
from .rules import Rule, Rulebook, Verdict, evaluate
from .sandbox import extract_code

VIEW_SPEC = """You write a Python function with this signature:

    def rule(view) -> dict

`view` is a dict describing what a player can see:

    view["width"], view["height"]        board size, ints
    view["mines_remaining"]              total mines minus flags placed, int
    view["hidden"]                       [[x, y], ...] cells not yet revealed
    view["flagged"]                      [[x, y], ...] cells the player flagged
    view["revealed"]                     [{"cell": [x, y], "number": n}, ...]
    view["constraints"]                  [{"cells": [[x, y], ...], "value": k}, ...]

A constraint means exactly `k` of those hidden cells are mines. It is built
from one revealed number, with already-flagged neighbors subtracted out.

Return:

    {"safe": [[x, y], ...], "mines": [[x, y], ...]}

Only include a cell if the board PROVES it. If a cell is merely likely to be
safe, leave it out. One unprovable claim anywhere and the rule is thrown away
entirely, so returning fewer cells is always better than returning a guess.

No imports. Standard syntax only. Return empty lists when your rule does not
apply."""


@dataclass
class Iteration:
    n: int
    accepted: bool
    reason: str
    rule_name: str
    coverage: float
    novelty: float
    book_train: float
    book_test: float
    n_rules: int
    seconds: float
    code: str = ""


class OllamaProposer:
    def __init__(self, model: str, temperature: float = 0.6, num_ctx: int = 8192,
                 host: str = "http://localhost:11434/api/chat"):
        self.model = model
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.host = host

    def propose(self, prompt: str) -> str:
        from .agent import ollama_chat

        resp = ollama_chat(
            self.model,
            [
                {"role": "system", "content":
                 "You are a Minesweeper theorist. You write small, exact Python "
                 "functions that only ever claim what is provable. You reply with "
                 "one python code block and nothing else."},
                {"role": "user", "content": prompt},
            ],
            temperature=self.temperature, num_ctx=self.num_ctx, host=self.host,
        )
        return resp.get("message", {}).get("content", "")


class ScriptedProposer:
    """Replays a fixed list of candidates. Used to test the loop offline."""

    def __init__(self, candidates: list[str]):
        self.candidates = list(candidates)
        self.i = 0

    def propose(self, prompt: str) -> str:
        if self.i >= len(self.candidates):
            return "def rule(view):\n    return {'safe': [], 'mines': []}"
        code = self.candidates[self.i]
        self.i += 1
        return f"```python\n{code}\n```"


def build_curriculum(
    positions: list[Position],
    baseline: list[dict],
    n_examples: int = 3,
    rng: random.Random | None = None,
) -> str:
    """Show the model boards where the oracle knew more than the rulebook."""
    rng = rng or random.Random(0)
    gaps = []
    for pos, claim in zip(positions, baseline):
        oracle = set(pos.oracle_safe) | set(pos.oracle_mines)
        known = {tuple(c) for c in claim["safe"]} | {tuple(c) for c in claim["mines"]}
        missed = oracle - known
        if missed:
            gaps.append((pos, missed))
    if not gaps:
        return "The rulebook currently finds every cell the oracle can prove."

    rng.shuffle(gaps)
    blocks = []
    for pos, missed in gaps[:n_examples]:
        missed_safe = sorted(c for c in missed if c in set(pos.oracle_safe))
        missed_mine = sorted(c for c in missed if c in set(pos.oracle_mines))
        cons = pos.view["constraints"]
        blocks.append(
            f"{pos.board_text()}\n\n"
            f"mines remaining: {pos.view['mines_remaining']}\n"
            f"constraints: {json.dumps(cons[:14])}"
            f"{' ...' if len(cons) > 14 else ''}\n"
            f"PROVABLY SAFE and currently missed: {[list(c) for c in missed_safe]}\n"
            f"PROVABLY MINES and currently missed: {[list(c) for c in missed_mine]}"
        )
    return (
        f"{len(gaps)} of {len(positions)} positions have cells the oracle proves "
        f"and the rulebook misses. Here are some:\n\n"
        + "\n\n---\n\n".join(blocks)
    )


def build_prompt(
    book: Rulebook,
    curriculum: str,
    last_failure: str = "",
    last_code: str = "",
) -> str:
    if book.rules:
        have = "\n".join(
            f"  {r.name}: fires on {r.fire_rate:.0%} of positions, "
            f"covered {r.coverage:.0%} of provable cells when added"
            for r in book.rules
        )
        existing = (
            f"The rulebook already contains these, so a rule that restates one of "
            f"them will be rejected for adding nothing:\n{have}\n"
        )
    else:
        existing = "The rulebook is empty. Start with the simplest sound rule you can.\n"

    failure = ""
    if last_failure:
        failure = (
            f"\nYour previous attempt was rejected:\n{last_failure}\n\n"
            f"That code was:\n```python\n{last_code[:1200]}\n```\n"
            f"Fix the specific problem. Do not start over unless you must.\n"
        )

    return (
        f"{VIEW_SPEC}\n\n{existing}{failure}\n"
        f"Here is where the rulebook currently falls short:\n\n{curriculum}\n\n"
        f"Write one new `rule` function that finds cells the rulebook misses, "
        f"claiming only what is provable. Reply with a single python code block."
    )


def run_loop(
    proposer,
    train: list[Position],
    test: list[Position],
    book: Rulebook | None = None,
    iterations: int = 12,
    min_novelty: float = 0.01,
    n_examples: int = 3,
    seed: int = 0,
    verbose: bool = True,
    on_iteration=None,
) -> tuple[Rulebook, list[Iteration]]:
    book = book or Rulebook()
    rng = random.Random(seed)
    history: list[Iteration] = []
    last_failure = last_code = ""

    for n in range(1, iterations + 1):
        t0 = time.time()
        baseline = book.claims(train)
        curriculum = build_curriculum(train, baseline, n_examples, rng)
        prompt = build_prompt(book, curriculum, last_failure, last_code)

        try:
            reply = proposer.propose(prompt)
        except Exception as exc:
            reply = ""
            last_failure = f"proposer failed: {exc}"

        code = extract_code(reply) if reply else ""
        if not code or "def rule" in code is False:
            verdict = Verdict(False, "reply contained no `def rule` function")
        else:
            verdict = evaluate(code, train, baseline)

        accepted = False
        name = ""
        if verdict.sound and verdict.novelty >= min_novelty:
            # Sound on train and adding something. Confirm it holds on held-out
            # positions before it goes in the book.
            held = evaluate(code, test)
            if held.sound:
                name = f"rule_{len(book.rules) + 1}"
                book.rules.append(
                    Rule(
                        name=name, code=code, coverage=verdict.coverage,
                        novelty=verdict.novelty, fire_rate=verdict.fire_rate,
                        iteration=n,
                    )
                )
                accepted = True
                last_failure = last_code = ""
                reason = "accepted"
            else:
                reason = f"held out: {held.reason}"
                last_failure, last_code = reason, code
        elif verdict.sound:
            reason = (
                f"sound but adds nothing new "
                f"(novelty {verdict.novelty:.1%} below {min_novelty:.0%})"
            )
            last_failure, last_code = reason, code
        else:
            reason = verdict.reason
            last_failure, last_code = reason, code

        tr = book.oracle_coverage(train)["coverage"]
        te = book.oracle_coverage(test)["coverage"]
        it = Iteration(
            n=n, accepted=accepted, reason=reason, rule_name=name,
            coverage=verdict.coverage, novelty=verdict.novelty,
            book_train=tr, book_test=te, n_rules=len(book.rules),
            seconds=time.time() - t0, code=code,
        )
        history.append(it)

        if verbose:
            mark = "ACCEPT" if accepted else "reject"
            print(
                f"  {n:>2}  {mark}  train {tr:6.1%}  test {te:6.1%}  "
                f"rules {len(book.rules):>2}  {reason[:78]}"
            )
        if on_iteration:
            on_iteration(it, book)

    return book, history
