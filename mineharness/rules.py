"""Rules, the gate, and the rulebook.

Grading happens against the oracle, not against the mine layout. A candidate
that calls a cell safe when nothing on the board proved it has guessed, and it
will be right most of the time because most cells are not mines. Grading
against the layout promotes that guess as a rule, the rulebook fills with
things that are usually true, and the whole exercise quietly becomes worthless.
So the test is containment:

    claimed_safe  must be a subset of oracle_safe
    claimed_mines must be a subset of oracle_mines

One violation anywhere in the bank and the rule is rejected. There is no
partial credit, because a rule that is unsound once is unsound.

A second layer checks claims against the real mine layout as well. That should
never fire if the oracle is correct, and if it ever does it means the solver is
wrong, not the rule.

Past soundness, two numbers decide promotion.

  coverage   share of oracle-determined cells the rule finds
  novelty    share of the cells it finds that the current rulebook misses

Novelty is what stops the tenth iteration from resubmitting the trivial rule
with the variables renamed. It looks like progress and adds nothing.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field

from .positions import Position
from .sandbox import run_rule

Cell = tuple[int, int]


@dataclass
class Verdict:
    sound: bool
    reason: str = ""
    coverage: float = 0.0
    novelty: float = 0.0
    fire_rate: float = 0.0
    cells_found: int = 0
    new_cells: int = 0
    oracle_cells: int = 0
    runtime_errors: int = 0
    first_error: str = ""
    violations: list[str] = field(default_factory=list)


@dataclass
class Rule:
    name: str
    code: str
    coverage: float = 0.0
    novelty: float = 0.0
    fire_rate: float = 0.0
    iteration: int = 0
    note: str = ""
    created: float = field(default_factory=time.time)


def evaluate(
    code: str,
    positions: list[Position],
    baseline: list[dict] | None = None,
    timeout: float = 30.0,
) -> Verdict:
    """Grade a candidate. baseline is the current rulebook's claims per position."""
    res = run_rule(code, [p.view for p in positions], timeout=timeout)
    if not res.ok:
        return Verdict(False, res.fatal)

    violations: list[str] = []
    found = new = oracle_total = fired = 0

    for i, (pos, claim) in enumerate(zip(positions, res.results)):
        o_safe = set(pos.oracle_safe)
        o_mines = set(pos.oracle_mines)
        true_mines = set(pos.true_mines)
        c_safe = {tuple(c) for c in claim["safe"]}
        c_mines = {tuple(c) for c in claim["mines"]}

        # Layer one, the real question: was every claim provable?
        for cell in c_safe - o_safe:
            violations.append(
                f"position {i}: claimed {cell} safe, but nothing on the board proved it"
            )
        for cell in c_mines - o_mines:
            violations.append(
                f"position {i}: claimed {cell} a mine, but nothing on the board proved it"
            )

        # Layer two: this should be unreachable. If it fires, the solver is wrong.
        for cell in c_safe & true_mines:
            violations.append(f"position {i}: claimed {cell} safe and it IS a mine")
        for cell in c_mines - true_mines:
            if cell in o_mines:
                violations.append(
                    f"position {i}: oracle and layout disagree at {cell}, solver bug"
                )

        if violations:
            return Verdict(
                False,
                f"unsound, {len(violations)} violation(s), first: {violations[0]}",
                runtime_errors=res.errors, first_error=res.first_error,
                violations=violations[:5],
            )

        oracle_total += len(o_safe) + len(o_mines)
        hit = (c_safe & o_safe) | (c_mines & o_mines)
        found += len(hit)
        if c_safe or c_mines:
            fired += 1

        if baseline is not None:
            b = baseline[i]
            known = {tuple(c) for c in b["safe"]} | {tuple(c) for c in b["mines"]}
            new += len(hit - known)

    n = max(1, len(positions))
    return Verdict(
        sound=True,
        coverage=found / oracle_total if oracle_total else 0.0,
        novelty=new / found if (baseline is not None and found) else 0.0,
        fire_rate=fired / n,
        cells_found=found,
        new_cells=new,
        oracle_cells=oracle_total,
        runtime_errors=res.errors,
        first_error=res.first_error,
    )


class Rulebook:
    """The promoted rules, and their combined output."""

    def __init__(self, rules: list[Rule] | None = None):
        self.rules: list[Rule] = rules or []

    # ------------------------------------------------------------- combined

    def combined_code(self) -> str:
        """One function calling every promoted rule and unioning the claims.

        Each rule is wrapped so a crash in one cannot take down the rest. A
        rulebook that dies entirely because rule four hit an index error would
        make the coverage curve unreadable.
        """
        parts = []
        for i, r in enumerate(self.rules):
            body = r.code.replace("def rule(", f"def _rule_{i}(")
            parts.append(body)
        calls = "\n".join(
            f"""    try:
        r = _rule_{i}(view) or {{}}
        safe |= {{(int(c[0]), int(c[1])) for c in (r.get('safe') or [])}}
        mines |= {{(int(c[0]), int(c[1])) for c in (r.get('mines') or [])}}
    except Exception:
        pass"""
            for i in range(len(self.rules))
        )
        return "\n\n".join(parts) + f"""

def rule(view):
    safe = set()
    mines = set()
{calls or '    pass'}
    return {{"safe": [list(c) for c in safe], "mines": [list(c) for c in mines]}}
"""

    def claims(self, positions: list[Position], timeout: float = 30.0) -> list[dict]:
        if not self.rules:
            return [{"safe": [], "mines": []} for _ in positions]
        res = run_rule(self.combined_code(), [p.view for p in positions], timeout=timeout)
        if not res.ok:
            return [{"safe": [], "mines": []} for _ in positions]
        return res.results

    def oracle_coverage(self, positions: list[Position], timeout: float = 30.0) -> dict:
        """The headline number. What share of provable cells does the book find?"""
        claims = self.claims(positions, timeout=timeout)
        found = total = 0
        solved_positions = 0
        for pos, claim in zip(positions, claims):
            o = set(pos.oracle_safe) | set(pos.oracle_mines)
            c = {tuple(x) for x in claim["safe"]} | {tuple(x) for x in claim["mines"]}
            found += len(c & o)
            total += len(o)
            if o and (c & o):
                solved_positions += 1
        return {
            "coverage": found / total if total else 0.0,
            "cells_found": found,
            "oracle_cells": total,
            "positions_touched": solved_positions / max(1, len(positions)),
            "n_rules": len(self.rules),
        }

    # ------------------------------------------------------------ persistence

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in self.rules], f, indent=2)

    @staticmethod
    def load(path: str) -> "Rulebook":
        with open(path, encoding="utf-8") as f:
            return Rulebook([Rule(**d) for d in json.load(f)])
