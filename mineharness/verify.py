"""Move verification.

Property 3 of the framework. Before every action, run the full solver on the
board the model can see, then compare what the model did against what was
provable at that moment. Win rate alone cannot tell you whether the harness
worked. This can.

Classifications

  SAFE_PROVEN        revealed a cell the solver had proven safe
  GUESS_NECESSARY    revealed an unproven cell when nothing was provable
  GUESS_AVOIDABLE    revealed an unproven cell while a proven safe cell existed
  BLUNDER            revealed a cell the solver had proven to be a mine
  FLAG_CORRECT       flagged an actual mine
  FLAG_WRONG         flagged a cell that is not a mine
  INVALID            illegal or malformed action

The headline number is avoidable loss rate. Games lost while a provably safe
cell was sitting on the board. That is not bad luck, it is harness failure, and
it is the number that moves when you add a tier.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .engine import Board
from .solver import solve

SAFE_PROVEN = "SAFE_PROVEN"
GUESS_NECESSARY = "GUESS_NECESSARY"
GUESS_AVOIDABLE = "GUESS_AVOIDABLE"
BLUNDER = "BLUNDER"
FLAG_CORRECT = "FLAG_CORRECT"
FLAG_WRONG = "FLAG_WRONG"
INVALID = "INVALID"


@dataclass
class MoveRecord:
    n: int
    action: str
    cell: tuple[int, int] | None
    classification: str
    hit_mine: bool
    proven_safe_available: bool
    risk: float | None
    solver_method: str
    tool_calls: int
    reason: str = ""
    error: str = ""
    retries: int = 0
    tools_used: list[str] = field(default_factory=list)

    def to_row(self) -> dict:
        d = asdict(self)
        d["cell"] = list(self.cell) if self.cell else None
        return d


@dataclass
class GameRecord:
    model: str
    tier: int
    seed: int
    width: int
    height: int
    n_mines: int
    moves: list[MoveRecord] = field(default_factory=list)
    result: str = "playing"
    cells_cleared: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0

    # ------------------------------------------------------------- metrics

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for m in self.moves:
            out[m.classification] = out.get(m.classification, 0) + 1
        return out

    def avoidable_loss(self) -> bool:
        """Lost the game while a provably safe cell existed."""
        if self.result != "lost" or not self.moves:
            return False
        last = self.moves[-1]
        return last.hit_mine and last.proven_safe_available

    def determined_move_rate(self) -> float:
        """Share of reveals that took a proven safe cell when one existed."""
        eligible = [
            m
            for m in self.moves
            if m.action == "reveal" and m.proven_safe_available
        ]
        if not eligible:
            return float("nan")
        return sum(1 for m in eligible if m.classification == SAFE_PROVEN) / len(
            eligible
        )

    def tool_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for m in self.moves:
            for name in m.tools_used:
                out[name] = out.get(name, 0) + 1
        return out

    def strongest_tool_unused_rate(self) -> float:
        """Share of moves where the best tool for this tier was never called.

        Separates two failures that look identical in a win rate. A model can
        fail because the tool's answer was ignored, or because the tool was
        never reached for. The second is tool selection, and no amount of
        improving the tool fixes it.
        """
        from .tools import strongest_tools

        best = strongest_tools(self.tier)
        if not best or not self.moves:
            return float("nan")
        missed = sum(1 for m in self.moves if not (set(m.tools_used) & best))
        return missed / len(self.moves)

    def no_tool_rate(self) -> float:
        if not self.moves:
            return float("nan")
        return sum(1 for m in self.moves if not m.tools_used) / len(self.moves)

    def invalid_rate(self) -> float:
        if not self.moves:
            return float("nan")
        return sum(1 for m in self.moves if m.classification == INVALID) / len(
            self.moves
        )

    def summary(self) -> dict:
        return {
            "model": self.model,
            "tier": self.tier,
            "seed": self.seed,
            "result": self.result,
            "moves": len(self.moves),
            "cells_cleared": self.cells_cleared,
            "avoidable_loss": self.avoidable_loss(),
            "determined_move_rate": round(self.determined_move_rate(), 4)
            if self.determined_move_rate() == self.determined_move_rate()
            else None,
            "invalid_rate": round(self.invalid_rate(), 4)
            if self.invalid_rate() == self.invalid_rate()
            else None,
            "tool_calls": sum(m.tool_calls for m in self.moves),
            "retries": sum(m.retries for m in self.moves),
            "strongest_tool_unused_rate": (
                round(self.strongest_tool_unused_rate(), 4)
                if self.strongest_tool_unused_rate() == self.strongest_tool_unused_rate()
                else None
            ),
            "no_tool_rate": round(self.no_tool_rate(), 4)
            if self.no_tool_rate() == self.no_tool_rate() else None,
            "tool_counts": self.tool_counts(),
            "completion_tokens": self.completion_tokens,
            "seconds": round(self.seconds, 2),
            **self.counts(),
        }


def classify(
    board_before: Board,
    action: str,
    cell: tuple[int, int] | None,
    hit_mine: bool,
    error: str,
) -> tuple[str, bool, float | None, str]:
    """Grade one action against the position it was played from."""
    if error or cell is None:
        return INVALID, False, None, "n/a"

    sol = solve(board_before, want_probabilities=True)
    proven_safe = set(sol.safe)
    proven_mine = set(sol.mines)
    risk = sol.probabilities.get(cell)

    if action == "flag":
        cls = FLAG_CORRECT if cell in board_before.mines else FLAG_WRONG
        return cls, bool(proven_safe), risk, sol.method

    if cell in proven_safe:
        cls = SAFE_PROVEN
    elif cell in proven_mine:
        cls = BLUNDER
    elif proven_safe:
        cls = GUESS_AVOIDABLE
    else:
        cls = GUESS_NECESSARY
    return cls, bool(proven_safe), risk, sol.method
