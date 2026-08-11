"""Terminal rendering.

Property 4 of the framework. Failure has to be visible while it happens, or
nobody learns anything from watching. The overlay is the part that teaches. It
prints what the solver knew at the same moment the model chose, so a bad move
is legible as a bad move instead of just a boom.

Colors are ANSI, which Windows Terminal and PowerShell 7 handle natively.
Pass --no-color if you are piping to a file.
"""

from __future__ import annotations

import os

from .engine import Board, FLAGGED, HIDDEN
from .solver import Solution
from .verify import (
    BLUNDER,
    FLAG_CORRECT,
    FLAG_WRONG,
    GUESS_AVOIDABLE,
    GUESS_NECESSARY,
    INVALID,
    SAFE_PROVEN,
)

RESET = "\033[0m"
DIM = "\033[2m"
BOLD = "\033[1m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BLUE = "\033[34m"
MAGENTA = "\033[35m"
CYAN = "\033[36m"

NUMBER_COLORS = {
    "1": BLUE,
    "2": GREEN,
    "3": RED,
    "4": MAGENTA,
    "5": YELLOW,
    "6": CYAN,
    "7": BOLD,
    "8": DIM,
}

CLASS_COLORS = {
    SAFE_PROVEN: GREEN,
    GUESS_NECESSARY: YELLOW,
    GUESS_AVOIDABLE: RED,
    BLUNDER: RED + BOLD,
    FLAG_CORRECT: GREEN,
    FLAG_WRONG: RED,
    INVALID: MAGENTA,
}

CLASS_NOTES = {
    SAFE_PROVEN: "took a cell the solver had proven safe",
    GUESS_NECESSARY: "guessed, and nothing was provable",
    GUESS_AVOIDABLE: "guessed while a proven safe cell was on the board",
    BLUNDER: "revealed a cell the solver had proven to be a mine",
    FLAG_CORRECT: "flagged a real mine",
    FLAG_WRONG: "flagged a cell that is not a mine",
    INVALID: "emitted an illegal or unparseable action",
}


def enable_windows_ansi() -> None:
    if os.name == "nt":
        try:
            import ctypes

            k = ctypes.windll.kernel32
            k.SetConsoleMode(k.GetStdHandle(-11), 7)
        except Exception:
            pass


class Renderer:
    def __init__(self, color: bool = True):
        self.color = color
        if color:
            enable_windows_ansi()

    def c(self, text: str, code: str) -> str:
        return f"{code}{text}{RESET}" if self.color else text

    def board(
        self,
        board: Board,
        solution: Solution | None = None,
        highlight: tuple[int, int] | None = None,
    ) -> str:
        safe = set(solution.safe) if solution else set()
        mines = set(solution.mines) if solution else set()
        head = "     " + " ".join(f"{x:>2}" for x in range(board.width))
        rows = [self.c(head, DIM)]
        for y in range(board.height):
            cells = []
            for x in range(board.width):
                ch = board.cell_char(x, y)
                if (x, y) == highlight:
                    cells.append(self.c(f"{ch:>2}", BOLD + CYAN))
                    continue
                if board.state[(x, y)] == HIDDEN and (x, y) in safe:
                    cells.append(self.c(" o", GREEN))
                elif board.state[(x, y)] == HIDDEN and (x, y) in mines:
                    cells.append(self.c(" x", RED))
                elif ch == "*":
                    cells.append(self.c(" *", RED + BOLD))
                elif ch == "F":
                    cells.append(self.c(" F", YELLOW))
                elif ch in NUMBER_COLORS:
                    cells.append(self.c(f"{ch:>2}", NUMBER_COLORS[ch]))
                else:
                    cells.append(self.c(f"{ch:>2}", DIM))
            rows.append(self.c(f"{y:>3} ", DIM) + " " + " ".join(cells))
        legend = self.c(
            "  o = solver proved safe   x = solver proved mine   "
            "F = model flag   * = mine hit",
            DIM,
        )
        counter = (
            f"  mines remaining {board.mines_remaining()}   "
            f"hidden {len(board.hidden_cells())}"
        )
        return "\n".join(rows) + "\n" + legend + "\n" + self.c(counter, DIM)

    def move_line(self, rec) -> str:
        color = CLASS_COLORS.get(rec.classification, "")
        cell = f"({rec.cell[0]},{rec.cell[1]})" if rec.cell else "(none)"
        risk = f" risk {rec.risk:.2f}" if rec.risk is not None else ""
        head = self.c(f"move {rec.n:>3}", DIM)
        cls = self.c(f"{rec.classification:<16}", color)
        note = CLASS_NOTES.get(rec.classification, "")
        line = f"{head}  {rec.action:<6} {cell:<8} {cls} {note}{risk}"
        if rec.tool_calls:
            line += self.c(f"  [{rec.tool_calls} tool calls]", DIM)
        if rec.reason:
            line += "\n         " + self.c(f'model said: "{rec.reason}"', DIM)
        if rec.error:
            line += "\n         " + self.c(f"error: {rec.error}", MAGENTA)
        return line

    def result(self, game) -> str:
        if game.result == "won":
            banner = self.c("  WON  ", GREEN + BOLD)
        else:
            banner = self.c("  LOST  ", RED + BOLD)
        lines = [banner, ""]
        s = game.summary()
        for key in (
            "model",
            "tier",
            "seed",
            "moves",
            "cells_cleared",
            "avoidable_loss",
            "determined_move_rate",
            "invalid_rate",
            "tool_calls",
            "completion_tokens",
            "seconds",
        ):
            lines.append(f"  {key:<22} {s.get(key)}")
        if game.avoidable_loss():
            lines.append("")
            lines.append(
                self.c(
                    "  This loss was avoidable. A provably safe cell was available "
                    "on the losing move.",
                    RED + BOLD,
                )
            )
        return "\n".join(lines)
