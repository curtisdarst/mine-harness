"""Position bank.

Training data for rule induction. Each entry pairs a public view of a board
with what the exact solver could prove from it.

The view is scrubbed. It contains only what a player can see, built out of
plain lists and dicts so there is no object a rule could walk back to reach the
mine set. This matters more than it sounds. Given a view that still carries
ground truth anywhere in it, a model will eventually write a rule that reads it
and scores a perfect result, which looks like a breakthrough and is a bug.

Labels come from the oracle, not from the mine layout. A rule that calls a cell
safe when the cell happens not to be a mine, but nothing on the board proved
it, guessed correctly. That is not a rule, and grading against the mine layout
would promote it.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field

from .engine import Board, FLAGGED, HIDDEN, PLAYING, REVEALED
from .solver import build_constraints, solve

Cell = tuple[int, int]


def public_view(board) -> dict:
    """Everything a player can see, and nothing else."""
    revealed = []
    for c in board.revealed_cells():
        if c in getattr(board, "mines", set()):
            continue
        revealed.append({"cell": [c[0], c[1]], "number": board.adjacent_mines(*c)})

    constraints = [
        {"cells": [[x, y] for (x, y) in sorted(con.cells)], "value": con.value}
        for con in build_constraints(board)
    ]

    return {
        "width": board.width,
        "height": board.height,
        "mines_remaining": board.mines_remaining(),
        "hidden": [[x, y] for (x, y) in board.hidden_cells()],
        "flagged": [
            [x, y] for (x, y) in board.all_cells() if board.state[(x, y)] == FLAGGED
        ],
        "revealed": revealed,
        "constraints": constraints,
    }


@dataclass
class Position:
    view: dict
    oracle_safe: list[Cell]
    oracle_mines: list[Cell]
    true_mines: list[Cell]     # sanity layer only, never shown to a rule
    seed: int
    move: int
    method: str

    def to_json(self) -> dict:
        return {
            "view": self.view,
            "oracle_safe": [list(c) for c in self.oracle_safe],
            "oracle_mines": [list(c) for c in self.oracle_mines],
            "true_mines": [list(c) for c in self.true_mines],
            "seed": self.seed,
            "move": self.move,
            "method": self.method,
        }

    @staticmethod
    def from_json(d: dict) -> "Position":
        t = lambda xs: [tuple(c) for c in xs]
        return Position(
            d["view"], t(d["oracle_safe"]), t(d["oracle_mines"]),
            t(d["true_mines"]), d["seed"], d["move"], d["method"],
        )

    def board_text(self) -> str:
        """Human-readable grid, for showing the model a worked example."""
        v = self.view
        grid = [["." for _ in range(v["width"])] for _ in range(v["height"])]
        for r in v["revealed"]:
            x, y = r["cell"]
            grid[y][x] = "_" if r["number"] == 0 else str(r["number"])
        for x, y in v["flagged"]:
            grid[y][x] = "F"
        head = "    " + " ".join(f"{x:>2}" for x in range(v["width"]))
        rows = [head] + [
            f"{y:>3} " + " ".join(f"{grid[y][x]:>2}" for x in range(v["width"]))
            for y in range(v["height"])
        ]
        return "\n".join(rows)


def generate(
    n_positions: int = 2000,
    width: int = 9,
    height: int = 9,
    n_mines: int = 10,
    start_seed: int = 0,
    require_determined: bool = True,
    noise: float = 0.25,
) -> list[Position]:
    """Walk real games and snapshot positions along the way.

    A fraction of moves are taken at random rather than optimally. Playing only
    perfect moves produces a narrow band of positions, and rules induced from
    that band fall apart on the messier boards a real model creates.
    """
    rng = random.Random(start_seed)
    out: list[Position] = []
    seed = start_seed

    while len(out) < n_positions:
        seed += 1
        board = Board(width, height, n_mines, seed)
        board.reveal(width // 2, height // 2)
        move = 0

        while board.status == PLAYING and move < width * height:
            move += 1
            # Labels come from the full solver including component
            # enumeration. Labelling with only the cheap layers would put the
            # ceiling inside easy reach and hide the part of the problem that
            # is actually hard to induce.
            sol = solve(board, want_probabilities=True)

            if sol.safe or sol.mines or not require_determined:
                out.append(
                    Position(
                        view=public_view(board),
                        oracle_safe=list(sol.safe),
                        oracle_mines=list(sol.mines),
                        true_mines=sorted(board.mines),
                        seed=seed,
                        move=move,
                        method=sol.method,
                    )
                )
                if len(out) >= n_positions:
                    break

            if sol.safe and rng.random() > noise:
                board.reveal(*sol.safe[0])
            elif sol.mines and rng.random() > noise:
                board.flag(*sol.mines[0])
            else:
                full = solve(board, want_probabilities=True)
                pick = full.best_guess or (
                    board.hidden_cells()[0] if board.hidden_cells() else None
                )
                if pick is None:
                    break
                board.reveal(*pick)
    return out[:n_positions]


def save(positions: list[Position], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for p in positions:
            f.write(json.dumps(p.to_json()) + "\n")


def load(path: str) -> list[Position]:
    with open(path, encoding="utf-8") as f:
        return [Position.from_json(json.loads(line)) for line in f if line.strip()]
