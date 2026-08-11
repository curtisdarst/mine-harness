"""Deterministic Minesweeper engine.

Property 2 of the framework (deterministic underneath) starts here. Given the
same seed and the same first click, this board is byte-for-byte reproducible.
That is what makes a model comparison mean anything.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

HIDDEN = "hidden"
REVEALED = "revealed"
FLAGGED = "flagged"

PLAYING = "playing"
WON = "won"
LOST = "lost"


def generate_mines(
    width: int, height: int, n_mines: int, seed: int | None,
    first_click: tuple[int, int],
) -> set[tuple[int, int]]:
    """Mine layout for a seed and opening click.

    Both backends call this. The web clone gets its layout injected from here
    rather than rolling its own, so seed 42 is the same board in the browser
    as it is in the engine and a cross-backend comparison is meaningful.
    """
    rng = random.Random(seed)
    fx, fy = first_click
    excluded = {(fx, fy)}
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            nx, ny = fx + dx, fy + dy
            if 0 <= nx < width and 0 <= ny < height:
                excluded.add((nx, ny))
    candidates = [
        (x, y)
        for y in range(height)
        for x in range(width)
        if (x, y) not in excluded
    ]
    if n_mines > len(candidates):
        raise ValueError(
            f"{n_mines} mines will not fit on a {width}x{height} board "
            "with a safe opening"
        )
    return set(rng.sample(candidates, n_mines))


@dataclass
class Board:
    width: int = 9
    height: int = 9
    n_mines: int = 10
    seed: int | None = None

    mines: set[tuple[int, int]] = field(default_factory=set)
    state: dict[tuple[int, int], str] = field(default_factory=dict)
    status: str = PLAYING
    placed: bool = False
    exploded_on: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        for cell in self.all_cells():
            self.state[cell] = HIDDEN

    # ---------------------------------------------------------------- basics

    def all_cells(self):
        for y in range(self.height):
            for x in range(self.width):
                yield (x, y)

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def neighbors(self, x: int, y: int):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if self.in_bounds(nx, ny):
                    yield (nx, ny)

    def adjacent_mines(self, x: int, y: int) -> int:
        return sum(1 for c in self.neighbors(x, y) if c in self.mines)

    # ---------------------------------------------------------------- setup

    def place_mines(self, first_click: tuple[int, int]) -> None:
        """Place mines after the first click so the opening is always safe.

        The first click and its neighbors are excluded, which guarantees the
        opening reveal is a zero and floods. Every game therefore starts from a
        position where the solver has something to work with.
        """
        self.mines = generate_mines(
            self.width, self.height, self.n_mines, self.seed, first_click
        )
        self.placed = True

    # ---------------------------------------------------------------- moves

    def reveal(self, x: int, y: int) -> dict:
        if self.status != PLAYING:
            return {"ok": False, "error": f"game already {self.status}"}
        if not self.in_bounds(x, y):
            return {"ok": False, "error": f"({x},{y}) is off the board"}
        if self.state[(x, y)] == REVEALED:
            return {"ok": False, "error": f"({x},{y}) is already revealed"}
        if self.state[(x, y)] == FLAGGED:
            return {"ok": False, "error": f"({x},{y}) is flagged, unflag first"}

        if not self.placed:
            self.place_mines((x, y))

        if (x, y) in self.mines:
            self.state[(x, y)] = REVEALED
            self.exploded_on = (x, y)
            self.status = LOST
            return {"ok": True, "hit_mine": True, "revealed": [(x, y)]}

        revealed = self._flood(x, y)
        self._check_win()
        return {"ok": True, "hit_mine": False, "revealed": revealed}

    def _flood(self, x: int, y: int) -> list[tuple[int, int]]:
        stack = [(x, y)]
        opened: list[tuple[int, int]] = []
        while stack:
            cx, cy = stack.pop()
            if self.state[(cx, cy)] != HIDDEN:
                continue
            self.state[(cx, cy)] = REVEALED
            opened.append((cx, cy))
            if self.adjacent_mines(cx, cy) == 0:
                for n in self.neighbors(cx, cy):
                    if self.state[n] == HIDDEN:
                        stack.append(n)
        return opened

    def flag(self, x: int, y: int) -> dict:
        if self.status != PLAYING:
            return {"ok": False, "error": f"game already {self.status}"}
        if not self.in_bounds(x, y):
            return {"ok": False, "error": f"({x},{y}) is off the board"}
        if self.state[(x, y)] == REVEALED:
            return {"ok": False, "error": f"({x},{y}) is revealed, cannot flag"}
        self.state[(x, y)] = FLAGGED
        self._check_win()
        return {"ok": True}

    def unflag(self, x: int, y: int) -> dict:
        if self.state.get((x, y)) != FLAGGED:
            return {"ok": False, "error": f"({x},{y}) is not flagged"}
        self.state[(x, y)] = HIDDEN
        return {"ok": True}

    def _check_win(self) -> None:
        hidden_or_flagged = [
            c for c in self.all_cells() if self.state[c] != REVEALED
        ]
        if len(hidden_or_flagged) == self.n_mines:
            if all(c in self.mines for c in hidden_or_flagged):
                self.status = WON

    # ---------------------------------------------------------------- views

    def flags_used(self) -> int:
        return sum(1 for c in self.all_cells() if self.state[c] == FLAGGED)

    def mines_remaining(self) -> int:
        return self.n_mines - self.flags_used()

    def hidden_cells(self) -> list[tuple[int, int]]:
        return [c for c in self.all_cells() if self.state[c] == HIDDEN]

    def revealed_cells(self) -> list[tuple[int, int]]:
        return [c for c in self.all_cells() if self.state[c] == REVEALED]

    def cell_char(self, x: int, y: int) -> str:
        s = self.state[(x, y)]
        if s == FLAGGED:
            return "F"
        if s == HIDDEN:
            return "."
        if (x, y) in self.mines:
            return "*"
        n = self.adjacent_mines(x, y)
        return "_" if n == 0 else str(n)

    def to_text(self) -> str:
        """Plain-text board for the model prompt.

        Coordinates are labeled on both axes because small models lose track of
        implicit indexing constantly. This is a perception aid, not a hint.
        """
        head = "    " + " ".join(f"{x:>2}" for x in range(self.width))
        rows = [head]
        for y in range(self.height):
            cells = " ".join(f"{self.cell_char(x, y):>2}" for x in range(self.width))
            rows.append(f"{y:>3} {cells}")
        legend = (
            f"\nLegend: . = hidden, F = flagged, _ = 0 adjacent mines, "
            f"1-8 = adjacent mine count\n"
            f"Mines remaining (total minus flags): {self.mines_remaining()}"
        )
        return "\n".join(rows) + legend

    def clone_public(self) -> "Board":
        """A copy with mine positions intact, used by the verifier."""
        b = Board(self.width, self.height, self.n_mines, self.seed)
        b.mines = set(self.mines)
        b.state = dict(self.state)
        b.status = self.status
        b.placed = self.placed
        return b
