"""Constraint solver for Minesweeper.

This is the damage calculator from the DEF CON talk. Minesweeper has an exact
constraint-satisfaction core, so anything a model would "reason" about here can
be computed instead. Three layers, cheapest first.

1. Trivial rules. A constraint with value 0 makes all its cells safe. A
   constraint whose value equals its cell count makes all its cells mines.
2. Subset rules. If constraint A's cells are a subset of B's, then B minus A is
   its own constraint with value vB - vA. Apply the trivial rules to it.
3. Component enumeration. Split the frontier into independent components, list
   every valid mine assignment per component, and weight the combinations by
   the global mine count. Cells that are mines in every assignment are proven
   mines. Cells that are mines in none are proven safe. Everything else gets an
   exact probability.

Layer 3 subsumes layers 1 and 2. They stay because they are cheap, and because
the tier ladder needs a version of the tool that is obviously simple.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from math import comb

from .engine import Board, FLAGGED, HIDDEN, REVEALED

# Enumerating a component costs 2^n in the worst case. Past this, fall back to
# per-constraint estimates and say so rather than hanging.
MAX_COMPONENT_VARS = 20

Cell = tuple[int, int]


@dataclass(frozen=True)
class Constraint:
    cells: frozenset[Cell]
    value: int

    def __repr__(self) -> str:
        return f"<{sorted(self.cells)} = {self.value}>"


@dataclass
class Solution:
    safe: list[Cell] = field(default_factory=list)
    mines: list[Cell] = field(default_factory=list)
    probabilities: dict[Cell, float] = field(default_factory=dict)
    best_guess: Cell | None = None
    best_guess_risk: float | None = None
    method: str = "none"
    contradiction: bool = False
    exact: bool = True

    def has_certain_move(self) -> bool:
        return bool(self.safe or self.mines)


# --------------------------------------------------------------- constraints


def build_constraints(board: Board) -> list[Constraint]:
    """One constraint per revealed number that still touches hidden cells."""
    constraints: list[Constraint] = []
    for (x, y) in board.revealed_cells():
        if (x, y) in board.mines:
            continue
        n = board.adjacent_mines(x, y)
        if n == 0:
            continue
        hidden = frozenset(
            c for c in board.neighbors(x, y) if board.state[c] == HIDDEN
        )
        if not hidden:
            continue
        flagged = sum(1 for c in board.neighbors(x, y) if board.state[c] == FLAGGED)
        constraints.append(Constraint(hidden, n - flagged))
    return constraints


def frontier_cells(board: Board) -> list[Cell]:
    """Hidden cells touching at least one revealed number."""
    out = []
    for c in board.hidden_cells():
        if any(board.state[n] == REVEALED for n in board.neighbors(*c)):
            out.append(c)
    return sorted(out)


# ------------------------------------------------------------ layers 1 and 2


def _trivial(constraints: list[Constraint]) -> tuple[set[Cell], set[Cell], bool]:
    safe: set[Cell] = set()
    mines: set[Cell] = set()
    contradiction = False
    for c in constraints:
        if c.value < 0 or c.value > len(c.cells):
            contradiction = True
            continue
        if c.value == 0:
            safe |= set(c.cells)
        elif c.value == len(c.cells):
            mines |= set(c.cells)
    return safe, mines, contradiction


def _subset(constraints: list[Constraint]) -> tuple[set[Cell], set[Cell]]:
    safe: set[Cell] = set()
    mines: set[Cell] = set()
    for a, b in combinations(constraints, 2):
        for small, big in ((a, b), (b, a)):
            if small.cells < big.cells:
                diff = big.cells - small.cells
                dval = big.value - small.value
                if dval == 0:
                    safe |= diff
                elif dval == len(diff):
                    mines |= diff
    return safe, mines


# ------------------------------------------------------------------ layer 3


def _components(constraints: list[Constraint]) -> list[list[Constraint]]:
    """Group constraints that share cells. Independent groups solve separately."""
    parent: dict[int, int] = {}

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(len(constraints)):
        parent[i] = i
    by_cell: dict[Cell, list[int]] = {}
    for i, c in enumerate(constraints):
        for cell in c.cells:
            by_cell.setdefault(cell, []).append(i)
    for idxs in by_cell.values():
        for j in idxs[1:]:
            union(idxs[0], j)

    groups: dict[int, list[Constraint]] = {}
    for i, c in enumerate(constraints):
        groups.setdefault(find(i), []).append(c)
    return list(groups.values())


def _enumerate_component(constraints: list[Constraint]) -> tuple[
    list[Cell], dict[int, int], dict[int, list[int]]
]:
    """Enumerate valid assignments for one component.

    Returns the variable order, a count of assignments per mine total, and per
    mine total a parallel list counting how often each variable was a mine.
    """
    cells = sorted({c for con in constraints for c in con.cells})
    index = {c: i for i, c in enumerate(cells)}
    n = len(cells)

    # Order constraints so each one closes as early as possible, which lets the
    # search prune deep instead of enumerating all 2^n leaves.
    cons = [
        (sorted(index[c] for c in con.cells), con.value) for con in constraints
    ]
    cons.sort(key=lambda cv: max(cv[0]))
    watch: dict[int, list[int]] = {}
    for ci, (idxs, _) in enumerate(cons):
        watch.setdefault(max(idxs), []).append(ci)

    counts: dict[int, int] = {}
    var_counts: dict[int, list[int]] = {}
    assign = [0] * n

    def recurse(pos: int, used: int) -> None:
        if pos > 0:
            for ci in watch.get(pos - 1, []):
                idxs, val = cons[ci]
                if sum(assign[i] for i in idxs) != val:
                    return
        # Prune on partial sums for constraints not yet closed.
        for idxs, val in cons:
            done = [i for i in idxs if i < pos]
            if len(done) == len(idxs):
                continue
            partial = sum(assign[i] for i in done)
            if partial > val:
                return
            if partial + (len(idxs) - len(done)) < val:
                return
        if pos == n:
            counts[used] = counts.get(used, 0) + 1
            row = var_counts.setdefault(used, [0] * n)
            for i in range(n):
                if assign[i]:
                    row[i] += 1
            return
        for bit in (0, 1):
            assign[pos] = bit
            recurse(pos + 1, used + bit)
        assign[pos] = 0

    recurse(0, 0)
    return cells, counts, var_counts


def _convolve(dists: list[dict[int, int]]) -> dict[int, int]:
    total = {0: 1}
    for d in dists:
        nxt: dict[int, int] = {}
        for k1, w1 in total.items():
            for k2, w2 in d.items():
                nxt[k1 + k2] = nxt.get(k1 + k2, 0) + w1 * w2
        total = nxt
    return total


def _global_probabilities(
    board: Board, constraints: list[Constraint]
) -> tuple[dict[Cell, float], float | None, bool]:
    """Exact mine probability per hidden cell, weighted by remaining mine count.

    Returns the frontier probabilities, the probability for an off-frontier
    cell, and whether the result is exact.
    """
    comps = _components(constraints)
    if any(
        len({c for con in comp for c in con.cells}) > MAX_COMPONENT_VARS
        for comp in comps
    ):
        return {}, None, False

    enumerated = [_enumerate_component(comp) for comp in comps]
    if any(not counts for _, counts, _ in enumerated):
        return {}, None, True  # contradiction, no valid assignment

    frontier = {c for con in constraints for c in con.cells}
    off_cells = [c for c in board.hidden_cells() if c not in frontier]
    n_off = len(off_cells)
    remaining = board.mines_remaining()

    dists = [counts for _, counts, _ in enumerated]
    total_weight = 0
    cell_weight: dict[Cell, int] = {}
    off_mine_weight = 0

    def off_ways(used: int) -> int:
        left = remaining - used
        if left < 0 or left > n_off:
            return 0
        return comb(n_off, left)

    # Weight of every consistent global assignment, grouped by how many mines
    # each component uses.
    for i, (cells_i, counts_i, var_counts_i) in enumerate(enumerated):
        others = _convolve([d for j, d in enumerate(dists) if j != i])
        for k_i, w_i in counts_i.items():
            row = var_counts_i[k_i]
            for k_rest, w_rest in others.items():
                ways = off_ways(k_i + k_rest)
                if ways == 0:
                    continue
                weight = w_rest * ways
                for vi, cell in enumerate(cells_i):
                    if row[vi]:
                        cell_weight[cell] = cell_weight.get(cell, 0) + row[vi] * weight

    all_dist = _convolve(dists)
    for k, w in all_dist.items():
        ways = off_ways(k)
        if ways == 0:
            continue
        total_weight += w * ways
        left = remaining - k
        if n_off:
            off_mine_weight += w * ways * left / n_off

    if total_weight == 0:
        return {}, None, True

    probs = {cell: cell_weight.get(cell, 0) / total_weight for cell in frontier}
    off_prob = (off_mine_weight / total_weight) if n_off else None
    return probs, off_prob, True


# -------------------------------------------------------------------- entry


def solve(board: Board, want_probabilities: bool = True) -> Solution:
    sol = Solution()
    constraints = build_constraints(board)

    if not constraints:
        hidden = board.hidden_cells()
        if hidden and board.mines_remaining() == 0:
            sol.safe = sorted(hidden)
            sol.method = "no mines left"
            return sol
        if hidden and want_probabilities:
            p = board.mines_remaining() / len(hidden)
            sol.probabilities = {c: p for c in hidden}
            sol.best_guess = _corner_biased_pick(board, hidden)
            sol.best_guess_risk = p
            sol.method = "uniform, no information"
        return sol

    safe, mines, contradiction = _trivial(constraints)
    sol.contradiction = contradiction
    method = "trivial" if (safe or mines) else "none"

    s2, m2 = _subset(constraints)
    if (s2 - safe) or (m2 - mines):
        method = "subset"
    safe |= s2
    mines |= m2

    if want_probabilities or not (safe or mines):
        probs, off_prob, exact = _global_probabilities(board, constraints)
        sol.exact = exact
        if exact and probs:
            certain_safe = {c for c, p in probs.items() if p <= 1e-12}
            certain_mine = {c for c, p in probs.items() if p >= 1 - 1e-12}
            if (certain_safe - safe) or (certain_mine - mines):
                method = "enumeration"
            safe |= certain_safe
            mines |= certain_mine
            sol.probabilities = dict(probs)
            if off_prob is not None:
                frontier = set(probs)
                for c in board.hidden_cells():
                    if c not in frontier:
                        sol.probabilities[c] = off_prob

    sol.safe = sorted(c for c in safe if board.state[c] == HIDDEN)
    sol.mines = sorted(c for c in mines if board.state[c] == HIDDEN)
    sol.method = method

    if sol.probabilities:
        candidates = {
            c: p for c, p in sol.probabilities.items() if board.state[c] == HIDDEN
        }
        if candidates:
            low = min(candidates.values())
            tied = [c for c, p in candidates.items() if abs(p - low) < 1e-9]
            sol.best_guess = _corner_biased_pick(board, tied)
            sol.best_guess_risk = low
    return sol


def _corner_biased_pick(board: Board, cells: list[Cell]) -> Cell:
    """Break probability ties by fewest neighbors.

    Corners and edges constrain the board more per unit of risk, so a tied
    guess there tends to open more information.
    """
    return min(cells, key=lambda c: (len(list(board.neighbors(*c))), c))
