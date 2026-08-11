"""Tier-gated tools.

The whole point of the ablation is that the tiers are cumulative and each one
moves a specific job out of the model.

  T0  nothing. The model reads the grid and picks a cell.
  T1  perception. Neighbor summaries and a frontier list. No inference at all,
      this only fixes "the model cannot count diagonals in ASCII."
  T2  proof. Provably safe cells and provably mined cells. This is the damage
      calculator.
  T3  risk plus policy. Exact probabilities when no proof exists, a suggested
      guess, and a written objective list that bounds what the model should be
      thinking about at this stage.

Run the same model at each tier and the tier where the win rate jumps tells you
which job the model could not do on its own.
"""

from __future__ import annotations

from .engine import Board, FLAGGED, HIDDEN, REVEALED
from .solver import frontier_cells, solve

TIER_NAMES = {
    0: "T0 no tools",
    1: "T1 perception",
    2: "T2 proof",
    3: "T3 risk and policy",
}


# ------------------------------------------------------------------ T1 tools


def tool_describe_cell(board: Board, x: int, y: int) -> dict:
    if not board.in_bounds(x, y):
        return {"error": f"({x},{y}) is off the board"}
    neigh = list(board.neighbors(x, y))
    return {
        "cell": [x, y],
        "state": board.state[(x, y)],
        "adjacent_number": (
            board.adjacent_mines(x, y) if board.state[(x, y)] == REVEALED else None
        ),
        "hidden_neighbors": [list(c) for c in neigh if board.state[c] == HIDDEN],
        "flagged_neighbors": [list(c) for c in neigh if board.state[c] == FLAGGED],
        "revealed_neighbors": [list(c) for c in neigh if board.state[c] == REVEALED],
    }


def tool_list_frontier(board: Board) -> dict:
    """Hidden cells touching a revealed number, with the numbers that touch them."""
    out = []
    for c in frontier_cells(board):
        touching = []
        for n in board.neighbors(*c):
            if board.state[n] == REVEALED and (n not in board.mines):
                num = board.adjacent_mines(*n)
                if num > 0:
                    flagged = sum(
                        1 for m in board.neighbors(*n) if board.state[m] == FLAGGED
                    )
                    hidden = sum(
                        1 for m in board.neighbors(*n) if board.state[m] == HIDDEN
                    )
                    touching.append(
                        {
                            "number_cell": list(n),
                            "number": num,
                            "flags_placed": flagged,
                            "mines_still_needed": num - flagged,
                            "hidden_neighbors": hidden,
                        }
                    )
        out.append({"cell": list(c), "constrained_by": touching})
    return {"frontier": out, "mines_remaining": board.mines_remaining()}


# --------------------------------------------------------- output shaping

_OUTPUT_STYLE = "lists"


def set_tool_output(style: str) -> None:
    """Choose how proof tools name their fields.

    'lists'    provably_safe and provably_mines, side by side
    'explicit' names that state the consequence, and a warning in the note

    Two parallel lists of coordinates are easy for a small model to mix up,
    and picking from the wrong one is an instant loss rather than a bad guess.
    This is a flag rather than a fix so the difference can be measured instead
    of assumed. Keep 'lists' as the default or older runs stop being
    comparable.
    """
    global _OUTPUT_STYLE
    if style not in ("lists", "explicit"):
        raise ValueError(f"unknown tool output style '{style}'")
    _OUTPUT_STYLE = style


def _shape(safe, mines, extra: dict) -> dict:
    if _OUTPUT_STYLE == "explicit":
        out = {
            "SAFE_reveal_one_of_these": safe,
            "DANGER_these_are_mines_never_reveal": mines,
            "certain_move_available": bool(safe or mines),
            "note": (
                "Reveal a cell from SAFE_reveal_one_of_these. "
                "Revealing any cell from DANGER_these_are_mines_never_reveal "
                "ends the game immediately. Flag those instead."
                if safe or mines
                else "Nothing is provable from this board. A guess is required."
            ),
        }
        out.update({k: v for k, v in extra.items() if k != "note"})
        return out
    out = {
        "provably_safe": safe,
        "provably_mines": mines,
        "certain_move_available": bool(safe or mines),
    }
    out.update(extra)
    return out


# ------------------------------------------------------------------ T2 tools


def tool_solve_deterministic(board: Board) -> dict:
    """Only what is provable. No probabilities, no suggestions."""
    sol = solve(board, want_probabilities=False)
    return _shape(
        [list(c) for c in sol.safe],
        [list(c) for c in sol.mines],
        {
            "method": sol.method,
            "note": (
                "No cell can be proven from the current board. A guess is required."
                if not sol.has_certain_move()
                else "Reveal any provably safe cell. It cannot be a mine."
            ),
        },
    )


# ------------------------------------------------------------------ T3 tools


def tool_risk_assessment(board: Board, top_n: int = 8) -> dict:
    sol = solve(board, want_probabilities=True)
    ranked = sorted(sol.probabilities.items(), key=lambda kv: (kv[1], kv[0]))
    return _shape(
        [list(c) for c in sol.safe],
        [list(c) for c in sol.mines],
        {
        "lowest_risk_cells": [
            {"cell": list(c), "mine_probability": round(p, 4)} for c, p in ranked[:top_n]
        ],
        "suggested_guess": list(sol.best_guess) if sol.best_guess else None,
        "suggested_guess_risk": (
            round(sol.best_guess_risk, 4) if sol.best_guess_risk is not None else None
        ),
        "exact": sol.exact,
        },
    )


def objective_list(board: Board) -> str:
    """The hand-written stage guide, same idea as the Pokémon objective list.

    Bounding the decision space is a tool even though no code runs. The model
    should not be reasoning about endgame mine counting while the board is
    still 80 percent hidden.
    """
    hidden = len(board.hidden_cells())
    total = board.width * board.height
    frac = hidden / total
    if frac > 0.75:
        stage = "opening"
        guide = (
            "Most of the board is hidden. Expand the revealed area. Prefer cells "
            "next to a 1 with only one hidden neighbor left, and prefer edges and "
            "corners when you must guess."
        )
    elif board.mines_remaining() <= 2 or frac < 0.15:
        stage = "endgame"
        guide = (
            "Few mines are left. Count the remaining mines against the remaining "
            "hidden cells. If the mine count equals the hidden count, every hidden "
            "cell is a mine. If it is zero, every hidden cell is safe."
        )
    else:
        stage = "midgame"
        guide = (
            "Work the frontier. Look for a number whose hidden neighbor count "
            "equals its remaining mine count, and for pairs of numbers where one "
            "cell set contains the other."
        )
    return (
        f"Stage: {stage}. Hidden cells: {hidden} of {total}. "
        f"Mines remaining: {board.mines_remaining()}.\n{guide}"
    )


# ------------------------------------------------------- learned rules tool

_RULEBOOK = None


def set_rulebook(path: str | None) -> int:
    """Load an induced rulebook and expose it as a tier 2 tool.

    Once loaded, `apply_learned_rules` sits alongside `solve_deterministic`,
    which lets the same model play the same seeds with the hand-written solver
    or with the rules it wrote itself, graded by the same verifier.
    """
    global _RULEBOOK
    if not path:
        _RULEBOOK = None
        return 0
    from .rules import Rulebook

    _RULEBOOK = Rulebook.load(path)
    return len(_RULEBOOK.rules)


def tool_apply_learned_rules(board) -> dict:
    if _RULEBOOK is None or not _RULEBOOK.rules:
        return {"error": "no rulebook loaded, start the harness with --rulebook"}

    from .positions import public_view
    from .sandbox import run_rule

    # Promoted rules still run in the sandbox rather than in this process.
    # They passed the gate, but they are model-written code and the subprocess
    # costs about 50ms against inference measured in seconds.
    res = run_rule(_RULEBOOK.combined_code(), [public_view(board)], timeout=10.0)
    if not res.ok or not res.results:
        return {"error": f"rulebook failed to run: {res.fatal}"}

    claim = res.results[0]
    hidden = set(board.hidden_cells())
    safe = [c for c in claim["safe"] if tuple(c) in hidden]
    mines = [c for c in claim["mines"] if tuple(c) in hidden]
    return _shape(safe, mines, {
        "rules_applied": len(_RULEBOOK.rules),
        "note": (
            "These come from rules induced by a model and verified against the "
            "oracle. They are sound but not complete, so an empty result does "
            "not mean nothing is provable."
        ),
    })


# -------------------------------------------------------------- tier wiring

TOOL_SPECS = {
    "describe_cell": {
        "tier": 1,
        "args": {"x": "int", "y": "int"},
        "doc": "Full neighbor breakdown for one cell.",
    },
    "list_frontier": {
        "tier": 1,
        "args": {},
        "doc": "Every hidden cell that touches a number, and the numbers touching it.",
    },
    "solve_deterministic": {
        "tier": 2,
        "args": {},
        "doc": "Cells that are provably safe and provably mines. Exact, never wrong.",
    },
    "apply_learned_rules": {
        "tier": 2,
        "args": {},
        "doc": "Safe and mined cells according to the induced rulebook.",
    },
    "risk_assessment": {
        "tier": 3,
        "args": {},
        "doc": "Exact mine probability per cell plus the lowest risk guess.",
    },
}


# The strongest tool at each tier. Used to measure whether a model reaches for
# the best instrument it has or settles for a weaker one.
STRONGEST_BY_TIER = {
    0: set(),
    1: {"list_frontier"},
    2: {"solve_deterministic", "apply_learned_rules"},
    3: {"risk_assessment"},
}


def strongest_tools(tier: int) -> set:
    available = set(tools_for_tier(tier))
    return STRONGEST_BY_TIER.get(tier, set()) & available


def order_tools(specs: dict, order: str = "default", seed: int = 0) -> dict:
    """Reorder the tool list shown to the model.

    Position in a list is a known confound with small models, so the order the
    tools happen to be declared in should not quietly become part of what the
    tier is measuring. Run the same tier under two orders and the gap tells you
    how much of the result was list position.
    """
    items = list(specs.items())
    if order == "strongest-first":
        items.sort(key=lambda kv: (-kv[1]["tier"], kv[0]))
    elif order == "weakest-first":
        items.sort(key=lambda kv: (kv[1]["tier"], kv[0]))
    elif order == "shuffle":
        import random

        random.Random(seed).shuffle(items)
    elif order != "default":
        raise ValueError(f"unknown tool order '{order}'")
    return dict(items)


def tools_for_tier(tier: int, order: str = "default", seed: int = 0) -> dict:
    out = {k: v for k, v in TOOL_SPECS.items() if v["tier"] <= tier}
    if _RULEBOOK is None:
        out.pop("apply_learned_rules", None)
    return order_tools(out, order, seed)


def dispatch(board: Board, name: str, args: dict, tier: int) -> dict:
    if name not in tools_for_tier(tier):
        return {"error": f"tool '{name}' is not available at tier {tier}"}
    try:
        if name == "describe_cell":
            return tool_describe_cell(board, int(args["x"]), int(args["y"]))
        if name == "list_frontier":
            return tool_list_frontier(board)
        if name == "solve_deterministic":
            return tool_solve_deterministic(board)
        if name == "apply_learned_rules":
            return tool_apply_learned_rules(board)
        if name == "risk_assessment":
            return tool_risk_assessment(board)
    except (KeyError, TypeError, ValueError) as exc:
        return {"error": f"bad arguments for {name}: {exc}"}
    return {"error": f"unknown tool '{name}'"}
