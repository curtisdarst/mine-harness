"""Game loop."""

from __future__ import annotations

import time

from .engine import Board, LOST, PLAYING, WON
from .render import Renderer
from .solver import solve
from .verify import INVALID, GameRecord, MoveRecord, classify

MAX_MOVES_FACTOR = 3

# Attempts allowed within a single move before it is scored INVALID.
DEFAULT_MAX_RETRIES = 3
# Consecutive INVALID moves before the game is abandoned as stuck. Without
# this a model that cannot produce a legal move burns the entire move cap
# regenerating the same rejected action.
STUCK_LIMIT = 4


def play_game(
    agent,
    width: int = 9,
    height: int = 9,
    n_mines: int = 10,
    seed: int = 0,
    tier: int = 2,
    watch: bool = False,
    delay: float = 0.0,
    color: bool = True,
    first_click: tuple[int, int] | None = None,
    bc=None,
    panel_id: str | None = None,
    board=None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    on_move=None,
) -> GameRecord:
    # Either backend works here. The engine is the default because it is fast
    # and reproducible. A WebBoard drives a real Minesweeper page instead, and
    # nothing below this line changes.
    if board is None:
        board = Board(width, height, n_mines, seed)
    width, height, n_mines = board.width, board.height, board.n_mines
    game = GameRecord(
        model=getattr(agent, "name", str(agent)),
        tier=tier,
        seed=seed,
        width=width,
        height=height,
        n_mines=n_mines,
    )
    rend = Renderer(color=color)
    started = time.time()

    pid = panel_id or f"{game.model}|t{tier}"
    if bc:
        bc.register(pid, game.model, tier, seed)

    # A fixed opening keeps every model on the identical board. Without this,
    # a model that happens to open in a corner gets an easier game and the
    # comparison is worthless.
    fx, fy = first_click or (width // 2, height // 2)
    board.reveal(fx, fy)
    if watch:
        print(f"\nopening click ({fx},{fy}), seed {seed}, tier {tier}")
        print(rend.board(board, solve(board)))
    if bc:
        bc.push_board(pid, board, solve(board), (fx, fy))
        bc.push_feed(pid, "action", f"opening click ({fx},{fy})")
        bc.snapshot()   # move 0, so merged replays line up from the first frame

    max_moves = width * height * MAX_MOVES_FACTOR
    n = 0
    consecutive_invalid = 0
    while board.status == PLAYING and n < max_moves:
        n += 1
        before = board.clone_public()
        if bc:
            bc.push_feed(pid, "think", "thinking about move %d" % n)

        # Retry inside the move, telling the agent why the attempt failed. An
        # illegal move is still a failure and still gets counted, but it no
        # longer costs the whole game to a loop.
        feedback = ""
        retries = 0
        tool_calls = 0
        tools_used: list[str] = []
        tried: list[str] = []

        while True:
            try:
                action, calls, usage = agent.act(board, tier, feedback)
            except TypeError:
                # Agents written against the older two-argument signature.
                action, calls, usage = agent.act(board, tier)
            except Exception as exc:  # a dead model should not kill the batch
                action, calls, usage = {"error": str(exc)}, 0, {}

            tool_calls += calls
            tools_used.extend(usage.get("tools", []) or [])
            game.prompt_tokens += usage.get("prompt", 0)
            game.completion_tokens += usage.get("completion", 0)

            kind = action.get("action")
            cell = None
            error = action.get("error", "")
            hit_mine = False

            if kind in ("reveal", "flag") and "x" in action and "y" in action:
                try:
                    cell = (int(action["x"]), int(action["y"]))
                except (TypeError, ValueError):
                    error = (
                        f"non-integer coordinates "
                        f"{action.get('x')},{action.get('y')}"
                    )
            elif not error:
                error = f"unrecognized action {action!r}"

            if cell and not error:
                res = board.reveal(*cell) if kind == "reveal" else board.flag(*cell)
                if not res.get("ok"):
                    error = res.get("error", "rejected")
                    cell_for_class = None
                else:
                    hit_mine = res.get("hit_mine", False)
                    cell_for_class = cell
            else:
                cell_for_class = None

            if not error or retries >= max_retries:
                break

            retries += 1
            if cell:
                tried.append(f"({cell[0]},{cell[1]})")
            feedback = error
            if tried:
                feedback += f" Already refused this turn: {', '.join(tried)}."
            if bc:
                bc.push_feed(pid, "error", f"retry {retries}: {error}")

        cls, proven_available, risk, method = classify(
            before, kind or "none", cell_for_class, hit_mine, error
        )
        rec = MoveRecord(
            n=n,
            action=kind or "none",
            cell=cell,
            classification=cls,
            hit_mine=hit_mine,
            proven_safe_available=proven_available,
            risk=risk,
            solver_method=method,
            tool_calls=tool_calls,
            reason=str(action.get("reason", ""))[:120],
            error=error,
            retries=retries,
            tools_used=tools_used,
        )
        game.moves.append(rec)

        if cls == INVALID:
            consecutive_invalid += 1
        else:
            consecutive_invalid = 0

        if consecutive_invalid >= STUCK_LIMIT:
            # Report it rather than grinding to the move cap. A stuck game is
            # a real outcome and belongs in the results, not hidden in a
            # timeout.
            if bc:
                bc.push_feed(
                    pid, "error",
                    f"abandoned after {STUCK_LIMIT} consecutive illegal moves",
                )
            game.result = "stuck"
            break

        if bc:
            bc.push_board(pid, board, solve(board), cell)
            bc.push_move(pid, rec)
            bc.push_feed(
                pid,
                "verdict",
                f"{kind or 'none'} {cell if cell else ''}".strip(),
                {
                    "classification": cls,
                    "reason": rec.reason,
                    "risk": rec.risk,
                    "tool_calls": tool_calls,
                    "error": error,
                },
            )
            from .tools import strongest_tools, tools_for_tier

            unused = game.strongest_tool_unused_rate()
            bc.push_stats(pid, {
                "moves": n,
                "cleared": len(board.revealed_cells()),
                "hidden": len(board.hidden_cells()),
                "mines_remaining": board.mines_remaining(),
                "tokens": game.completion_tokens,
                "elapsed": round(time.time() - started, 1),
                "tps": round(game.completion_tokens / max(0.001, time.time() - started), 1),
                "retries": sum(m.retries for m in game.moves),
                # Tool selection, live. Whether the model reaches for the best
                # instrument it has is not visible in a win rate, and it is
                # the thing worth watching on camera.
                "tool_counts": game.tool_counts(),
                "tools_listed": list(tools_for_tier(tier)),
                "strongest": sorted(strongest_tools(tier)),
                "strongest_unused": None if unused != unused else round(unused, 3),
                "last_move_tools": rec.tools_used,
            })

        if on_move:
            on_move(game, rec, board)

        if watch:
            print()
            print(rend.move_line(rec))
            print(rend.board(board, solve(board), highlight=cell))
            if delay:
                time.sleep(delay)

    if game.result != "stuck":
        game.result = board.status if board.status != PLAYING else "abandoned"
    game.cells_cleared = len(board.revealed_cells())
    game.seconds = time.time() - started

    if bc:
        from .tools import strongest_tools, tools_for_tier

        bc.push_board(pid, board, solve(board), None)
        # The end-of-game summary would otherwise replace the live telemetry
        # and blank the tool panel on the final frame, which is the frame that
        # ends up in the screenshot.
        final = dict(game.summary())
        final.update({
            "cleared": game.cells_cleared,
            "tools_listed": list(tools_for_tier(tier)),
            "strongest": sorted(strongest_tools(tier)),
            "strongest_unused": (
                None
                if game.strongest_tool_unused_rate() != game.strongest_tool_unused_rate()
                else round(game.strongest_tool_unused_rate(), 3)
            ),
            "tps": round(
                game.completion_tokens / max(0.001, time.time() - started), 1
            ),
            "elapsed": round(time.time() - started, 1),
            "last_move_tools": [],
        })
        bc.finish(pid, game.result, final)

    if watch:
        print()
        print(rend.result(game))
    return game
