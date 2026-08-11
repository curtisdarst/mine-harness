"""Stream a run to the browser dashboard, for OBS capture.

Three things you will actually do.

Live, one model. Point OBS at http://127.0.0.1:8765/ as a browser source.

    python stream.py --model llama3.2:3b --tier 2 --seed 42 --log run.jsonl

Race. Same board, same seed, same opening move, several configurations at once.
This is the comparison shot, and it is the reason this project is easier to
film than a Pokemon run. You cannot put four Pokemon playthroughs side by side
and have them mean anything. Four Minesweeper boards on the identical seed are
directly comparable, frame by frame.

    python stream.py --race "llama3.2:3b@0" "llama3.2:3b@2" "qwen2.5:7b@0" "solver@3" --seed 42

Replay. Re-serve a saved log at a controlled pace. Record once, then screen
capture the replay as many times as you want without paying for inference
again, at whatever rhythm the edit needs.

    python stream.py --replay run.jsonl --speed 1.5 --hold 0.7

Local model latency is uneven, so a live capture has four seconds of dead air
in one move and eleven in the next. Replay fixes the pacing without faking the
decisions.
"""

from __future__ import annotations

import argparse
import threading
import time

from mineharness.adapters import make_board
from mineharness.agent import build_agent
from mineharness.broadcast import (
    Broadcaster, MoveBarrier, ReplayBroadcaster, merge_logs, serve,
)
from mineharness.runner import play_game

DIFFICULTY = {
    "beginner": (9, 9, 10),
    "intermediate": (16, 16, 40),
    "expert": (30, 16, 99),
}


def parse_entry(spec: str, default_tier: int) -> tuple[str, int]:
    """'qwen2.5:7b@2' becomes ('qwen2.5:7b', 2). The @ is the tier."""
    if "@" in spec:
        model, _, tier = spec.rpartition("@")
        try:
            return model, int(tier)
        except ValueError:
            pass
    return spec, default_tier


def run_one(bc, model, tier, w, h, m, seed, args, panel_id, barrier=None):
    kwargs = {}
    if model not in ("solver", "random"):
        kwargs = dict(
            temperature=args.temperature,
            max_tool_calls=args.max_tool_calls,
            num_ctx=args.num_ctx,
            host=args.host,
            tool_order=args.tool_order,
            emit=lambda kind, text, meta=None: bc.push_feed(panel_id, kind, text, meta),
        )
    agent = build_agent(model, seed=seed, **kwargs)

    if barrier is not None:
        # Hold at the start of every move until all racers have finished the
        # previous one, so panel N shows move K at the same time everywhere.
        inner = agent.act

        def synced_act(board_, tier_, feedback=""):
            barrier.wait()
            return inner(board_, tier_, feedback)

        agent.act = synced_act

    board = None
    try:
        # Playwright's sync API is per-thread, so each racer builds its own
        # browser inside its own thread rather than sharing one.
        board = (
            make_board(args.backend, w, h, m, seed, headless=args.headless)
            if args.backend == "web" else None
        )
        play_game(
            agent, w, h, m,
            seed=seed, tier=tier, watch=False, color=False,
            bc=bc, panel_id=panel_id, board=board,
        )
    except Exception as exc:
        bc.push_feed(panel_id, "error", f"run stopped: {exc}")
        bc.finish(panel_id, "lost", {"error": str(exc)})
    finally:
        if barrier is not None:
            barrier.leave()
        if board is not None and hasattr(board, "close"):
            board.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="solver")
    p.add_argument("--race", nargs="+", help="entries like model@tier")
    p.add_argument("--replay", help="path to a saved JSONL log")
    p.add_argument(
        "--merge", nargs="+",
        help="stack separately recorded logs into one synced replay log",
    )
    p.add_argument("--merge-out", default="synced.jsonl")
    p.add_argument(
        "--sync", action="store_true",
        help="hold live racers in lockstep at each move",
    )
    p.add_argument("--speed", type=float, default=1.0, help="replay speed multiplier")
    p.add_argument("--hold", type=float, default=0.8, help="seconds per replay frame")
    p.add_argument("--tier", type=int, default=2, choices=[0, 1, 2, 3])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--difficulty", default="beginner", choices=list(DIFFICULTY))
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tool-calls", type=int, default=3)
    p.add_argument("--num-ctx", type=int, default=8192)
    p.add_argument("--rulebook", help="expose an induced rulebook as a tier 2 tool")
    p.add_argument("--tool-order", default="default",
                   choices=["default", "strongest-first", "weakest-first", "shuffle"])
    p.add_argument("--tool-output", default="lists", choices=["lists", "explicit"],
                   help="field names in proof-tool output; 'explicit' states "
                        "the consequence of each list")
    p.add_argument("--host", default="http://localhost:11434/api/chat")
    p.add_argument("--backend", default="engine", choices=["engine", "web"])
    p.add_argument("--headless", action="store_true")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--log", help="write a JSONL log for later replay")
    p.add_argument("--title", default="")
    p.add_argument("--open", action="store_true", help="open a browser window")
    p.add_argument(
        "--pace",
        type=float,
        default=0.0,
        help="seconds to pause after each move in live mode, for watchability",
    )
    args = p.parse_args()

    from mineharness.tools import set_tool_output
    set_tool_output(args.tool_output)

    if args.rulebook:
        from mineharness.tools import set_rulebook
        n = set_rulebook(args.rulebook)
        print(f"loaded {n} induced rules from {args.rulebook}")

    if args.merge:
        n = merge_logs(args.merge, args.merge_out)
        print(f"merged {len(args.merge)} runs into {args.merge_out} ({n} frames)")
        print(f"play it with:  python stream.py --replay {args.merge_out} --hold 0.8")
        return

    if args.replay:
        bc = ReplayBroadcaster(args.replay, speed=args.speed, hold=args.hold)
        serve(bc, port=args.port, open_browser=args.open)
        print(f"replaying {args.replay} at http://127.0.0.1:{args.port}/")
        print(f"{len(bc.frames)} frames, {args.hold / args.speed:.2f}s each")
        print("Ctrl-C to stop")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            return

    w, h, m = DIFFICULTY[args.difficulty]
    entries = (
        [parse_entry(s, args.tier) for s in args.race]
        if args.race
        else [(args.model, args.tier)]
    )
    title = args.title or (
        f"{args.difficulty} · seed {args.seed}"
        + (f" · {len(entries)} runs" if len(entries) > 1 else "")
    )

    bc = Broadcaster(title=title, log_path=args.log)
    serve(bc, port=args.port, open_browser=args.open)
    print(f"dashboard at http://127.0.0.1:{args.port}/")
    print("Add that as an OBS browser source at 1920x1080.")
    if args.log:
        print(f"logging to {args.log} for replay")

    # Register every panel up front so the layout is stable from frame one.
    for model, tier in entries:
        bc.register(f"{model}|t{tier}", model, tier, args.seed)

    # A snapshot poller drives the log. The dashboard polls the same snapshot,
    # so what gets recorded is exactly what was on screen.
    stop = threading.Event()

    def ticker():
        while not stop.is_set():
            bc.snapshot()
            time.sleep(0.35)

    threading.Thread(target=ticker, daemon=True).start()

    print("starting in 3 seconds, get your capture rolling")
    time.sleep(3)

    barrier = MoveBarrier(len(entries)) if (args.sync and len(entries) > 1) else None
    if barrier:
        print("lockstep on, every panel advances together")

    threads = []
    for model, tier in entries:
        pid = f"{model}|t{tier}"
        t = threading.Thread(
            target=run_one,
            args=(bc, model, tier, w, h, m, args.seed, args, pid, barrier),
        )
        t.start()
        threads.append(t)
        time.sleep(0.2)

    for t in threads:
        t.join()

    time.sleep(1.5)
    stop.set()
    bc.snapshot()
    bc.close()
    print("\nrun complete. The dashboard holds the final frame.")
    print("Ctrl-C when you have stopped recording.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
