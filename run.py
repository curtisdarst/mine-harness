"""Play one watchable game.

  python run.py --model qwen2.5:7b --tier 2 --seed 42 --watch
  python run.py --model solver --tier 3 --seed 42 --watch
"""
import argparse
from mineharness.adapters import make_board
from mineharness.agent import build_agent
from mineharness.runner import play_game

DIFFICULTY = {
    "beginner": (9, 9, 10),
    "intermediate": (16, 16, 40),
    "expert": (30, 16, 99),
}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="solver", help="ollama model, or 'solver'/'random'")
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
    p.add_argument("--delay", type=float, default=0.0)
    p.add_argument("--backend", default="engine", choices=["engine", "web"])
    p.add_argument("--headless", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--no-color", action="store_true")
    a = p.parse_args()

    from mineharness.tools import set_tool_output
    set_tool_output(a.tool_output)

    if a.rulebook:
        from mineharness.tools import set_rulebook
        n = set_rulebook(a.rulebook)
        print(f"loaded {n} induced rules from {a.rulebook}")

    w, h, m = DIFFICULTY[a.difficulty]
    kwargs = {}
    if a.model not in ("solver", "random"):
        kwargs = dict(
            temperature=a.temperature,
            max_tool_calls=a.max_tool_calls,
            num_ctx=a.num_ctx,
            host=a.host,
            tool_order=a.tool_order,
        )
    agent = build_agent(a.model, seed=a.seed, **kwargs)
    board = make_board(a.backend, w, h, m, a.seed, headless=a.headless)
    try:
        play_game(
            agent, w, h, m,
            seed=a.seed, tier=a.tier,
            watch=not a.quiet, delay=a.delay, color=not a.no_color,
            board=board,
        )
    finally:
        if hasattr(board, "close"):
            board.close()

if __name__ == "__main__":
    main()
