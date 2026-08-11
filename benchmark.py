"""Run the model by tier matrix and write results.

  python benchmark.py --models solver random llama3.2:3b qwen2.5:7b --tiers 0 1 2 3 --games 20

Every model plays the identical seeds from the identical opening click, so a
difference in the table is a difference in play, not in luck. Output is a CSV
of per-game rows plus a printed summary table.

The table is the deliverable. One row per model and tier, and the reader can
see for themselves where the win rate jumps.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from mineharness.agent import build_agent
from mineharness.runner import play_game

DIFFICULTY = {
    "beginner": (9, 9, 10),
    "intermediate": (16, 16, 40),
    "expert": (30, 16, 99),
}


def mean(xs):
    xs = [x for x in xs if x is not None and x == x]
    return sum(xs) / len(xs) if xs else float("nan")


def _safe_name(s: str) -> str:
    """Model names contain ':' (e.g. llama3.2:3b), illegal in Windows filenames."""
    return s.replace(":", "_").replace("/", "_")


def summarize(summaries: list[dict]) -> dict:
    """Aggregate a cell's per-game summary dicts into one row.

    Takes GameRecord.summary() dicts rather than GameRecord objects so that
    games loaded from a --resume checkpoint (plain JSON on disk) aggregate
    the same way as games just played.
    """
    n = len(summaries)
    losses = [s for s in summaries if s["result"] == "lost"]
    return {
        "games": n,
        "win_rate": sum(s["result"] == "won" for s in summaries) / n,
        "stuck_rate": sum(s["result"] == "stuck" for s in summaries) / n,
        "abandoned_rate": sum(s["result"] == "abandoned" for s in summaries) / n,
        "avoidable_loss_rate": sum(bool(s["avoidable_loss"]) for s in summaries) / n,
        "avoidable_share_of_losses": (
            sum(bool(s["avoidable_loss"]) for s in losses) / len(losses)
            if losses else 0.0
        ),
        "determined_move_rate": mean([s["determined_move_rate"] for s in summaries]),
        "invalid_rate": mean([s["invalid_rate"] for s in summaries]),
        "strongest_tool_unused": mean(
            [s["strongest_tool_unused_rate"] for s in summaries]
        ),
        # Revealing a cell the tool had just named as a mine. Distinct from a
        # bad guess: the answer was on screen and got misread.
        "blunder_rate": sum(
            1 for s in summaries if s.get("BLUNDER", 0)
        ) / n,
        "no_tool_rate": mean([s["no_tool_rate"] for s in summaries]),
        "avg_cells_cleared": mean([s["cells_cleared"] for s in summaries]),
        "avg_moves": mean([s["moves"] for s in summaries]),
        "avg_completion_tokens": mean([s["completion_tokens"] for s in summaries]),
        "tokens_per_win": (
            sum(s["completion_tokens"] for s in summaries)
            / max(1, sum(s["result"] == "won" for s in summaries))
        ),
        "avg_seconds": mean([s["seconds"] for s in summaries]),
    }


def tool_totals(summaries: list[dict]) -> dict:
    out: dict[str, int] = {}
    for s in summaries:
        for k, v in s.get("tool_counts", {}).items():
            out[k] = out.get(k, 0) + v
    return out


def print_tool_usage(rows: list[dict]) -> None:
    names = sorted({k for r in rows for k in r.get("tools", {})})
    if not names:
        return
    print("\ntool calls (which instrument the model actually reached for)")
    head = f"  {'model':<22} {'tier':<5} " + "  ".join(f"{n[:18]:<18}" for n in names)
    print(head)
    print("  " + "-" * (len(head) - 2))
    for r in rows:
        counts = r.get("tools", {})
        total = sum(counts.values()) or 1
        cells = "  ".join(
            f"{counts.get(n, 0):>5} ({counts.get(n, 0) / total:>4.0%})".ljust(18)
            for n in names
        )
        print(f"  {str(r['model'])[:22]:<22} {r['tier']:<5} {cells}")


def print_table(rows: list[dict]) -> None:
    cols = [
        ("model", 22, "s"),
        ("tier", 5, "d"),
        ("win_rate", 9, "%"),
        ("avoidable_loss_rate", 10, "%"),
        ("determined_move_rate", 11, "%"),
        ("invalid_rate", 8, "%"),
        ("stuck_rate", 7, "%"),
        ("abandoned_rate", 10, "%"),
        ("strongest_tool_unused", 10, "%"),
        ("blunder_rate", 8, "%"),
        ("avg_cells_cleared", 9, ".1f"),
        ("avg_completion_tokens", 10, ".0f"),
        ("avg_seconds", 8, ".1f"),
    ]
    header = "  ".join(f"{name[:width]:<{width}}" for name, width, _ in cols)
    print("\n" + header)
    print("-" * len(header))
    for r in rows:
        cells = []
        for name, width, fmt in cols:
            v = r.get(name)
            if fmt == "%":
                s = "n/a" if v != v else f"{v:.0%}"
            elif fmt == "s":
                s = str(v)[:width]
            elif fmt == "d":
                s = str(v)
            else:
                s = "n/a" if v != v else format(v, fmt)
            cells.append(f"{s:<{width}}")
        print("  ".join(cells))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["solver", "random"])
    p.add_argument("--tiers", nargs="+", type=int, default=[0, 1, 2, 3])
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--start-seed", type=int, default=0)
    p.add_argument("--difficulty", default="beginner", choices=list(DIFFICULTY))
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tool-calls", type=int, default=3)
    p.add_argument("--num-ctx", type=int, default=8192)
    p.add_argument("--rulebook", help="expose an induced rulebook as a tier 2 tool")
    p.add_argument(
        "--tool-order", default="default",
        choices=["default", "strongest-first", "weakest-first", "shuffle"],
        help="order tools are listed in the prompt; run twice to measure "
             "how much of a tier result is list position",
    )
    p.add_argument(
        "--tool-output", default="lists", choices=["lists", "explicit"],
        help="field names in proof-tool output; 'explicit' states the "
             "consequence of each list",
    )
    p.add_argument("--host", default="http://localhost:11434/api/chat")
    p.add_argument("--out", default="results")
    p.add_argument(
        "--resume", action="store_true",
        help="skip games already checkpointed in --out and continue an "
             "interrupted run instead of starting over",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="print the exact prompt the model would see, then exit",
    )
    a = p.parse_args()

    from mineharness.tools import set_tool_output
    set_tool_output(a.tool_output)

    if a.rulebook:
        from mineharness.tools import set_rulebook
        n = set_rulebook(a.rulebook)
        print(f"loaded {n} induced rules from {a.rulebook}")

    w, h, m = DIFFICULTY[a.difficulty]

    # Echo the configuration and the tool order the model will actually see.
    # A flag that silently did nothing is worse than one that errored.
    from mineharness.tools import strongest_tools, tools_for_tier

    print("=" * 74)
    print(f"  models      {' '.join(a.models)}")
    print(f"  tiers       {a.tiers}")
    print(f"  games       {a.games} seeds, starting at {a.start_seed}")
    print(f"  board       {a.difficulty} {w}x{h}, {m} mines")
    print(f"  tool order  {a.tool_order}")
    print(f"  tool output {a.tool_output}")
    if a.resume:
        print(f"  resume      on, checkpoints read from {a.out}")
    for t in sorted(set(a.tiers)):
        listed = list(tools_for_tier(t, a.tool_order))
        best = strongest_tools(t)
        print(f"    tier {t}   {listed if listed else 'no tools'}")
        if best:
            pos = [i for i, n in enumerate(listed) if n in best]
            print(f"             strongest = {sorted(best)}, "
                  f"listed at position {pos[0] + 1} of {len(listed)}")
    print("=" * 74)

    if a.dry_run:
        from mineharness.agent import OllamaAgent

        model = next((x for x in a.models if x not in ("solver", "random")), None)
        if model:
            agent = OllamaAgent(model, tool_order=a.tool_order)
            for t in sorted(set(a.tiers)):
                print(f"\n--- system prompt at tier {t} ---")
                print(agent._system(t))
        print("\ndry run, no games played")
        return

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(range(a.start_seed, a.start_seed + a.games))

    rows = []
    per_game_rows = []

    for model in a.models:
        # Baselines ignore tiers, so run them once and label the row.
        tiers = [3] if model in ("solver", "random") else a.tiers
        for tier in tiers:
            kwargs = {}
            if model not in ("solver", "random"):
                kwargs = dict(
                    temperature=a.temperature,
                    max_tool_calls=a.max_tool_calls,
                    num_ctx=a.num_ctx,
                    host=a.host,
                    tool_order=a.tool_order,
                )
            ckpt_path = out_dir / (
                f"checkpoint_{_safe_name(model)}_t{tier}_{a.difficulty}"
                f"_{a.tool_order}_{a.tool_output}.jsonl"
            )
            done_by_seed = {}
            if a.resume and ckpt_path.exists():
                with open(ckpt_path) as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            d = json.loads(line)
                            done_by_seed[d["seed"]] = d

            print(f"\n{model}  tier {tier}")
            n_done = sum(1 for s in seeds if s in done_by_seed)
            if n_done:
                print(f"  resuming: {n_done}/{len(seeds)} games already checkpointed")

            # "a" preserves a resumed run's prior games; "w" starts the cell
            # fresh so a non-resumed rerun doesn't inherit a stale checkpoint.
            ckpt_f = open(ckpt_path, "a" if a.resume else "w", newline="")

            summaries = []
            cell_started = time.time()
            fresh_total = len(seeds) - n_done
            fresh_done = 0

            for i, seed in enumerate(seeds, 1):
                if seed in done_by_seed:
                    summ = done_by_seed[seed]
                    resumed = True
                else:
                    agent = build_agent(model, seed=seed, **kwargs)
                    game_started = time.time()

                    def heartbeat(g, rec, board, _i=i):
                        # Printed on stdout with a full newline. Carriage-return
                        # progress on stderr is frequently invisible in PowerShell,
                        # which makes a slow run look like a hung one.
                        if rec.n == 1 or rec.n % 5 == 0:
                            print(
                                f"    game {_i}/{len(seeds)}  move {rec.n:>3}  "
                                f"{rec.classification:<16} "
                                f"{time.time() - game_started:>5.0f}s",
                                flush=True,
                            )

                    g = play_game(
                        agent, w, h, m, seed=seed, tier=tier, watch=False,
                        color=False, on_move=heartbeat,
                    )
                    summ = g.summary()
                    # Written and flushed per game, so a crash mid-cell loses
                    # at most the game in flight, not the whole cell.
                    ckpt_f.write(json.dumps(summ) + "\n")
                    ckpt_f.flush()
                    fresh_done += 1
                    resumed = False

                summaries.append(summ)
                per_game_rows.append(summ)

                wins = sum(s["result"] == "won" for s in summaries)
                if resumed:
                    eta_str = "resumed"
                else:
                    elapsed = time.time() - cell_started
                    eta = (elapsed / fresh_done) * (fresh_total - fresh_done)
                    eta_str = f"eta {eta / 60:.0f}m"
                print(
                    f"  game {i}/{len(seeds)}  {summ['result']:<7} "
                    f"moves {summ['moves']:>3}  "
                    f"tools {summ.get('tool_counts') or 'none'}  "
                    f"{summ['seconds']:>5.0f}s   "
                    f"[{wins}/{i} won, {eta_str}]",
                    flush=True,
                )

            ckpt_f.close()
            row = {"model": model, "tier": tier, **summarize(summaries)}
            row["tools"] = tool_totals(summaries)
            rows.append(row)

    stem = f"{a.difficulty}_{a.games}g"
    flat = []
    for r in rows:
        d = {k: v for k, v in r.items() if k != "tools"}
        for name, count in r.get("tools", {}).items():
            d[f"tool_{name}"] = count
        flat.append(d)
    fields = sorted({k for d in flat for k in d}, key=lambda k: (k.startswith("tool_"), k))
    with open(out_dir / f"summary_{stem}.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(flat)

    if per_game_rows:
        keys = sorted({k for r in per_game_rows for k in r})
        with open(out_dir / f"games_{stem}.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(per_game_rows)

    with open(out_dir / f"summary_{stem}.json", "w") as f:
        json.dump(rows, f, indent=2)

    print_table(rows)
    print_tool_usage(rows)
    print(f"\nwrote {out_dir / f'summary_{stem}.csv'}")


if __name__ == "__main__":
    main()
