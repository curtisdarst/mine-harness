"""Induce Minesweeper rules with a local model.

Root-level CLI. Named induce.py rather than learn.py so it cannot collide with
mineharness/learn.py, which is the module this imports from.

  python induce.py --model qwen2.5:7b-instruct-q4_K_M --iterations 15
  python induce.py --demo                      # scripted proposer, no model needed
  python induce.py --inspect rulebook.json     # read what it wrote

The output that matters is the coverage curve in results/learn_history.csv.
Plot book_test against iteration and you have the chart for the episode.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from mineharness.learn import OllamaProposer, ScriptedProposer, run_loop
from mineharness.positions import generate, load, save
from mineharness.rules import Rulebook

DEMO_CANDIDATES = [
    # A plausible first attempt that is unsound. The loop should reject it and
    # feed the reason back.
    '''
def rule(view):
    return {"safe": [c for c in view["hidden"]], "mines": []}
''',
    # The trivial rules.
    '''
def rule(view):
    safe, mines = [], []
    for con in view["constraints"]:
        cells = [tuple(c) for c in con["cells"]]
        if con["value"] == 0:
            safe.extend(cells)
        elif con["value"] == len(cells):
            mines.extend(cells)
    return {"safe": safe, "mines": mines}
''',
    # Restating what the book already has. Should be rejected on novelty.
    '''
def rule(view):
    out = []
    for con in view["constraints"]:
        if con["value"] == 0:
            out.extend(tuple(c) for c in con["cells"])
    return {"safe": out, "mines": []}
''',
    # Subset rules.
    '''
def rule(view):
    safe, mines = [], []
    cons = [(frozenset(tuple(c) for c in con["cells"]), con["value"])
            for con in view["constraints"]]
    for a_cells, a_val in cons:
        for b_cells, b_val in cons:
            if a_cells < b_cells:
                diff = b_cells - a_cells
                dval = b_val - a_val
                if dval == 0:
                    safe.extend(diff)
                elif dval == len(diff):
                    mines.extend(diff)
    return {"safe": safe, "mines": mines}
''',
    # Global mine counting, which the hand-written solver only gets via
    # enumeration weighting.
    '''
def rule(view):
    hidden = [tuple(c) for c in view["hidden"]]
    left = view["mines_remaining"]
    if left == 0:
        return {"safe": hidden, "mines": []}
    if left == len(hidden):
        return {"safe": [], "mines": hidden}
    return {"safe": [], "mines": []}
''',
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", help="ollama model that writes the rules")
    p.add_argument("--demo", action="store_true",
                   help="run with a scripted proposer, no model required")
    p.add_argument("--inspect", help="print the rules in a saved rulebook")
    p.add_argument("--iterations", type=int, default=12)
    p.add_argument("--train", type=int, default=800)
    p.add_argument("--test", type=int, default=400)
    p.add_argument("--bank", help="reuse a saved position bank")
    p.add_argument("--save-bank", help="write the generated bank here")
    p.add_argument("--rulebook", default="rulebook.json")
    p.add_argument("--resume", action="store_true", help="continue an existing rulebook")
    p.add_argument("--min-novelty", type=float, default=0.01)
    p.add_argument("--examples", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--num-ctx", type=int, default=8192)
    p.add_argument("--host", default="http://localhost:11434/api/chat")
    p.add_argument("--out", default="results")
    a = p.parse_args()

    if a.inspect:
        book = Rulebook.load(a.inspect)
        print(f"{len(book.rules)} rules in {a.inspect}\n")
        for r in book.rules:
            print(f"--- {r.name}  (iteration {r.iteration}, "
                  f"coverage {r.coverage:.1%}, novelty {r.novelty:.1%})")
            print(r.code.strip())
            print()
        return

    if not a.model and not a.demo:
        p.error("pass --model, or --demo to run without one")

    if a.bank:
        print(f"loading positions from {a.bank}")
        bank = load(a.bank)
        train, test = bank[: a.train], bank[a.train : a.train + a.test]
    else:
        print(f"generating {a.train} train and {a.test} held-out positions")
        train = generate(a.train, start_seed=1000)
        # Held-out positions come from a disjoint seed range, so a rule that
        # memorized board shapes rather than logic shows up here.
        test = generate(a.test, start_seed=500000)
        if a.save_bank:
            save(train + test, a.save_bank)
            print(f"  saved to {a.save_bank}")

    book = Rulebook.load(a.rulebook) if (a.resume and Path(a.rulebook).exists()) else Rulebook()
    if book.rules:
        print(f"resuming with {len(book.rules)} existing rules")

    proposer = (
        ScriptedProposer(DEMO_CANDIDATES)
        if a.demo
        else OllamaProposer(a.model, a.temperature, a.num_ctx, a.host)
    )

    print(f"\nstarting coverage: train {book.oracle_coverage(train)['coverage']:.1%}  "
          f"test {book.oracle_coverage(test)['coverage']:.1%}\n")

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_path = out_dir / "learn_history.csv"

    def checkpoint(it, bk):
        # Written every iteration. A loop that dies at iteration nine should
        # not cost you the eight rules before it.
        bk.save(a.rulebook)
        rows = []
        if hist_path.exists():
            with open(hist_path, newline="") as f:
                rows = list(csv.DictReader(f))
        rows.append({
            "iteration": it.n, "accepted": it.accepted, "rule": it.rule_name,
            "book_train": round(it.book_train, 4), "book_test": round(it.book_test, 4),
            "n_rules": it.n_rules, "candidate_coverage": round(it.coverage, 4),
            "novelty": round(it.novelty, 4), "seconds": round(it.seconds, 1),
            "reason": it.reason[:160],
        })
        with open(hist_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    if hist_path.exists() and not a.resume:
        hist_path.unlink()

    book, history = run_loop(
        proposer, train, test, book=book, iterations=a.iterations,
        min_novelty=a.min_novelty, n_examples=a.examples,
        on_iteration=checkpoint,
    )

    book.save(a.rulebook)
    tr = book.oracle_coverage(train)
    te = book.oracle_coverage(test)
    accepted = sum(1 for h in history if h.accepted)

    print(f"\n{accepted} of {len(history)} candidates accepted, "
          f"{len(book.rules)} rules in the book")
    print(f"final coverage: train {tr['coverage']:.1%}  test {te['coverage']:.1%}")
    print(f"positions where the book finds something: {te['positions_touched']:.1%}")
    print(f"\nrulebook  {a.rulebook}")
    print(f"history   {hist_path}")
    if te["coverage"] < 0.99:
        print(
            f"\n{1 - te['coverage']:.0%} of provable cells remain unfound. Those are "
            "the ones that need full component enumeration rather than a local rule."
        )


if __name__ == "__main__":
    main()
