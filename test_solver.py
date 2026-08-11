"""Correctness checks. The solver must never call a mine safe."""
import random
from mineharness.engine import Board, HIDDEN, LOST, PLAYING, WON
from mineharness.solver import solve
from mineharness.agent import SolverAgent
from mineharness.runner import play_game

def soundness(n_games=300, w=9, h=9, m=10):
    """Every cell the solver proves safe must actually be safe, and vice versa."""
    bad = 0
    checked = 0
    for seed in range(n_games):
        b = Board(w, h, m, seed)
        b.reveal(w // 2, h // 2)
        agent = SolverAgent(seed)
        steps = 0
        while b.status == PLAYING and steps < w * h * 2:
            steps += 1
            sol = solve(b)
            for c in sol.safe:
                checked += 1
                if c in b.mines:
                    bad += 1
                    print("UNSOUND: called mine safe", c, "seed", seed)
            for c in sol.mines:
                checked += 1
                if c not in b.mines:
                    bad += 1
                    print("UNSOUND: called safe cell a mine", c, "seed", seed)
            a, _, _ = agent.act(b, 3)
            if a["action"] == "reveal":
                b.reveal(a["x"], a["y"])
            else:
                b.flag(a["x"], a["y"])
    return bad, checked

bad, checked = soundness()
print(f"soundness: {bad} violations out of {checked} proven cells")

# Probability calibration: over many guesses, observed mine rate should track
# the predicted risk.
random.seed(0)
buckets = {}
for seed in range(400):
    b = Board(9, 9, 10, seed)
    b.reveal(4, 4)
    steps = 0
    while b.status == PLAYING and steps < 200:
        steps += 1
        sol = solve(b)
        if sol.safe:
            b.reveal(*sol.safe[0]); continue
        if sol.mines:
            b.flag(*sol.mines[0]); continue
        g = sol.best_guess
        if g is None: break
        key = round(sol.best_guess_risk, 1)
        hit = g in b.mines
        e = buckets.setdefault(key, [0, 0])
        e[0] += 1; e[1] += int(hit)
        b.reveal(*g)
print("\npredicted risk -> observed mine rate (n)")
for k in sorted(buckets):
    n, hits = buckets[k]
    if n >= 15:
        print(f"  {k:.1f} -> {hits/n:.2f}  (n={n})")
