# CLAUDE.md

Project memory for `ai_minesweeper_v1`. Read this before changing anything.

## What this is

A testbed for one claim: **what you build around a model matters more than the model's size.** A 3B model with a constraint solver behind it should play Minesweeper near the ceiling; a 14B model with nothing should not.

It produces two YouTube episodes for the channel *GenAI Under the Hood*. Every number quoted on camera has to come from a run that actually happened, so measurement integrity outranks convenience everywhere in this codebase.

Origin: a DEF CON 34 AI Village talk by Dr. James Ashworth, who beat Pokémon Fire Red with Gemma 3 12B by building a damage calculator, extracting maps from a decompiled ROM, and writing pathfinding, so the model only made judgment calls.

## Layout

```
run.py           one game, terminal
stream.py        live / race / replay, serves the browser dashboard
benchmark.py     model x tier matrix, writes CSV
induce.py        rule induction CLI  (NOT learn.py, see below)
test_solver.py   solver soundness and probability calibration
test_gate.py     gate verification, four rejection cases
mineharness/
  engine.py      board, seeded mines, safe first click, generate_mines()
  solver.py      trivial rules, subset rules, component enumeration
  tools.py       tier registry, dispatch, output shaping, rulebook tool
  verify.py      per-move classification and game metrics
  agent.py       Ollama client, JSON protocol, normalize_intent(), baselines
  runner.py      game loop, retry logic, stuck detection
  render.py      terminal overlay
  broadcast.py   event bus, HTTP server, replay, merge_logs()
  dashboard.html the broadcast view (OBS browser source, 1920x1080)
  adapters.py    StaticBoard, WebBoard (Playwright), make_board()
  positions.py   position bank, public_view() scrubbing
  sandbox.py     isolated execution of model-written code
  rules.py       the gate, Rulebook, evaluate()
  learn.py       induction loop, proposers, curriculum
  minesweeper_web/index.html   self-hosted clone the agent clicks
```

**Naming trap:** there is a `learn.py` in the package and the root CLI is `induce.py`. They were both `learn.py` once and collided when files were downloaded flat. Do not rename `induce.py` back.

## Invariants

Break these and the project stops measuring what it claims to measure.

1. **The gate grades against the oracle, not the mine layout.** In `rules.py`, `claimed_safe ⊆ oracle_safe`. A rule calling the first hidden cell safe is right ~85% of the time; grading on outcomes would promote it. One violation rejects a rule outright, no partial credit.
2. **`public_view()` carries no path to ground truth.** Plain primitives only. Any leak lets a model write a rule that scores 100%, which looks like a breakthrough for about ten minutes.
3. **Seeds are reproducible across backends.** `generate_mines()` runs in Python and is injected into the web clone before the first click. Seed 42 is the same board in the browser and the engine. Verified: identical 19-move sequence.
4. **Default flag values must not change.** `--tool-order default`, `--tool-output lists`. These exist as A/B knobs; changing the defaults invalidates comparison with earlier runs.
5. **Formatting failures are not reasoning failures.** `parse_json_object()` strips fences, `normalize_intent()` repairs key mix-ups. Scoring those as INVALID would make a 3B look bad at Minesweeper when it is bad at JSON. Report them as separate columns.
6. **`stuck` is a distinct result from `lost`.** A model that cannot emit a legal move has not lost at Minesweeper.

## Measured results

Real, reproducible, safe to quote:

| Claim | Value | From |
|---|---|---|
| Solver soundness | 0 errors in 66,620 proven cells | `test_solver.py` |
| Solver calibration at 50% risk | mines 66.7% of the time, n=27 | `test_solver.py` |
| Solver win rate, beginner | 92–96% | `benchmark.py` |
| Solver win rate, intermediate | 81.5% | `test_baseline` |
| Random agent | 0% win, 96–98% avoidable loss | `benchmark.py` |
| Gate rejects unsound rule | 43 violations | `test_gate.py` |
| Gate rejects lucky guess | 2 violations | `test_gate.py` |
| Gate blocks `import os` | before execution | `test_gate.py` |
| Gate kills infinite loop | on timeout | `test_gate.py` |
| Resubmitted rule | sound, 0.0% novelty, rejected | `test_gate.py` |
| Trivial rules alone | 45.2% of provable cells | `test_gate.py` |
| Trivial + subset | 83.1% train, 82.3% held out | `test_gate.py` |
| Web/engine parity | identical 19-move sequence, seed 42 | verified |

**From a scripted proposer, NOT a model.** These are the ceiling of a two-rule book. Do not attribute them to any model on camera:

| Claim | Value |
|---|---|
| Two-rule book cell coverage | 79.3% train, 79.1% held out |
| Two-rule book win rate, 100 games | 96% |
| Moments silent while oracle knew | 0.8% |
| Losses caused by that gap | 0 |

That last block is the most interesting finding in the project: **coverage counts cells, but a game needs one determined move at a time.** 79% cell coverage cost zero games. Cell coverage was the wrong metric by two orders of magnitude.

**Tool-order A/B**, `llama3.2:3b` tier 2, 15 games each, default vs `strongest-first`:

| Claim | Default order | Strongest-first |
|---|---|---|
| Win rate | 0% | 0% |
| `strongest_tool_unused` | 90% | 65% |
| `determined_move_rate` | 15% | 39% |
| `blunder_rate` | 73% | 60% |

Win rate does not move on reordering alone, so the tier win-rate numbers below carry no list-position caveat. Tool-selection and blunder-rate numbers do: putting the strongest tool first roughly quintuples how often the model reaches for it.

**First results against a real LLM**, `benchmark.py` overnight matrix, `--out results-matrix` / `results-matrix-14b`, 10 games/cell, default tool order:

| Claim | Value |
|---|---|
| `llama3.2:3b` win rate, tiers 0–3 | 0% (0/40 games) |
| `qwen2.5:7b-instruct` win rate, tiers 0–3 | 0% (0/40 games) |
| `qwen2.5:14b` win rate, tier 0 (no tools) | 0% |
| `qwen2.5:14b` win rate, tier 2 (proof tools) | 30% (3/10 games) |

The tier 0 → tier 2 jump for `qwen2.5:14b` is the first tier jump this project has produced from a real model: `invalid_rate` and `stuck_rate` both drop to 0%, `strongest_tool_unused` drops to 0%, `determined_move_rate` rises to 94%. Neither smaller model won a single game at any tier. n=10 per cell, roughly ±15 points of noise on a win rate; say "ten seeds" on camera. This complicates the project's headline claim more than it confirms it: the proof tool alone did not lift the 3B or 7B model to a single win, only the 14B model converted it into wins. Worth addressing directly on camera rather than around.

Both video scripts are still full of `[FILL]` slots.

## Failure modes observed live

Three distinct ones, from `llama3.2:3b` at tier 2, each separately measurable:

1. **Tool selection.** Called `list_frontier` 19 times, `solve_deterministic` zero times, then guessed. Metric: `strongest_tool_unused_rate`. Likely confounded by list position, since the strongest tool is listed third of three by default. Hence `--tool-order`.
2. **Misreading tool output.** Called the solver, got safe and mine lists, revealed a cell from the mines list. Classification `BLUNDER`, risk 1.00. Metric: `blunder_rate`. Hence `--tool-output explicit`.
3. **Malformed protocol.** Tool name under the `action` key. Repaired by `normalize_intent()`, not scored as a reasoning failure.

## Next steps, in order

Done: tree verified, `--resume` added to `benchmark.py` (per-game checkpointing, `checkpoint_<model>_t<tier>_<difficulty>_<order>_<output>.jsonl` in `--out`), the tool-order A/B, and the overnight matrix. Results for all four are in Measured results above.

**1. Fill the episode 1 script.** `multistep-video-script.md`, which has a table mapping every `[FILL]` slot. The 3B/7B-vs-14B result complicates the "harness over size" thesis; the script needs to address that rather than smooth over it.

**2. Run real rule induction.** `python induce.py --model qwen2.5:7b-instruct-q4_K_M --iterations 20`. Open question worth answering on camera: does any local model derive component enumeration? Prediction is no.

**3. Build a visual layer for the induction loop.** It currently has none, only a CSV and terminal output. Episode 2's centerpiece chart (coverage climbing as rules are accepted, candidate code streaming in, gate verdicts) is not filmable yet. This is the largest remaining build.

## Hardware constraints

RTX 5060, 8GB VRAM, Windows, PowerShell. Four models cannot run concurrently; Ollama swaps and tokens/sec becomes meaningless. Record race panels **sequentially** with `--log`, then `stream.py --merge` to align them by move number. `--sync` lockstep is only for separate machines or CPU models.

`resource` is POSIX-only, so `sandbox.py` has no CPU or memory cap on Windows; the subprocess timeout is the only backstop.

## Conventions

Zero dependencies outside the standard library, except Playwright, which is optional and only for `--backend web`. Keep it that way.

Comments explain **why**, not what, and go on non-obvious decisions only.

For prose in READMEs, docs, and scripts: no em dashes, no "it's not just X, it's Y", no three-item parallel constructions used as filler, no "let's dive in", no closing summary that restates what was said. Plain declaratives. Numbers over adjectives.

Never present a number as measured unless a run produced it. If something is a prediction or comes from a scripted stand-in, label it in the same sentence.

## Deliverables outside the repo

- `multistep-video-script.md` — episode 1, ~21 min, three multi-step failure modes plus output contracts
- `rule-induction-script.md` — episode 2, ~20 min, the gate and the coverage-vs-availability reveal

Both have a "before you record" table separating measured facts from `[FILL]` slots.
