# mineharness

A testbed for the claim that tooling matters more than model size.

A 3B model cannot play Minesweeper. A 3B model with a constraint solver behind it plays at 90 percent of the ceiling. This repo lets you produce that result yourself, on 8GB of VRAM, with numbers instead of vibes.

## The framework

Any domain that teaches this lesson well has four properties. Test a candidate domain against all four before you build anything.

**1. Familiar.** The learner already knows the rules. No one should be learning the domain and the AI concept at the same time. If you have to explain the domain for five minutes, the audience is gone before the lesson starts.

**2. Deterministic underneath.** There is an exact algorithm sitting inside the problem that a model would otherwise approximate by reasoning. This is the part you move into a tool. If everything in the domain is a judgment call, you have nothing to build and no way to prove the tool helped.

**3. Verifiable state.** You can check what the model believes against what is true, at every step. Without this you get a win rate and nothing else, and a win rate cannot tell you whether the tool worked or the model got lucky.

**4. Watchable.** Progress and failure are visible in real time. The learner has to see the model make a bad move and understand why it was bad, in the moment.

Minesweeper hits all four. So do NetHack, Sudoku, Z-machine text adventures, and a simulated ticket queue. Chess fails property 1 for most audiences and property 4 for all of them.

### Where Minesweeper lands

| Property | Minesweeper |
|---|---|
| Familiar | Shipped with Windows for 20 years |
| Deterministic underneath | Constraint satisfaction, solvable exactly |
| Verifiable state | Full mine layout known to the referee, hidden from the model |
| Watchable | Grid updates per move, loss is a single visible cell |

The deterministic core is the important one. Every number on the board is a constraint saying "exactly N of these hidden cells are mines." Collect the constraints, and cells that are mines in zero valid solutions are provably safe. That proof is exact, so a model reasoning about it is a model doing arithmetic badly.

## The tier ladder

Tiers are cumulative. Each one removes a specific job from the model.

| Tier | Name | What the model gets | Job removed |
|---|---|---|---|
| T0 | no tools | The ASCII grid | nothing |
| T1 | perception | Neighbor breakdowns, frontier list | counting diagonals in text |
| T2 | proof | Provably safe and provably mined cells | constraint reasoning |
| T3 | risk and policy | Exact probabilities, suggested guess, stage objectives | guess selection and prioritizing |

T1 is the control. It gives the model no information it could not derive from the grid, only in a form it does not have to parse. If a model jumps from T0 to T1, the failure was perception, not reasoning, and that distinction is the whole lesson.

T2 is the damage calculator. T3 adds full component enumeration, so it proves strictly more than T2 does, and it also answers the question T2 refuses to answer, which is what to do when nothing is provable.

## The metrics

Win rate is the headline number and the least informative one. These are the ones that explain it.

**avoidable_loss_rate.** Games lost while a provably safe cell was sitting on the board. This is not bad luck. It is the model ignoring a cell it could have taken, and it is the number that collapses when you turn on T2.

**determined_move_rate.** Of the moves where a proven safe cell existed, how often the model took one. This measures whether the model uses the tool it was given. A model can have the solver available and still guess, and this catches it.

**invalid_rate.** Malformed JSON, illegal coordinates, moves on revealed cells. Small models fail here constantly and it has nothing to do with Minesweeper. Report it separately or you will attribute a protocol failure to reasoning.

**tokens_per_win.** The cost axis. The DEF CON talk's comparison point was $20,000 in tokens to beat Pokémon by screenshotting a frontier model. The same argument works here and you can put a real number on it.

Every move is graded against the position it was played from, into one of `SAFE_PROVEN`, `GUESS_NECESSARY`, `GUESS_AVOIDABLE`, `BLUNDER`, `FLAG_CORRECT`, `FLAG_WRONG`, or `INVALID`. `GUESS_AVOIDABLE` and `BLUNDER` are the two that should go to zero as tiers increase.

## Baselines

Run these before any model. They cost nothing and they bound the chart.

```
model     tier  win_rate  avoidable_loss  determined_move_rate
solver    3     95%       0%              100%
random    3     0%        98%             22%
```

Beginner board, 40 seeds. The solver is the ceiling, the random agent is the floor, and any model result that lands outside that band is a bug in your setup rather than a finding.

Solver accuracy is verified in `test_solver.py`. Across 66,620 cells it proved, zero were wrong. Its stated risk is calibrated too, with cells it called 50 percent turning out to be mines 51.2 percent of the time over 84 forced guesses.

## Quickstart

Python 3.10 or newer. No dependencies outside the standard library. Ollama running locally.

```powershell
ollama serve
ollama pull qwen2.5:7b-instruct-q4_K_M

# watch one game, solver only, no model
python run.py --model solver --tier 3 --seed 42

# watch a model fail with no tools
python run.py --model qwen2.5:7b-instruct-q4_K_M --tier 0 --seed 42

# same model, same board, with the solver
python run.py --model qwen2.5:7b-instruct-q4_K_M --tier 2 --seed 42

# the matrix
python benchmark.py --models random solver llama3.2:3b qwen2.5:7b-instruct-q4_K_M --tiers 0 1 2 3 --games 25
```

Same seed and same opening click across every run, so a difference in the table is a difference in play.

### Fits in 8GB of VRAM

| Model | Quant | Approx VRAM |
|---|---|---|
| llama3.2:3b | Q4_K_M | 2.5 GB |
| qwen2.5:7b-instruct | Q4_K_M | 5.0 GB |
| llama3.1:8b | Q4_K_M | 5.5 GB |
| qwen2.5:14b-instruct | Q4_K_M | 9.5 GB, spills to system RAM |

The 14B entry is there on purpose. Run it, watch tokens per second fall off a cliff, and compare its T0 win rate against a 3B at T2. That comparison is the entire argument in one chart.

## Two backends

The solver, tiers, verifier, dashboard, and ribbon never learn which backend they are running against, so a real application was an adapter rather than a rewrite.

```powershell
python run.py --model llama3.2:3b --tier 2 --seed 42                    # engine
python run.py --model llama3.2:3b --tier 2 --seed 42 --backend web      # real app
python stream.py --model llama3.2:3b --tier 2 --backend web --seed 42   # real app, on stream
```

**engine** is the default. Fast, headless, and reproducible, which is what the benchmark table depends on.

**web** drives a self-hosted Minesweeper clone in a real browser with real mouse clicks, including right-click to flag. Requires `pip install playwright` and `playwright install chromium`.

Two decisions make the web backend worth having instead of just a demo.

**The mine layout comes from Python.** `generate_mines()` runs in the harness and gets injected into the page before the first click lands, so seed 42 is the same board in the browser as it is in the engine. Pointing an agent at an app you do not control would cost reproducibility, and without that a difference between two models is just a difference in luck.

Verified: a solver run on seed 42 produces the identical 19-move sequence on both backends, same classifications, same result.

**State is read from the DOM, not from pixels.** Tile matching is what you reach for when you cannot get at the application's state, and it introduces a failure mode where a misread 3 gets recorded as a model mistake. Since the clone is self-hosted, exact state is available, and perception error stays out of the measurement. The clicks are still real mouse events on real elements, so the cursor crossing the board on camera is doing what it appears to be doing.

Native Windows apps would need screen capture and template matching, which brings the vision confound back and loses seeding. If you want that shot, film it as a demo and keep quoting numbers from the engine.

Useful flags for the web backend: `--headless` for speed, and `WebBoard(scale=1.4)` to enlarge the window for capture. `slow_pointer` is on by default and adds visible cursor travel between cells, which is what sells the shot.

## Filming it

The terminal renderer is for debugging. For video, `stream.py` serves a dashboard you point OBS at as a browser source at 1920x1080.

```powershell
# live, one model
python stream.py --model llama3.2:3b --tier 2 --seed 42 --log run.jsonl

# four configurations racing the identical board
python stream.py --race "llama3.2:3b@0" "llama3.2:3b@2" "qwen2.5:7b@0" "solver@3" --seed 42

# replay a saved log at a controlled pace
python stream.py --replay run.jsonl --speed 1.5 --hold 0.7
```

Three things about it are worth knowing before you record.

**Sync the race, and record it sequentially.** Four models cannot share one 8GB card. Ollama will swap or queue them, so a live four-way race thrashes VRAM and the tokens per second numbers become meaningless. Record each configuration on its own with the whole GPU to itself, then stack the logs.

```powershell
python stream.py --model llama3.2:3b   --tier 0 --seed 42 --log a.jsonl
python stream.py --model llama3.2:3b   --tier 2 --seed 42 --log b.jsonl
python stream.py --model qwen2.5:7b    --tier 0 --seed 42 --log c.jsonl
python stream.py --model solver        --tier 3 --seed 42 --log d.jsonl

python stream.py --merge a.jsonl b.jsonl c.jsonl d.jsonl --merge-out synced.jsonl
python stream.py --replay synced.jsonl --hold 0.9
```

The merge aligns every run by move number, so move 7 lands on the same frame in all four panels. A run that finishes early holds its final frame while the others keep going, which gives you a panel sitting there reading LOST next to one still working. Panel count never changes, so the layout does not jump mid-shot.

If your models genuinely can run at once, on separate machines or on CPU, `--sync` holds live racers in lockstep instead:

```powershell
python stream.py --race "solver@3" "random@3" "solver@2" "random@2" --seed 42 --sync
```

Lockstep releases a runner when its game ends rather than deadlocking the rest, so panels that lose on move four do not stall the ones playing to nineteen.

**Race mode is the shot.** Four Pokemon playthroughs side by side mean nothing, because they diverge immediately and nobody can compare them. Four Minesweeper boards on the same seed with the same opening click are directly comparable frame by frame. One model stalls, one guesses into a mine, one clears steadily, and the viewer sees all of it at once without you narrating a single number.

**Record live, publish the replay.** Local inference latency is uneven, so a live capture has four seconds of dead air on one move and eleven on the next. Log the run, then serve the log back at a fixed pace and screen capture that. Same real decisions, watchable rhythm, and you can re-cut without paying for inference again.

**The ribbon carries the story.** Along the bottom, one chip per move, colored by verdict, building left to right. A wall of green with one red chip at the end is a run that played correctly and lost a coin flip. A ribbon that is red from move three is a model that never used its tools. Two of those stacked is the entire argument of this repo in one strip, and it reads at thumbnail size.

The board also carries a solver overlay. Every hidden cell the solver has proven safe gets a green dot, proven mines get a red one. When the model guesses while green dots are on the board, they flash. That is the failure being legible in the moment rather than in a log afterward, which is the fourth property doing its job.

## Teaching sequence

The order matters more than the content. Run it live and let the failures happen on camera.

1. **Play it yourself at T0.** Give the model the grid and nothing else. It will misread diagonals and reveal cells it was told were mines. Do not narrate the fix yet.
2. **Turn on T1.** Perception only. Some models jump here, which proves the failure was reading the grid rather than reasoning about it.
3. **Show the solver in isolation.** Run `--model solver`. It wins 95 percent of the time with no model at all. This is the moment to say the tool is doing the hard part.
4. **Turn on T2.** Win rate jumps. Show `avoidable_loss_rate` going to near zero, because that number is the mechanism, not the outcome.
5. **Turn on T3 and lose anyway.** Some boards need a guess and the guess is 50/50. Explaining that the ceiling is 95 percent rather than 100 percent teaches more about these systems than any win does.
6. **Swap in a bigger model at T0.** It still loses. A 3B at T2 beats a 14B at T0, and now the claim is a measurement.

## Rule induction

The sequel to the tier ladder. Instead of handing the model a solver, ask it to write one.

```powershell
python test_gate.py                                    # verify the gate, no model needed
python learn.py --demo --iterations 6                  # watch the loop, no model needed
python learn.py --model qwen2.5:7b-instruct-q4_K_M --iterations 20
python learn.py --inspect rulebook.json
python benchmark.py --models qwen2.5:7b --tiers 2 --rulebook rulebook.json
```

No weights are trained. The model writes a Python `rule(view)` function, the function runs against a bank of positions where the answer is already known, and what survives goes into a rulebook that becomes a tier 2 tool. It is closer to a proof checker accepting lemmas than to learning.

**The gate is the whole project.** Candidates are graded against what the exact solver could prove from the same board, not against where the mines actually were. A rule that calls the first hidden cell safe is right about 85% of the time, and grading on outcomes would promote it. Containment is the test: claimed safe must be a subset of provably safe, and one violation anywhere rejects the rule outright.

`test_gate.py` verifies this end to end. It rejects an unsound rule (43 violations), a lucky guess (2 violations), a rule that imports `os` (blocked before execution), and an infinite loop (killed on timeout). A rule that crashes on every position scores 0% rather than being called unsound, since those are different failures. Resubmitting a rule the book already has scores 0.0% novelty and is rejected.

**The view is scrubbed.** It is built from primitives and carries no path back to the mine set, because a model given any such path will eventually find it and produce a rule that scores 100%, which looks like a breakthrough for about ten minutes.

Measured with a scripted proposer standing in for a model, a two-rule book covering the trivial and subset patterns reaches 79% of provable cells, and the remaining 21% needs full component enumeration.

**Coverage turned out to be the wrong metric.** That same 79% book wins 96% of 100 games, matching the hand-written solver. Coverage counts cells, but a game needs one determined move at a time, and the book is silent-while-something-was-provable on only 0.8% of moments. The cells it misses are almost always on boards where an easier deduction is available elsewhere. Zero losses were attributable to the gap.

Files: `positions.py` builds the bank, `sandbox.py` executes candidates in an isolated interpreter with no imports and a timeout, `rules.py` holds the gate and the rulebook, `learn.py` runs the loop.

## Porting to a new domain

The reusable part is the shape, not the Minesweeper code.

1. Pick the domain and check it against the four properties. Write down which exact algorithm is the deterministic core.
2. Build the engine with seeded reproducibility and a text view. The referee knows everything, the model sees only the public state.
3. Build the exact solver and test it for soundness before anything else. If your solver is wrong, every number downstream is wrong.
4. Split the solver's output into tiers. Perception, then proof, then risk.
5. Build the verifier by grading each action against the solver's view of the position it was played from.
6. Build the overlay so a viewer sees what the solver knew next to what the model chose.

Steps 3 and 5 are the ones people skip, and skipping them turns a benchmark into a demo.

## Files

```
mineharness/
  engine.py    board, seeded mine placement, safe first click
  solver.py    trivial rules, subset rules, component enumeration, exact probability
  tools.py     tier-gated tool registry and dispatch
  verify.py    per-move classification and game metrics
  agent.py     Ollama client, JSON protocol, solver and random baselines
  render.py    terminal overlay
  runner.py    game loop
  adapters.py  StaticBoard and the Playwright web backend
  minesweeper_web/index.html   the self-hosted clone the agent clicks
  broadcast.py     event bus, HTTP server, replay
  dashboard.html   the broadcast view for OBS
run.py           one watchable game in the terminal
stream.py        live, race, and replay for recording
benchmark.py     model by tier matrix, writes CSV
test_solver.py   soundness and calibration checks
```

## Known limits

Component enumeration is capped at 20 variables. Past that the solver reports `exact: false` and falls back to trivial and subset rules, which happens on expert boards in the late midgame.

The JSON action protocol repairs fenced and prose-wrapped output before parsing. That is deliberate, since a parse failure is a formatting failure rather than a reasoning failure, but it does mean `invalid_rate` understates how badly some models handle the output contract. If you want the strict number, disable the repair in `parse_json_object`.

Tier 2 proves less than tier 3 because it skips enumeration. Report them as separate tools rather than as the same tool with more output.
