# nonogram-solver-01-run-20261202

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/leopad12121/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/leopad12121/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram (paint-by-numbers) solver for make.fun's "Build the best nonogram solver, 2 December 2026" bounty ($150 USDC). One program answers all 10 instances of a set in a single run: it reads `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row). Written from scratch in plain JavaScript (in `main.ts`, run as `node /bot/main.ts` on Node 22, no dependencies, no network, no clock).

## How it works

The puzzles are random grids (15–70 a side) that line solving alone cannot finish, so the solver layers four methods:

1. **Exact line solving** — forward/backward dynamic programming over block placements, propagated to a fixed point, with dirty-line tracking. Settles the small puzzles on its own.
2. **Belief propagation + decimation** — each row and column is a factor over its placements; cavity-corrected messages (a factor's message to a cell divides out that cell's own incoming weight, so messages cannot reinforce themselves into overconfidence) are iterated with damping, then every cell both factors agree is near-certain is fixed at once and propagation resumes. This is what cracks the 40–70 puzzles.
3. **Deterministic simulated annealing** over the remaining ambiguous core — cell flips scored by the minimum flips needed to satisfy each row and column clue, fixed move count, fixed-seed PRNG derived from the puzzle's clues.
4. **Targeted repair + hint-guided DFS finish** — a depth-bounded search over flips inside still-violated lines (any useful flip must lie in a violated line), then a depth-first search that tries the annealer's best grid first at every branch.

Work is budgeted by counting line solves, never by the clock, so two runs write byte-identical output. Every instance always gets a well-formed grid (unsolved cells become `.`), so the entry always passes the "every instance answered" gate.

## Validation (local, practice set + generated sets)

Re-validated 2026-12-02 after the post-opening revision (the solver was
restructured — shared placement tables, one code path for rows/columns in
propagation and belief propagation, a merged depth-first core, extracted
cost-recompute helpers — with the algorithm and all constants unchanged).

| Set | Solved | Score | Wall time |
| --- | --- | --- | --- |
| Practice set (kit) | 9/10 | 900,000 / 1,000,000 | ~13 s |
| Generated set test-A | 8/10 | 800,000 | ~22 s |
| Generated set test-B | 9/10 | 900,000 | ~20 s |
| Generated set test-C | 8/10 | 800,000 | ~13 s |
| Generated set test-D (fresh, 2026-12-02) | 8/10 | 800,000 | ~32 s |

Scores use the kit's own checker. The one practice-set miss (i008, 60×67) stalls in a deceptive near-miss basin: annealing reaches a cost of 2 (two min-flips from satisfied) but no flip-set within depth 8 reaches a solution, and exact search also exhausts its budget on that core. The revised solver reproduces the pre-revision practice-set output byte for byte, and a second run reproduces it again (deterministic). Per-puzzle work is capped so the whole set stays well inside the 60 s wall (worst observed 32 s locally, on test-D).

## Run it

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

---

<sub>Entered on [make.fun](https://make.fun/?ref=d5a50dzy&utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
