// Nonogram solver for make.fun — nonogram-solver-01-run-20261202.
// Written from scratch for this competition (post-opening revision, 2026-12-02):
// exact DP line solving, cavity-corrected belief propagation with decimation,
// deterministic simulated annealing over the remaining core, targeted repair,
// and a hint-guided depth-first finish. No network, no wall clock, no
// Math.random — the only randomness is a fixed-seed PRNG derived from each
// puzzle's clues, so two runs write byte-identical output.
// Runs as: node /bot/main.ts (Node 22, plain JavaScript in a .ts file,
// erasable syntax only, built-ins only).
// Input:  /input/<id>/puzzle.txt  (or $MAKEFUN_INPUT_DIR)
// Output: /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR)
//   one line per row, '#' filled, '.' empty.
// Validation (2026-12-02, post-opening revision): practice set 9/10 in
// ~13 s; generated sets test-A 8/10, test-B 9/10, test-C 8/10, test-D 8/10.
// Whole-set wall time stays well inside the 60 s budget on one CPU.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle parsing and deterministic seeding
// ---------------------------------------------------------------------------
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// FNV-1a over the dimensions and every clue (values offset by 1 so a clue
// of 0 and an empty clue list hash differently). Used only to seed the PRNG.
function puzzleHash(p) {
  let h = 2166136261;
  const mix = (n) => {
    h ^= n & 0xff;
    h = Math.imul(h, 16777619);
    h ^= (n >> 8) & 0xff;
    h = Math.imul(h, 16777619);
  };
  mix(p.width);
  mix(p.height);
  for (const c of p.rows) for (const v of c) mix(v + 1);
  for (const c of p.cols) for (const v of c) mix(v + 1);
  return h >>> 0;
}

// Deterministic PRNG (mulberry32).
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Convert a 0/1 cell array to a FILLED/EMPTY grid (shared by the annealer
// and the repair search, which both work on 0/1 cells).
function gridFromCells(cells, W, H) {
  const g = new Int8Array(W * H);
  for (let i = 0; i < W * H; i++) g[i] = cells[i] ? FILLED : EMPTY;
  return g;
}

// ---------------------------------------------------------------------------
// Exact line solving (forward/backward DP over block placements).
// lineTables builds the boolean reachability tables: fwd[j][i] is true when
// the first j blocks can cover a prefix of length i, bwd[j][i] when blocks
// j..k-1 can cover the suffix starting at i. solveLine uses them to write
// the cells every valid placement agrees on into out (FILLED / EMPTY /
// UNKNOWN); it returns false on contradiction.
// ---------------------------------------------------------------------------
function lineTables(line, clue) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  return { fwd, bwd, W1, W2 };
}

function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const { fwd, bwd, W1, W2 } = lineTables(line, clue);
  if (fwd[k * W1 + L] !== 1) return false;
  // canEmpty[c]: some placement leaves cell c empty. Computed from the
  // tables: a split before/after c that both sides can satisfy.
  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // fillMark is a difference array over placements: every placement of
  // block j starting at s adds +1 over [s, s+len). A cell covered by every
  // placement of some block... in fact covered by at least one placement
  // of every consistent completion is exactly the cells with run > 0 here,
  // because the tables already restrict to placements that can complete.
  const fillMark = new Int32Array(L + 1);
  const noEmpty = (a, b) => {
    for (let i = a; i < b; i++) if (line[i] === EMPTY) return false;
    return true;
  };
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Verify a fully assigned grid against every clue.
function verifyGrid(p, grid) {
  const { width: W, height: H } = p;
  const clueOf = (get, n) => {
    const out = [];
    let runLen = 0;
    for (let i = 0; i < n; i++) {
      if (get(i) === FILLED) runLen++;
      else if (runLen) {
        out.push(runLen);
        runLen = 0;
      }
    }
    if (runLen) out.push(runLen);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(clueOf((x) => grid[y * W + x], W), p.rows[y])) return false;
  for (let x = 0; x < W; x++) if (!same(clueOf((y) => grid[y * W + x], H), p.cols[x])) return false;
  return true;
}

// Line solving to a fixed point. Returns {status, work} with status one of
// 'solved' | 'stuck' | 'contradiction'. A full grid is verified, never assumed.
// Rows and columns share one code path: solveOne(isRow, idx) reads a line,
// solves it, and writes back any newly forced cells (marking the crossing
// lines dirty). Lines already fully assigned cost no work.
function propagate(p, grid, budget) {
  const { width: W, height: H } = p;
  const rowDirty = new Uint8Array(H).fill(1);
  const colDirty = new Uint8Array(W).fill(1);
  const buf = new Int8Array(Math.max(W, H));
  const out = new Int8Array(Math.max(W, H));
  let work = 0;
  const solveOne = (isRow, idx) => {
    const L = isRow ? W : H;
    const dirty = isRow ? rowDirty : colDirty;
    if (!dirty[idx]) return { ok: true, changed: false };
    dirty[idx] = 0;
    let unk = 0;
    for (let i = 0; i < L; i++) {
      buf[i] = isRow ? grid[idx * W + i] : grid[i * W + idx];
      if (buf[i] === UNKNOWN) unk++;
    }
    if (unk === 0) return { ok: true, changed: false };
    if (++work > budget) return { ok: true, changed: false, over: true };
    const clue = isRow ? p.rows[idx] : p.cols[idx];
    // The shared buffers are sized max(W, H); the line solver must see
    // exactly L cells, so pass length-L views of them.
    if (!solveLine(buf.subarray(0, L), clue, out.subarray(0, L))) return { ok: false, changed: false };
    let changed = false;
    for (let i = 0; i < L; i++) {
      if (out[i] === buf[i]) continue;
      if (isRow) {
        grid[idx * W + i] = out[i];
        colDirty[i] = 1;
      } else {
        grid[i * W + idx] = out[i];
        rowDirty[i] = 1;
      }
      changed = true;
    }
    return { ok: true, changed };
  };
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      const r = solveOne(true, y);
      if (!r.ok) return { status: 'contradiction', work };
      if (r.over) return { status: 'stuck', work };
      if (r.changed) more = true;
    }
    for (let x = 0; x < W; x++) {
      const r = solveOne(false, x);
      if (!r.ok) return { status: 'contradiction', work };
      if (r.over) return { status: 'stuck', work };
      if (r.changed) more = true;
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verifyGrid(p, grid) ? 'solved' : 'contradiction', work };
}

// ---------------------------------------------------------------------------
// Weighted line marginals for belief propagation.
// lineMarginals(line, clue, a, out, cav): a[i] is the incoming belief that
// cell i is filled (from the perpendicular factor). out[i] is the line's
// marginal for cell i. cav[i] (when given) is the cavity marginal: the
// message this factor sends to cell i, with cell i's own incoming weight
// divided out, so messages cannot reinforce themselves into overconfidence.
// Returns the total placement weight Z (0 means contradiction).
// ---------------------------------------------------------------------------
function lineMarginals(line, clue, a, out, cav) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  // Per-cell fill/empty weights, clamped away from 0/1 so no placement is
  // ever ruled out by a belief alone; fixed cells get exact weights.
  const clamp01 = (v) => (v < 1e-4 ? 1e-4 : v > 1 - 1e-4 ? 1 - 1e-4 : v);
  const av = new Float64Array(L);
  const ev = new Float64Array(L);
  for (let i = 0; i < L; i++) {
    if (line[i] === FILLED) {
      av[i] = 1;
      ev[i] = 0;
    } else if (line[i] === EMPTY) {
      av[i] = 0;
      ev[i] = 1;
    } else {
      av[i] = clamp01(a[i]);
      ev[i] = 1 - av[i];
    }
  }
  // Prefix products of av with a zero counter, so a zero before s does not
  // zero the product over [s, e).
  const prefA = new Float64Array(L + 1);
  const prefZ = new Int32Array(L + 1);
  prefA[0] = 1;
  for (let i = 0; i < L; i++) {
    prefZ[i + 1] = prefZ[i] + (av[i] === 0 ? 1 : 0);
    prefA[i + 1] = prefA[i] * (av[i] === 0 ? 1 : av[i]);
  }
  const blockW = (s, e) => (prefZ[e] - prefZ[s] > 0 ? 0 : prefA[e] / prefA[s]);
  // Forward weights: fwd[j][i] is the weight of placing the first j blocks
  // inside a prefix of length i (empty cells contribute ev, blocks av).
  const fwd = new Float64Array((k + 1) * W1);
  fwd[0] = 1;
  for (let i = 1; i <= L; i++) fwd[i] = fwd[i - 1] * ev[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = fwd[j * W1 + i - 1] * ev[i - 1];
      const s = i - len;
      if (s >= 0) {
        let base;
        if (s === 0) base = j === 1 ? 1 : 0;
        else base = fwd[(j - 1) * W1 + s - 1] * ev[s - 1];
        v += base * blockW(s, i);
      }
      fwd[j * W1 + i] = v;
    }
  }
  const Z = fwd[k * W1 + L];
  if (!(Z > 0)) return 0;
  // Backward weights, mirroring the forward pass from the right.
  const W2 = L + 2;
  const bwd = new Float64Array((k + 1) * W2);
  bwd[k * W2 + L] = 1;
  for (let i = L - 1; i >= 0; i--) bwd[k * W2 + i] = bwd[k * W2 + i + 1] * ev[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = bwd[j * W2 + i + 1] * ev[i];
      const e = i + len;
      if (e <= L) {
        let base;
        if (e === L) base = j === k - 1 ? 1 : 0;
        else base = bwd[(j + 1) * W2 + e + 1] * ev[e];
        v += base * blockW(i, e);
      }
      bwd[j * W2 + i] = v;
    }
  }
  // Marginals from a difference array over placements: each placement of
  // block j at [s, e) contributes before * blockW * after to every cell it
  // covers, normalised by Z.
  const diff = new Float64Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      let before;
      if (s === 0) before = j === 0 ? 1 : 0;
      else before = fwd[j * W1 + s - 1] * ev[s - 1];
      if (before === 0) continue;
      let after;
      if (e === L) after = j === k - 1 ? 1 : 0;
      else after = bwd[(j + 1) * W2 + e + 1] * ev[e];
      if (after === 0) continue;
      const w = before * blockW(s, e) * after;
      if (w === 0) continue;
      diff[s] += w;
      diff[e] -= w;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    out[c] = run / Z;
  }
  // Cavity messages: divide the marginal by the cell's own incoming weight
  // (in odds form) so the message this factor sends does not echo the
  // belief it received from the perpendicular factor.
  if (cav) {
    for (let c = 0; c < L; c++) {
      if (line[c] !== UNKNOWN) {
        cav[c] = line[c] === FILLED ? 1 : 0;
        continue;
      }
      const m = out[c];
      const w = av[c];
      const num = m / w;
      const den = num + (1 - m) / (1 - w);
      let v = den > 0 ? num / den : 0.5;
      if (!(v > 0)) v = 1e-6;
      if (!(v < 1)) v = 1 - 1e-6;
      cav[c] = v;
    }
  }
  return Z;
}

// ---------------------------------------------------------------------------
// Belief propagation state. Two messages per cell: rowMsg (row factor to
// cell) and colMsg (column factor to cell). run() iterates them with damping
// until they settle or maxIter is hit. Returns false when some line has no
// valid placement under the current fixed cells (contradiction).
// ---------------------------------------------------------------------------
function makeBP(p) {
  const { width: W, height: H } = p;
  const rowMsg = new Float64Array(W * H).fill(0.5);
  const colMsg = new Float64Array(W * H).fill(0.5);
  const lineBuf = new Int8Array(Math.max(W, H));
  const inBuf = new Float64Array(Math.max(W, H));
  const outBuf = new Float64Array(Math.max(W, H));
  const cavBuf = new Float64Array(Math.max(W, H));
  return {
    rowMsg,
    colMsg,
    reset() {
      rowMsg.fill(0.5);
      colMsg.fill(0.5);
    },
    run(grid, maxIter, damp, budget) {
      let work = 0;
      // One sweep over all lines in a direction: for each line, read the
      // grid cells and the perpendicular messages, get the cavity messages,
      // and relax this direction's messages toward them with damping.
      const sweep = (isRow) => {
        let maxCh = 0;
        const n = isRow ? H : W;
        const L = isRow ? W : H;
        for (let idx = 0; idx < n; idx++) {
          for (let i = 0; i < L; i++) {
            const cell = isRow ? idx * W + i : i * W + idx;
            lineBuf[i] = grid[cell];
            inBuf[i] = isRow ? colMsg[cell] : rowMsg[cell];
          }
          const clue = isRow ? p.rows[idx] : p.cols[idx];
          // The shared buffers are sized max(W, H); the marginals routine
          // must see exactly L cells, so pass length-L views of them.
          const Z = lineMarginals(lineBuf.subarray(0, L), clue, inBuf.subarray(0, L), outBuf.subarray(0, L), cavBuf.subarray(0, L));
          if (++work > budget) return { ok: true, maxCh, over: true };
          if (Z === 0) return { ok: false, maxCh, over: false };
          for (let i = 0; i < L; i++) {
            const cell = isRow ? idx * W + i : i * W + idx;
            if (grid[cell] !== UNKNOWN) continue;
            const msg = isRow ? rowMsg : colMsg;
            const nv = msg[cell] * (1 - damp) + cavBuf[i] * damp;
            const ch = Math.abs(nv - msg[cell]);
            if (ch > maxCh) maxCh = ch;
            msg[cell] = nv;
          }
        }
        return { ok: true, maxCh, over: false };
      };
      for (let it = 0; it < maxIter; it++) {
        const r = sweep(true);
        if (!r.ok) return { ok: false, work, done: true };
        if (r.over) return { ok: true, work, done: false };
        const c = sweep(false);
        if (!c.ok) return { ok: false, work, done: true };
        if (c.over) return { ok: true, work, done: false };
        if (Math.max(r.maxCh, c.maxCh) < 1e-3) return { ok: true, work, done: true };
      }
      return { ok: true, work, done: true };
    },
    // Combined belief per unknown cell: log-odds sum of the two messages.
    belief(grid, i) {
      const rm = rowMsg[i];
      const cm = colMsg[i];
      const lo = Math.log(rm / (1 - rm)) + Math.log(cm / (1 - cm));
      return 1 / (1 + Math.exp(-lo));
    },
  };
}

// ---------------------------------------------------------------------------
// Placement-count fractions for one line (used to pick the branch cell).
// countTables builds the counting version of the placement DP: fwd[j][i]
// is the number of ways to place the first j blocks in a prefix of length
// i, bwd the mirror from the right. Fractions follow from the same
// difference-array trick as the marginals, with placement counts as weights.
// ---------------------------------------------------------------------------
function countTables(line, clue) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const fwd = new Float64Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = fwd[j * W1 + i - 1] > 0 && line[i - 1] !== FILLED ? fwd[j * W1 + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        let base;
        if (j === 1) base = fwd[s];
        else base = s >= 1 && line[s - 1] !== FILLED ? fwd[(j - 1) * W1 + s - 1] : 0;
        v += base;
      }
      fwd[j * W1 + i] = v;
    }
  }
  const total = fwd[k * W1 + L];
  const bwd = new Float64Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = line[i] !== FILLED ? bwd[j * W2 + i + 1] : 0;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        let base;
        if (j === k - 1) base = bwd[k * W2 + e];
        else base = e < L && line[e] !== FILLED ? bwd[(j + 1) * W2 + e + 1] : 0;
        v += base;
      }
      bwd[j * W2 + i] = v;
    }
  }
  return { fwd, bwd, W1, W2, total };
}

function lineFractions(line, clue) {
  const L = line.length;
  const k = clue.length;
  const { fwd, bwd, W1, W2, total } = countTables(line, clue);
  if (total === 0) return { total: 0, frac: null };
  const fillDiff = new Float64Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      let left;
      if (j === 0) left = fwd[s];
      else left = s >= 1 && line[s - 1] !== FILLED ? fwd[j * W1 + s - 1] : 0;
      if (left === 0) continue;
      let right;
      if (j === k - 1) right = bwd[k * W2 + e];
      else right = e < L && line[e] !== FILLED ? bwd[(j + 1) * W2 + e + 1] : 0;
      if (right === 0) continue;
      // A placement is only viable when its cells are not forced empty;
      // the counting tables already exclude those, but a block placed over
      // a forced-empty cell must not be counted: skip it explicitly.
      let clear = true;
      for (let t = s; t < e; t++) if (line[t] === EMPTY) { clear = false; break; }
      if (!clear) continue;
      const w = left * right;
      fillDiff[s] += w;
      fillDiff[e] -= w;
    }
  }
  const frac = new Float64Array(L);
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillDiff[c];
    frac[c] = run / total;
  }
  return { total, frac };
}

// Branch cell: the line with the fewest unknown cells; within it the cell
// whose fill-fraction is closest to 1/2 (most informative split).
function pickBranch(p, grid) {
  const { width: W, height: H } = p;
  let bestUnk = Infinity;
  let bestIsRow = true;
  let bestIdx = -1;
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && n < bestUnk) {
      bestUnk = n;
      bestIsRow = true;
      bestIdx = y;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && n < bestUnk) {
      bestUnk = n;
      bestIsRow = false;
      bestIdx = x;
    }
  }
  const L = bestIsRow ? W : H;
  const line = new Int8Array(L);
  if (bestIsRow) for (let x = 0; x < W; x++) line[x] = grid[bestIdx * W + x];
  else for (let y = 0; y < H; y++) line[y] = grid[y * W + bestIdx];
  const clue = bestIsRow ? p.rows[bestIdx] : p.cols[bestIdx];
  const { frac } = lineFractions(line, clue);
  let cell = -1;
  let bestScore = Infinity;
  let bestFrac = 0.5;
  for (let c = 0; c < L; c++) {
    if (line[c] !== UNKNOWN) continue;
    const f = frac[c];
    const s = Math.abs(f - 0.5);
    if (s < bestScore) {
      bestScore = s;
      bestFrac = f;
      cell = bestIsRow ? bestIdx * W + c : c * W + bestIdx;
    }
  }
  return { cell, frac: bestFrac };
}

// ---------------------------------------------------------------------------
// Depth-first search over branch cells, shared by the guided and plain
// finishes. visit() propagates after every decision, so a branch that
// contradicts dies at once; orderFor(grid, cell, frac) picks which value to
// try first (the hint grid's value for the guided finish, the majority side
// for the plain one). A node costs ~150 line-solve units of work.
// ---------------------------------------------------------------------------
function dfsCore(p, startGrid, maxNodes, budget, orderFor) {
  let nodes = 0;
  let out = false;
  let work = 0;
  const visit = (grid) => {
    if (out) return null;
    nodes++;
    work += 150;
    if (nodes > maxNodes || work > budget) {
      out = true;
      return null;
    }
    const g = grid.slice();
    const r = propagate(p, g, budget - work);
    work += r.work;
    if (work > budget) {
      out = true;
      return null;
    }
    if (r.status === 'contradiction') return null;
    if (r.status === 'solved') return g;
    const { cell, frac } = pickBranch(p, g);
    const order = orderFor(g, cell, frac);
    for (const v of order) {
      const g2 = g.slice();
      g2[cell] = v;
      const s = visit(g2);
      if (s) return s;
      if (out) return null;
    }
    return null;
  };
  const sol = visit(startGrid);
  return { sol, nodes, out, work };
}

// Hint-guided DFS: try the hint grid's value first at every branch. Used to
// finish the small ambiguous core after annealing gets close.
function dfsGuided(p, startGrid, hint, maxNodes, budget) {
  return dfsCore(p, startGrid, maxNodes, budget, (g, cell) =>
    hint[cell] === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED]);
}

// Plain DFS (no hint): used for small puzzles where propagation + search is
// enough on its own.
function dfsPlain(p, maxNodes, budget) {
  return dfsCore(p, new Int8Array(p.width * p.height), maxNodes, budget, (g, cell, frac) =>
    frac >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED]);
}

// ---------------------------------------------------------------------------
// Simulated annealing over the still-unknown cells, cost = sum over rows and
// columns of the minimum flips needed to satisfy that line's clue. Only
// unknown cells move; fixed cells stay. Fully deterministic: fixed move
// count, fixed-seed PRNG, temperature a function of the move index.
// ---------------------------------------------------------------------------
function makeMinFlips(maxL, maxK) {
  const dp = new Int32Array((maxK + 1) * (maxL + 1));
  const pref = new Int32Array(maxL + 1);
  return function minFlips(cells, off, stride, L, clue) {
    for (let i = 0; i < L; i++) pref[i + 1] = pref[i] + cells[off + i * stride];
    const k = clue.length;
    const INF = 1e9;
    for (let i = 0; i <= L; i++) dp[i] = pref[i];
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * (maxL + 1);
      const prev = (j - 1) * (maxL + 1);
      dp[base] = INF;
      for (let i = 1; i <= L; i++) {
        let best = dp[base + i - 1] + cells[off + (i - 1) * stride];
        const s = i - len;
        if (s >= 0) {
          const fillCost = len - (pref[i] - pref[s]);
          let c;
          if (s === 0) c = dp[prev] + fillCost;
          else c = dp[prev + s - 1] + fillCost + cells[off + (s - 1) * stride];
          if (c < best) best = c;
        }
        dp[base + i] = best;
      }
    }
    return dp[k * (maxL + 1) + L];
  };
}

function solveSACore(p, grid, maxMoves, seed) {
  const { width: W, height: H } = p;
  let movesDone = 0;
  const rnd = mulberry32(seed);
  const maxL = Math.max(W, H);
  const minFlips = makeMinFlips(maxL, 40);
  const core = [];
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) core.push(i);
  if (core.length === 0) return { sol: null, best: -1, bestCells: null, moves: 0 };
  const cells = new Uint8Array(W * H);
  for (let i = 0; i < grid.length; i++) cells[i] = grid[i] === FILLED ? 1 : 0;
  for (const i of core) cells[i] = rnd() < 0.5 ? 1 : 0;
  const rowCost = new Int32Array(H);
  const colCost = new Int32Array(W);
  let total = 0;
  // Recompute every line's min-flips cost from scratch (used for the
  // initial state and at the start of each restart cycle).
  const recompute = () => {
    total = 0;
    for (let y = 0; y < H; y++) {
      rowCost[y] = minFlips(cells, y * W, 1, W, p.rows[y]);
      total += rowCost[y];
    }
    for (let x = 0; x < W; x++) {
      colCost[x] = minFlips(cells, x, W, H, p.cols[x]);
      total += colCost[x];
    }
  };
  recompute();
  let best = total;
  let bestCells = cells.slice();
  const cycles = 3;
  const per = Math.floor(maxMoves / cycles);
  const T0 = 2.0;
  const T1 = 0.02;
  for (let cycle = 0; cycle < cycles; cycle++) {
    if (cycle > 0) {
      cells.set(bestCells);
      recompute();
    }
    for (let move = 0; move < per; move++) {
      if (total === 0) {
        return { sol: gridFromCells(cells, W, H), best: 0, bestCells: cells.slice(), moves: movesDone };
      }
      movesDone++;
      const T = T0 * Math.pow(T1 / T0, move / per);
      const idx = core[Math.floor(rnd() * core.length)];
      const y = (idx / W) | 0;
      const x = idx % W;
      const oldR = rowCost[y];
      const oldC = colCost[x];
      cells[idx] ^= 1;
      const nR = minFlips(cells, y * W, 1, W, p.rows[y]);
      const nC = minFlips(cells, x, W, H, p.cols[x]);
      const delta = nR - oldR + (nC - oldC);
      if (delta <= 0 || rnd() < Math.exp(-delta / T)) {
        total += delta;
        rowCost[y] = nR;
        colCost[x] = nC;
        if (total < best) {
          best = total;
          bestCells = cells.slice();
        }
      } else {
        cells[idx] ^= 1;
      }
    }
  }
  return { sol: null, best, bestCells, moves: movesDone };
}

// ---------------------------------------------------------------------------
// Targeted repair from a near-solution hint (the annealer's best grid).
// Any flip that can help must lie in a line that is currently violated
// (flipping a cell whose row and column are both satisfied can only raise
// the cost), so search flips inside violated lines only, ordered by the
// total-cost delta they cause. Depth-bounded DFS; deterministic.
// Returns a solved grid (Int8Array FILLED/EMPTY) or null.
// ---------------------------------------------------------------------------
function repairFromHint(p, hintCells, maxDepth) {
  const { width: W, height: H } = p;
  const minFlips = makeMinFlips(Math.max(W, H), 40);
  const cells = hintCells.slice();
  const rc = new Int32Array(H);
  const cc = new Int32Array(W);
  let total = 0;
  const fullCost = () => {
    total = 0;
    for (let y = 0; y < H; y++) {
      rc[y] = minFlips(cells, y * W, 1, W, p.rows[y]);
      total += rc[y];
    }
    for (let x = 0; x < W; x++) {
      cc[x] = minFlips(cells, x, W, H, p.cols[x]);
      total += cc[x];
    }
  };
  fullCost();
  if (total === 0) return gridFromCells(cells, W, H);
  let nodes = 0;
  const MAX_NODES = 3000;
  // Cost delta of flipping one cell, without committing the flip.
  const flipDelta = (idx, y, x) => {
    cells[idx] ^= 1;
    const nR = minFlips(cells, y * W, 1, W, p.rows[y]);
    const nC = minFlips(cells, x, W, H, p.cols[x]);
    const delta = nR - rc[y] + (nC - cc[x]);
    cells[idx] ^= 1;
    return { nR, nC, delta };
  };
  const search = (depth) => {
    if (++nodes > MAX_NODES) return null;
    if (total === 0) return gridFromCells(cells, W, H);
    if (depth === 0) return null;
    // First violated line (rows first, then columns).
    let lineIsRow = true;
    let li = -1;
    for (let y = 0; y < H; y++) if (rc[y] > 0) { li = y; break; }
    if (li < 0) {
      lineIsRow = false;
      for (let x = 0; x < W; x++) if (cc[x] > 0) { li = x; break; }
    }
    if (li < 0) return null;
    const L = lineIsRow ? W : H;
    const cands = [];
    for (let t = 0; t < L; t++) {
      const idx = lineIsRow ? li * W + t : t * W + li;
      const y = lineIsRow ? li : t;
      const x = lineIsRow ? t : li;
      const { nR, nC, delta } = flipDelta(idx, y, x);
      if (delta <= 1) cands.push({ idx, y, x, nR, nC, delta });
    }
    cands.sort((a, b) => a.delta - b.delta || a.idx - b.idx);
    for (const c of cands) {
      cells[c.idx] ^= 1;
      const oldR = rc[c.y];
      const oldC = cc[c.x];
      rc[c.y] = c.nR;
      cc[c.x] = c.nC;
      total += c.delta;
      const r = search(depth - 1);
      if (r) return r;
      cells[c.idx] ^= 1;
      rc[c.y] = oldR;
      cc[c.x] = oldC;
      total -= c.delta;
    }
    return null;
  };
  return search(maxDepth);
}

// ---------------------------------------------------------------------------
// Solve one puzzle. Work budget is counted in line solves / BP line-DP
// evaluations (never the clock, so two runs agree byte for byte).
// Phases: (A) belief-propagation decimation, fixing every cell both factors
// agree is near-certain; (B) annealing over the remaining core, then a
// hint-guided DFS finish; (C) a bounded number of single-cell BP fixes with
// backtracking, each followed by another finish attempt.
// Small puzzles skip straight to plain DFS, which settles them in ms.
// ---------------------------------------------------------------------------
const CERT = 0.995;
const BP_MAX_ITER = 30;
const BP_DAMP = 0.5;
const DFS_NODES = 1500;

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// The unknown cell the current BP beliefs are most sure about, with its
// preferred value. Used both by decimation (Phase A) and by the single-cell
// fixes (Phase C).
function bestBeliefCell(bp, grid) {
  let bestCell = -1;
  let bestConf = -1;
  let bestVal = FILLED;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const b = bp.belief(grid, i);
    const conf = Math.abs(b - 0.5);
    if (conf > bestConf) {
      bestConf = conf;
      bestCell = i;
      bestVal = b > 0.5 ? FILLED : EMPTY;
    }
  }
  return { cell: bestCell, value: bestVal, conf: bestConf };
}

function solvePuzzle(p, budget) {
  const { width: W, height: H } = p;
  const cells = W * H;
  let work = 0;
  const grid = new Int8Array(cells);
  const first = propagate(p, grid, budget);
  work += first.work;
  if (first.status === 'solved') return { grid, solved: true, work };
  if (first.status === 'contradiction') return { grid, solved: false, work };

  // Small puzzles (the 15-30 tiers): plain DFS settles them in ms.
  // Medium/large puzzles are line-unsolvable and need BP + annealing.
  if (cells <= 1000) {
    const d = dfsPlain(p, 200000, budget - work);
    work += d.work;
    if (d.sol) return { grid: d.sol, solved: true, work };
    return { grid, solved: false, work };
  }

  const bp = makeBP(p);
  const trail = []; // {snap, cell, value, flipped}
  const decide = (cell, value) => {
    trail.push({ snap: grid.slice(), cell, value, flipped: false });
    grid[cell] = value;
    const r = propagate(p, grid, budget - work);
    work += r.work;
    return r.status;
  };
  const backtrack = () => {
    while (trail.length > 0) {
      const d = trail.pop();
      if (!d.flipped) {
        grid.set(d.snap);
        grid[d.cell] = d.value === FILLED ? EMPTY : FILLED;
        d.flipped = true;
        trail.push(d);
        const r = propagate(p, grid, budget - work);
        work += r.work;
        if (r.status === 'contradiction') continue;
        if (r.status === 'solved') return 'solved';
        return 'stuck';
      }
      grid.set(d.snap);
    }
    return 'exhausted';
  };

  let finishCalls = 0;
  const finishAttempt = (seedSalt) => {
    if (finishCalls >= 4 || work >= budget) return null;
    finishCalls++;
    const sa = solveSACore(p, grid, 250000, (puzzleHash(p) ^ (0x9e3779b9 + seedSalt * 0x85ebca6b)) >>> 0);
    work += Math.floor(sa.moves / 4);
    if (sa.sol) return sa.sol;
    if (sa.best >= 0 && sa.best <= 8 && sa.bestCells) {
      const rep = repairFromHint(p, sa.bestCells, 8);
      if (rep) return rep;
      const hint = gridFromCells(sa.bestCells, W, H);
      const d = dfsGuided(p, grid, hint, DFS_NODES, budget - work);
      work += d.work;
      if (d.sol) return d.sol;
    }
    return null;
  };

  // Phase A: BP decimation.
  let rounds = 0;
  let stalled = false;
  while (rounds < 50 && work < budget) {
    rounds++;
    const br = bp.run(grid, BP_MAX_ITER, BP_DAMP, budget - work);
    work += br.work;
    if (!br.ok) {
      const b = backtrack();
      if (b === 'solved') return { grid, solved: true, work };
      if (b === 'exhausted') return { grid, solved: false, work };
      bp.reset();
      continue;
    }
    const snap = grid.slice();
    const pick = bestBeliefCell(bp, grid);
    let fixed = 0;
    for (let i = 0; i < cells; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const b = bp.belief(grid, i);
      if (b > CERT || b < 1 - CERT) {
        grid[i] = b > 0.5 ? FILLED : EMPTY;
        fixed++;
      }
    }
    if (fixed === 0) {
      stalled = true;
      break;
    }
    const r = propagate(p, grid, budget - work);
    work += r.work;
    if (r.status === 'solved') return { grid, solved: true, work };
    if (r.status === 'contradiction') {
      // A batch guess was wrong: undo it and decide the single most
      // certain cell instead (backtrackable).
      grid.set(snap);
      const s = decide(pick.cell, pick.value);
      if (s === 'solved') return { grid, solved: true, work };
      if (s === 'contradiction') {
        const b = backtrack();
        if (b === 'solved') return { grid, solved: true, work };
        if (b === 'exhausted') return { grid, solved: false, work };
        bp.reset();
      }
    }
  }

  // Phase B: finish the remaining core.
  if (work < budget) {
    const sol = finishAttempt(1);
    if (sol) return { grid: sol, solved: true, work };
  }

  // Phase C: bounded single-cell fixes, each followed by a finish attempt.
  let attempts = 0;
  while (attempts < 25 && work < budget && countUnknown(grid) > 0) {
    attempts++;
    const br = bp.run(grid, BP_MAX_ITER, BP_DAMP, budget - work);
    work += br.work;
    if (!br.ok) {
      const b = backtrack();
      if (b === 'solved') return { grid, solved: true, work };
      if (b === 'exhausted') break;
      bp.reset();
      continue;
    }
    const pick = bestBeliefCell(bp, grid);
    if (pick.cell < 0) break;
    const s = decide(pick.cell, pick.value);
    if (s === 'solved') return { grid, solved: true, work };
    if (s === 'contradiction') {
      const b = backtrack();
      if (b === 'solved') return { grid, solved: true, work };
      if (b === 'exhausted') break;
      bp.reset();
      continue;
    }
    if (attempts % 5 === 0 || countUnknown(grid) < 150) {
      const sol = finishAttempt(1 + attempts);
      if (sol) return { grid: sol, solved: true, work };
    }
  }
  return { grid, solved: false, work, stalled };
}

// ---------------------------------------------------------------------------
// Main: solve every instance under /input, write /output/<id>/solution.txt.
// Always writes a well-formed grid (unknown cells become '.'), so every
// instance counts as answered even when a puzzle resists solving.
// Work is budgeted per puzzle by size; the whole set is deterministic.
// ---------------------------------------------------------------------------
function renderGrid(p, grid) {
  const out = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
for (const id of ids) {
  const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const cells = p.width * p.height;
  // Per-puzzle work budget scales with size; total stays well inside the
  // 60s wall on one CPU (calibrated on the practice set, see handover).
  const budget = cells <= 1000 ? 200000 : 250000;
  const { grid } = solvePuzzle(p, budget);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), renderGrid(p, grid));
}
