// Nonogram solver for make.fun's "Build the best nonogram solver" bounty.
// Written from scratch. Three layers, all deterministic (fixed iteration
// orders, no clock, no randomness; every cut-off is counted in work, never
// in wall time):
//   1. Exact line solving (DP over block placements) propagated to a fixed
//      point. A line that becomes fully known is verified against its clue
//      on the spot, so a wrong assignment is caught the moment it completes
//      a line instead of surfacing much later.
//   2. Belief propagation over the row/column clue factors (weighted
//      forward-backward marginals per line), with decimation: the most
//      confident cells are fixed in batches, with a checkpoint stack that
//      halves a contradicting batch and flips a contradicting single cell.
//      Speed measures (all deterministic, work-counted, no clock): lines
//      whose inputs moved < 1e-3 keep their previous messages, the empty
//      probability is 1 minus the filled one, and a thrashing puzzle
//      aborts after 20 backtracks so one hard instance cannot eat the
//      set's budget.
//   3. Exact depth-first search (propagation + probing) as a fallback for
//      the smaller puzzles.
//
// Usage (Node 22, no dependencies):
//   MAKEFUN_INPUT_DIR=<dir> MAKEFUN_OUTPUT_DIR=<dir> node main.ts
// Defaults: /input and /output. Reads <input>/<id>/puzzle.txt for each id and
// writes <output>/<id>/solution.txt ('#' filled, '.' empty, one line per row).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// Exact line solving
// ---------------------------------------------------------------------------
// solveLine(line, clue, out): every placement of the clue's blocks that agrees
// with the known cells is considered; out[c] is FILLED/EMPTY when all placements
// agree, UNKNOWN otherwise. Returns false on contradiction (no placement fits).

function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const filledBefore = new Int32Array(L + 1);
  const emptyBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;

  const W = L + 1;
  // fwd[j * W + i]: blocks 0..j-1 fit inside [0, i).
  const fwd = new Uint8Array((k + 1) * W);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (line[i - 1] !== FILLED && fwd[base + i - 1]) ok = 1;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) {
          if (fwd[s]) ok = 1;
        } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) {
          ok = 1;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W + L]) return false;

  // bwd[j * W + i]: blocks j..k-1 fit inside [i, L).
  const bwd = new Uint8Array((k + 1) * W);
  for (let i = 0; i <= L; i++) bwd[k * W + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W;
    const next = (j + 1) * W;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) {
          if (bwd[k * W + e]) ok = 1;
        } else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) {
          ok = 1;
        }
      }
      bwd[base + i] = ok;
    }
  }

  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] && bwd[j * W + c + 1]) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  const fillCover = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left =
        j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
      if (!right) continue;
      fillCover[s]++;
      fillCover[e]--;
    }
  }
  let cover = 0;
  for (let c = 0; c < L; c++) {
    cover += fillCover[c];
    const f = cover > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Whether a fully-known line matches its clue exactly.
function fullLineOk(cells, clue) {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point
// ---------------------------------------------------------------------------
// propagate(puzzle, grid, budget, work, dirtyRows, dirtyCols): line-solve dirty
// rows/cols until nothing moves. grid is mutated. A line that is fully known
// is verified against its clue here: a wrong assignment is a contradiction
// the moment it completes a line, not only when the whole grid is filled.
// Returns {status: 'solved'|'stuck'|'contradiction'}; `work` is a shared {n}
// counter of line solves and the budget caps it.

function propagate(puzzle, grid, budget, work, dirtyRows, dirtyCols) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows || new Uint8Array(H).fill(1);
  const colDirty = dirtyCols || new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        if (!fullLineOk(rowBuf, rows[y])) return { status: 'contradiction', line: { kind: 'row', index: y } };
        continue;
      }
      if (++work.n > budget) return { status: 'stuck' };
      if (!solveLine(rowBuf, rows[y], rowOut)) return { status: 'contradiction', line: { kind: 'row', index: y } };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        if (!fullLineOk(colBuf, cols[x])) return { status: 'contradiction', line: { kind: 'col', index: x } };
        continue;
      }
      if (++work.n > budget) return { status: 'stuck' };
      if (!solveLine(colBuf, cols[x], colOut)) return { status: 'contradiction', line: { kind: 'col', index: x } };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck' };
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction' };
}

function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const lineClue = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// ---------------------------------------------------------------------------
// Probing and exact depth-first search (fallback for smaller puzzles)
// ---------------------------------------------------------------------------

function trial(puzzle, grid, cell, value, budget, work) {
  const g = grid.slice();
  g[cell] = value;
  const { width: W, height: H } = puzzle;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const r = propagate(puzzle, g, budget, work, dr, dc);
  return { grid: g, status: r.status };
}

// Probing on `grid` (changed in place): line solving, then each unknown cell
// tried both ways; a value that contradicts is ruled out, and cells both
// trials agree on are kept. Runs until a full pass moves nothing or the
// work budget is spent.
function probe(puzzle, grid, budget, work) {
  let r = propagate(puzzle, grid, budget, work);
  if (r.status !== 'stuck' || work.n > budget) return r;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (work.n > budget) return { status: 'stuck' };
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(puzzle, grid, cell, FILLED, budget, work);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return { status: 'solved' };
      }
      const b = trial(puzzle, grid, cell, EMPTY, budget, work);
      if (work.n > budget) return { status: 'stuck' };
      if (a.status === 'contradiction' && b.status === 'contradiction') {
        return { status: 'contradiction' };
      }
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          r = propagate(puzzle, grid, budget, work);
          if (r.status !== 'stuck') return r;
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: countUnknown(grid) === 0 ? (verify(puzzle, grid) ? 'solved' : 'contradiction') : 'stuck' };
}

// The unknown cell to branch on: the first unknown cell of the line with the
// fewest unknown cells.
function branchCell(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

// Depth-first search for one solution. Probing runs at shallow depths only.
// Work is capped by `budget` (line solves); hitting it returns 'stuck'
// deterministically. `start` is an optional partial grid to search from.
function search(puzzle, budget, probeDepth, start) {
  const work = { n: 0 };
  let out = false;
  const settle = (grid, depth) => {
    const r =
      depth <= probeDepth
        ? probe(puzzle, grid, budget, work)
        : propagate(puzzle, grid, budget, work);
    if (work.n > budget) out = true;
    return r.status;
  };
  const visit = (grid, depth) => {
    if (out) return null;
    const status = settle(grid, depth);
    if (out || status === 'contradiction') return null;
    if (status === 'solved') return grid;
    const cell = branchCell(puzzle, grid);
    if (cell < 0) return null;
    // Planted density is above 0.5, so try filled first.
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const sol = visit(g, depth + 1);
      if (sol) return sol;
      if (out) return null;
    }
    return null;
  };
  const first = start ? start.slice() : new Int8Array(puzzle.width * puzzle.height);
  const sol = visit(first, 0);
  if (sol) return { status: 'solved', grid: sol, work: work.n, complete: true };
  if (out) return { status: 'stuck', grid: first, work: work.n, complete: false };
  return { status: 'contradiction', grid: first, work: work.n, complete: true };
}

// ---------------------------------------------------------------------------
// Belief propagation: weighted forward-backward line marginals.
// ---------------------------------------------------------------------------
// lineMarginals(clue, q, out, S): q[i] is P(cell i filled) as seen by the
// OTHER factor (row vs column), clamped away from 0/1. out[i] is the row (or
// column) factor's message for cell i: P(cell i filled | line clue, q), with
// cell i's own q divided out (the extrinsic message). Verified against
// brute-force enumeration on small lines. The DP is the weighted version of
// solveLine's placement DP: fwd[j][i] is the total weight of the first j
// blocks placed in [0, i), bwd[j][i] the total weight of blocks j..k-1 placed
// in [i, L); a cell's filled weight is the sum over the blocks covering it,
// its empty weight the sum over the splits around it.

function lineMarginals(clue, q, out, S) {
  const L = q.length;
  const k = clue.length;
  const W = L + 1;
  const fwd = S.A;
  const bwd = S.B;
  const w0 = S.w0;
  const w1 = S.w1;
  const pref = S.C;
  for (let i = 0; i < L; i++) {
    const qi = q[i] < 1e-3 ? 1e-3 : q[i] > 0.999 ? 0.999 : q[i];
    w1[i] = qi;
    w0[i] = 1 - qi;
  }
  pref[0] = 1;
  for (let i = 0; i < L; i++) pref[i + 1] = pref[i] * w1[i];
  const prodW1 = (a, b) => pref[b] / pref[a];
  fwd[0] = 1;
  for (let i = 1; i <= L; i++) fwd[i] = fwd[i - 1] * w0[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = fwd[base + i - 1] * w0[i - 1];
      const s = i - len;
      if (s >= 0) {
        const pre = j === 1 ? fwd[s] : s >= 1 ? fwd[prev + s - 1] * w0[s - 1] : 0;
        v += pre * prodW1(s, i);
      }
      fwd[base + i] = v;
    }
  }
  const Z = fwd[k * W + L];
  for (let i = L; i >= 0; i--) bwd[k * W + i] = i === L ? 1 : bwd[k * W + i + 1] * w0[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W;
    const next = (j + 1) * W;
    bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let v = bwd[base + i + 1] * w0[i];
      const e = i + len;
      if (e <= L) {
        const suf = j === k - 1 ? bwd[k * W + e] : e < L ? bwd[next + e + 1] * w0[e] : 0;
        v += suf * prodW1(i, e);
      }
      bwd[base + i] = v;
    }
  }
  const invZ = 1 / Z;
  const fc = S.D;
  for (let i = 0; i <= L; i++) fc[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const left = j === 0 ? fwd[s] : s >= 1 ? fwd[j * W + s - 1] * w0[s - 1] : 0;
      if (left === 0) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W + e] : e < L ? bwd[(j + 1) * W + e + 1] * w0[e] : 0;
      if (right === 0) continue;
      const w = left * prodW1(s, e) * right * invZ;
      fc[s] += w;
      fc[e] -= w;
    }
  }
  let cover = 0;
  for (let i = 0; i < L; i++) {
    cover += fc[i];
    // Filled and empty weights partition the placements, so the empty
    // probability is exactly 1 minus the filled one (up to float error):
    // no second O(k*L) pass over the DP tables is needed.
    const pf = cover;
    const pe = 1 - pf;
    const qi = w1[i];
    const num = pf * (1 - qi);
    const den = num + pe * qi;
    let m = den > 0 ? num / den : 0.5;
    if (m < 1e-4) m = 1e-4;
    else if (m > 0.9999) m = 0.9999;
    out[i] = m;
  }
  return Z;
}

function makeScratch(maxL, maxK) {
  const W = maxL + 1;
  const n = (maxK + 1) * W;
  return {
    A: new Float64Array(n),
    B: new Float64Array(n),
    C: new Float64Array(maxL + 1),
    D: new Float64Array(maxL + 1),
    w0: new Float64Array(maxL),
    w1: new Float64Array(maxL),
  };
}

// ---------------------------------------------------------------------------
// BP + decimation, with checkpoint-stack backtracking.
// ---------------------------------------------------------------------------
// Beliefs are combined row/column messages. Each round runs BP sweeps to
// (near) convergence, then fixes the most confident unknown cells in one
// batch. A batch that contradicts is undone: the batch is halved and retried,
// a contradicting single cell is flipped (sound when the state it extends is
// line-consistent). Backtracking past a fixed cap aborts the attempt (the
// puzzle is left for the fallback), which keeps a thrashing instance from
// eating the whole set's budget. All choices are deterministic.

function solveBP(puzzle, opts = {}) {
  const { width: W, height: H, rows, cols } = puzzle;
  const N = W * H;
  const maxSweeps = opts.maxSweeps || 40;
  const maxRounds = opts.maxRounds || 120;
  const batchCap = opts.batchCap || 60;
  const damping = opts.damping !== undefined ? opts.damping : 0.65;
  const confThreshold = opts.confThreshold !== undefined ? opts.confThreshold : 0.49;
  const workBudget = opts.workBudget || 500000;
  const abortBacktracks = opts.abortBacktracks !== undefined ? opts.abortBacktracks : 20;
  const grid = new Int8Array(N);
  const rowMsg = new Float64Array(N).fill(0.5);
  const colMsg = new Float64Array(N).fill(0.5);
  const belief = new Float64Array(N).fill(0.5);
  const maxK = Math.max(...rows.map((c) => c.length), ...cols.map((c) => c.length));
  const maxL = Math.max(W, H);
  const S = makeScratch(maxL, maxK);
  const qLine = new Float64Array(maxL);
  const outLine = new Float64Array(maxL);
  const work = opts.work || { n: 0 };
  const startWork = work.n;
  let totalSweeps = 0;
  let totalRounds = 0;
  let backtracks = 0;

  const syncFixed = () => {
    for (let i = 0; i < N; i++) {
      if (grid[i] === FILLED) {
        rowMsg[i] = 0.9999;
        colMsg[i] = 0.9999;
      } else if (grid[i] === EMPTY) {
        rowMsg[i] = 1e-4;
        colMsg[i] = 1e-4;
      }
    }
  };
  const resetCells = (cells) => {
    for (const [cell] of cells) {
      if (grid[cell] === UNKNOWN) {
        rowMsg[cell] = 0.5;
        colMsg[cell] = 0.5;
      }
    }
    syncFixed();
  };

  let r = propagate(puzzle, grid, 100000000, work);
  if (r.status === 'solved') return { status: 'solved', grid, rounds: 0, sweeps: 0, work: work.n };
  if (r.status === 'contradiction') return { status: 'contradiction', grid, rounds: 0, sweeps: 0, work: work.n };
  syncFixed();

  const stack = [];
  const repairCount = {};

  // Per-line staleness: a line's marginals are recomputed only when its
  // inputs moved since its last computation. rowStale[y] is the largest
  // |change| of any column message feeding row y (and vice versa); a line
  // whose inputs moved less than 1e-3 keeps its previous messages. This
  // is still deterministic (fixed order, fixed threshold) and cuts the
  // late sweeps of a round, where most lines have settled, to a fraction
  // of their full cost.
  const rowStale = new Float64Array(H);
  const colStale = new Float64Array(W);
  const rowDone = new Uint8Array(H);
  const colDone = new Uint8Array(W);
  const runBP = () => {
    let maxDelta = 0;
    let sweeps = 0;
    rowStale.fill(0);
    colStale.fill(0);
    rowDone.fill(0);
    colDone.fill(0);
    for (let s = 0; s < maxSweeps; s++) {
      sweeps++;
      totalSweeps++;
      maxDelta = 0;
      for (let y = 0; y < H; y++) {
        const base = y * W;
        let allFixed = true;
        for (let x = 0; x < W; x++) {
          qLine[x] = colMsg[base + x];
          if (grid[base + x] === UNKNOWN) allFixed = false;
        }
        if (allFixed) continue;
        if (rowDone[y] && rowStale[y] < 1e-3) continue;
        lineMarginals(rows[y], qLine, outLine, S);
        work.n += 1;
        rowDone[y] = 1;
        rowStale[y] = 0;
        for (let x = 0; x < W; x++) {
          const i = base + x;
          if (grid[i] !== UNKNOWN) continue;
          const nv = (1 - damping) * rowMsg[i] + damping * outLine[x];
          const d = Math.abs(nv - rowMsg[i]);
          if (d > maxDelta) maxDelta = d;
          if (d > colStale[x]) colStale[x] = d;
          rowMsg[i] = nv;
        }
      }
      for (let x = 0; x < W; x++) {
        let allFixed = true;
        for (let y = 0; y < H; y++) {
          qLine[y] = rowMsg[y * W + x];
          if (grid[y * W + x] === UNKNOWN) allFixed = false;
        }
        if (allFixed) continue;
        if (colDone[x] && colStale[x] < 1e-3) continue;
        lineMarginals(cols[x], qLine, outLine, S);
        work.n += 1;
        colDone[x] = 1;
        colStale[x] = 0;
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          if (grid[i] !== UNKNOWN) continue;
          const nv = (1 - damping) * colMsg[i] + damping * outLine[y];
          const d = Math.abs(nv - colMsg[i]);
          if (d > maxDelta) maxDelta = d;
          if (d > rowStale[y]) rowStale[y] = d;
          colMsg[i] = nv;
        }
      }
      for (let i = 0; i < N; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const a = rowMsg[i];
        const b = colMsg[i];
        belief[i] = (a * b) / (a * b + (1 - a) * (1 - b));
      }
      if (maxDelta < 3e-3) break;
      if (work.n - startWork > workBudget) break;
    }
    return { sweeps, maxDelta };
  };

  const applyFixes = (fixes) => {
    const trial = grid.slice();
    for (const [cell, v] of fixes) trial[cell] = v;
    const rr = propagate(puzzle, trial, 100000000, work);
    return { status: rr.status, trial, line: rr.line };
  };

  let round = 0;
  while (round < maxRounds) {
    totalRounds = round + 1;
    if (work.n - startWork > workBudget) {
      return { status: 'stuck', grid, rounds: totalRounds, sweeps: totalSweeps, work: work.n - startWork, backtracks, note: 'workBudget' };
    }
    runBP();
    const conf = [];
    for (let i = 0; i < N; i++) {
      if (grid[i] !== UNKNOWN) continue;
      conf.push([Math.abs(belief[i] - 0.5), i]);
    }
    if (conf.length === 0) {
      return {
        status: verify(puzzle, grid) ? 'solved' : 'contradiction',
        grid,
        rounds: totalRounds,
        sweeps: totalSweeps,
        work: work.n,
        backtracks,
      };
    }
    conf.sort((a, b) => b[0] - a[0]);
    let batch = Math.min(batchCap, conf.filter(([c]) => c > confThreshold).length);
    if (batch === 0) batch = 1;
    const fixes = [];
    for (let t = 0; t < batch; t++) {
      const i = conf[t][1];
      fixes.push([i, belief[i] > 0.5 ? FILLED : EMPTY]);
    }
    const preGrid = grid.slice();
    stack.push({ grid: grid.slice(), fixes, size: batch, flipped: false });
    let res = applyFixes(fixes);
    // A contradicting batch is discarded wholesale (the culprit cell is
    // usually inside it, and retrying its subsets re-plants the error):
    // drop the batch, restore the pre-batch grid, and let the backtrack
    // below retry the previous decision instead. After three discards
    // blamed on the same line, fall through to halving the batch instead.
    if (res.status === 'contradiction' && res.line) {
      const key = res.line.kind + res.line.index;
      repairCount[key] = (repairCount[key] || 0) + 1;
      if (repairCount[key] <= 3) {
        stack.pop();
        grid.set(preGrid);
      }
    }
    while (res.status === 'contradiction') {
      backtracks++;
      if (backtracks > abortBacktracks || work.n - startWork > workBudget || stack.length === 0) {
        return { status: 'stuck', grid, rounds: totalRounds, sweeps: totalSweeps, work: work.n - startWork, backtracks, note: 'thrash-abort' };
      }
      const frame = stack.pop();
      grid.set(frame.grid);
      resetCells(frame.fixes);
      if (frame.size > 1 && !frame.flipped) {
        const half = Math.max(1, (frame.size / 2) | 0);
        const retry = frame.fixes.slice(0, half);
        stack.push({ grid: grid.slice(), fixes: retry, size: half, flipped: false });
        res = applyFixes(retry);
      } else if (!frame.flipped) {
        const [cell, v] = frame.fixes[0];
        const flipped = [[cell, v === FILLED ? EMPTY : FILLED]];
        stack.push({ grid: grid.slice(), fixes: flipped, size: 1, flipped: true });
        res = applyFixes(flipped);
      } else {
        res = { status: 'contradiction' };
      }
    }
    grid.set(res.trial);
    syncFixed();
    if (res.status === 'solved') {
      return { status: 'solved', grid, rounds: totalRounds, sweeps: totalSweeps, work: work.n, backtracks };
    }
    if (countUnknown(grid) === 0) {
      return {
        status: verify(puzzle, grid) ? 'solved' : 'contradiction',
        grid,
        rounds: totalRounds,
        sweeps: totalSweeps,
        work: work.n,
        backtracks,
      };
    }
    round++;
  }
  return { status: 'stuck', grid, rounds: totalRounds, sweeps: totalSweeps, work: work.n, backtracks, note: 'maxRounds' };
}

// ---------------------------------------------------------------------------
// Solve one puzzle, with work budgets scaled to its size.
// ---------------------------------------------------------------------------

// Shared work pool across the whole set: every line solve and every BP line
// marginal counts 1. If the pool runs out, later puzzles fall back to plain
// propagation so the run still answers every instance in format.
const globalWork = { n: 0 };
const GLOBAL_WORK_CAP = 4000000;

function solvePuzzle(puzzle) {
  const cells = puzzle.width * puzzle.height;
  let best = null;
  let bestUnknown = Infinity;
  const consider = (grid) => {
    if (!grid) return;
    const u = countUnknown(grid);
    if (u < bestUnknown) {
      bestUnknown = u;
      best = grid;
    }
  };

  // 1. Plain propagation.
  const g0 = new Int8Array(cells);
  const w0 = { n: 0 };
  const r0 = propagate(puzzle, g0, 200000, w0);
  globalWork.n += w0.n;
  if (r0.status === 'solved') return { grid: g0, solved: true };
  consider(g0);

  // 2. Belief propagation + decimation.
  if (globalWork.n < GLOBAL_WORK_CAP) {
    const bp = solveBP(puzzle, { work: globalWork });
    if (bp.status === 'solved') return { grid: bp.grid, solved: true };
    consider(bp.grid);
  }

  // 3. Exact DFS for the smaller puzzles.
  if (cells <= 2500 && globalWork.n < GLOBAL_WORK_CAP) {
    const budget = cells <= 900 ? 120000 : 300000;
    const probeDepth = cells <= 900 ? 3 : 2;
    const dfs = search(puzzle, budget, probeDepth, best);
    globalWork.n += dfs.work;
    if (dfs.status === 'solved') return { grid: dfs.grid, solved: true };
    consider(dfs.grid);
  }

  // Best effort: the most complete grid seen, unknowns written empty.
  const grid = best || g0;
  return { grid, solved: false };
}

// ---------------------------------------------------------------------------
// Main: one run over the whole set.
// ---------------------------------------------------------------------------

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid, solved } = solvePuzzle(puzzle);
  const lines = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    lines.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
  if (!solved) process.stderr.write(`warning: ${id} unsolved within budget\n`);
}
