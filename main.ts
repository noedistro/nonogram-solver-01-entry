// Nonogram solver: exact line DP propagation + belief propagation + BP-guided exact search.
// Deterministic work budgets only; never reads the clock. Cells: 0 unknown, 1 filled, 2 empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function parsePuzzle(text) {
  const lines = text.split(/\r?\n/).map(s => s.trim()).filter(s => s.length > 0);
  const head = lines[0].split(/\s+/).map(Number);
  const w = head[0] | 0, h = head[1] | 0;
  const clue = s => {
    if (s === undefined) return [];
    const t = s.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number).filter(n => n > 0);
  };
  const rows = [], cols = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]));
  return { w, h, rows, cols };
}

// Exact line solver: forward/backward DP over block placements.
// Writes into out[] the cells every consistent placement agrees on; false on contradiction.
function solveLine(line, clue, out, scr) {
  const L = line.length, k = clue.length;
  const eB = scr.eB, fB = scr.fB;
  eB[0] = 0; fB[0] = 0;
  for (let i = 0; i < L; i++) {
    eB[i + 1] = eB[i] + (line[i] === 2 ? 1 : 0);
    fB[i + 1] = fB[i] + (line[i] === 1 ? 1 : 0);
  }
  const W1 = L + 1, fwd = scr.fwd;
  const cpre = scr.cpre;
  cpre[0] = 0;
  for (let j = 0; j < k; j++) cpre[j + 1] = cpre[j] + clue[j];
  for (let i = 0; i <= L; i++) fwd[i] = fB[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], off = j * W1, poff = (j - 1) * W1;
    const iMin = cpre[j] + j - 1;
    for (let i = 0; i < iMin; i++) fwd[off + i] = 0;
    for (let i = iMin; i <= L; i++) {
      let ok = i > 0 && fwd[off + i - 1] === 1 && line[i - 1] !== 1;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && eB[i] - eB[s] === 0) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== 1 && fwd[poff + s - 1] === 1;
        }
      }
      fwd[off + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2, bwd = scr.bwd, koff = k * W2;
  for (let i = 0; i <= L; i++) bwd[koff + i] = fB[L] - fB[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], off = j * W2, noff = (j + 1) * W2;
    for (let i = L; i >= 0; i--) {
      let ok = i < L && line[i] !== 1 && bwd[off + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && eB[e] - eB[i] === 0) {
          if (j === k - 1) ok = bwd[koff + e] === 1;
          else ok = e < L && line[e] !== 1 && bwd[noff + e + 1] === 1;
        }
      }
      bwd[off + i] = ok ? 1 : 0;
    }
  }
  const canE = scr.canE, mark = scr.mark;
  canE.fill(0, 0, L); mark.fill(0, 0, L + 1);
  for (let c = 0; c < L; c++) {
    if (line[c] === 1) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canE[c] = 1; break; }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const sMin = cpre[j] + j;
    const sMax = L - (cpre[k] - cpre[j] + (k - 1 - j));
    for (let s = sMin; s <= sMax; s++) {
      if (eB[s + len] - eB[s] !== 0) continue;
      const left = j === 0 ? fwd[s] === 1 : (s >= 1 && line[s - 1] !== 1 && fwd[j * W1 + s - 1] === 1);
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[koff + e] === 1 : (e < L && line[e] !== 1 && bwd[(j + 1) * W2 + e + 1] === 1);
      if (!right) continue;
      mark[s]++; mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c];
    const f = run > 0, e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? 0 : (f ? 1 : 2);
  }
  return true;
}

function makeScratch(maxL, maxK) {
  return {
    eB: new Int32Array(maxL + 1), fB: new Int32Array(maxL + 1),
    fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
    canE: new Uint8Array(maxL), mark: new Int32Array(maxL + 1),
    cpre: new Int32Array(maxK + 1),
    line: new Int8Array(maxL), out: new Int8Array(maxL),
    dr: new Uint8Array(maxL), dc: new Uint8Array(maxL),
  };
}

// Propagate dirty lines to a fixed point. Returns 'solved' | 'stuck' | 'contra'.
// work is a shared counter object {n} counting line solves.
function propagate(p, grid, dirtyR, dirtyC, scr, work) {
  const { w, h, rows, cols } = p;
  const line = scr.line, out = scr.out;
  let more = true;
  while (more) {
    more = false;
    for (let y = 0; y < h; y++) {
      if (!dirtyR[y]) continue;
      dirtyR[y] = 0;
      for (let x = 0; x < w; x++) line[x] = grid[y * w + x];
      work.n++;
      if (!solveLine(line.subarray(0, w), rows[y], out, scr)) return 'contra';
      for (let x = 0; x < w; x++) {
        if (out[x] !== line[x]) { grid[y * w + x] = out[x]; dirtyC[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < w; x++) {
      if (!dirtyC[x]) continue;
      dirtyC[x] = 0;
      for (let y = 0; y < h; y++) line[y] = grid[y * w + x];
      work.n++;
      if (!solveLine(line.subarray(0, h), cols[x], out, scr)) return 'contra';
      for (let y = 0; y < h; y++) {
        if (out[y] !== line[y]) { grid[y * w + x] = out[y]; dirtyR[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contra';
}

function lineClueOf(cells, n, isFilled) {
  const out = []; let run = 0;
  for (let i = 0; i < n; i++) {
    if (isFilled(cells[i])) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}
const clueEq = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

function verify(p, grid) {
  const { w, h, rows, cols } = p;
  for (let y = 0; y < h; y++) {
    if (!clueEq(lineClueOf(grid.subarray(y * w, (y + 1) * w), w, v => v === 1), rows[y])) return false;
  }
  const col = new Int8Array(h);
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) col[y] = grid[y * w + x];
    if (!clueEq(lineClueOf(col, h, v => v === 1), cols[x])) return false;
  }
  return true;
}

// ---- Belief propagation over line factors ---------------------------------
// Per line, the block automaton states are (block j, run r), stored flat:
// state index = off[j] + r, where off[j+1] = off[j] + clue[j] + 1 (last block j=k has only r=0).
// Transitions: on empty (j,0)->(j,0) and (j,clue[j])->(j+1,0); on filled (j,r)->(j,r+1) for r<clue[j].
function buildAutomaton(clue) {
  const k = clue.length;
  const off = new Int32Array(k + 2);
  for (let j = 0; j < k; j++) off[j + 1] = off[j] + clue[j] + 1;
  off[k + 1] = off[k] + 1;
  return { clue, k, off, S: off[k + 1] };
}

// Exact marginals P(cell=filled) for one line under independent weights w1[i] (filled weight, empty weight 1).
function lineMarginals(aut, L, w1, alpha, beta, marg) {
  const { clue, k, off, S } = aut;
  alpha.fill(0, 0, (L + 1) * S); beta.fill(0, 0, (L + 1) * S);
  alpha[0] = 1;
  for (let i = 0; i < L; i++) {
    const a = i * S, n = (i + 1) * S, wi = w1[i];
    let sum = 0;
    for (let j = 0; j <= k; j++) {
      const o = off[j];
      // state (j,0): empty stays; filled starts block j
      const a0 = alpha[a + o];
      if (a0) {
        alpha[n + o] += a0;
        if (j < k) alpha[n + o + 1] += a0 * wi;
      }
      if (j < k) {
        const len = clue[j];
        for (let r = 1; r < len; r++) {
          const av = alpha[a + o + r];
          if (av) alpha[n + o + r + 1] += av * wi;
        }
        const aEnd = alpha[a + o + len];
        if (aEnd) alpha[n + off[j + 1]] += aEnd; // empty closes block j
      }
    }
    for (let s = 0; s < S; s++) sum += alpha[n + s];
    if (sum > 0) { const inv = 1 / sum; for (let s = 0; s < S; s++) alpha[n + s] *= inv; }
  }
  beta[L * S + off[k]] = 1;
  if (k > 0) beta[L * S + off[k - 1] + clue[k - 1]] = 1;
  for (let i = L - 1; i >= 0; i--) {
    const b = i * S, n = (i + 1) * S, wi = w1[i];
    let sum = 0;
    for (let j = 0; j <= k; j++) {
      const o = off[j];
      let acc = beta[n + o]; // empty stays in (j,0)
      if (j < k) acc += wi * beta[n + o + 1];
      beta[b + o] = acc; sum += acc;
      if (j < k) {
        const len = clue[j];
        for (let r = 1; r < len; r++) {
          const v = wi * beta[n + o + r + 1];
          beta[b + o + r] = v; sum += v;
        }
        const vEnd = beta[n + off[j + 1]];
        beta[b + o + len] = vEnd; sum += vEnd;
      }
    }
    if (sum > 0) { const inv = 1 / sum; for (let s = 0; s < S; s++) beta[b + s] *= inv; }
  }
  for (let i = 0; i < L; i++) {
    const a = i * S, n = (i + 1) * S, wi = w1[i];
    let m0 = 0, m1 = 0;
    for (let j = 0; j <= k; j++) {
      const o = off[j];
      const a0 = alpha[a + o];
      if (a0) {
        m0 += a0 * beta[n + o];
        if (j < k) m1 += a0 * wi * beta[n + o + 1];
      }
      if (j < k) {
        const len = clue[j];
        for (let r = 1; r < len; r++) {
          const av = alpha[a + o + r];
          if (av) m1 += av * wi * beta[n + o + r + 1];
        }
        const aEnd = alpha[a + o + len];
        if (aEnd) m0 += aEnd * beta[n + off[j + 1]];
      }
    }
    const tot = m0 + m1;
    marg[i] = tot > 0 ? m1 / tot : 0.5;
  }
}

const clampLogit = v => v < -30 ? -30 : (v > 30 ? 30 : v);

// Count lines whose clue the rounded grid violates (BP progress gauge; deterministic).
function countBad(p, grid) {
  const { w, h, rows, cols } = p;
  let bad = 0;
  for (let y = 0; y < h; y++) {
    if (!clueEq(lineClueOf(grid.subarray(y * w, (y + 1) * w), w, v => v === 1), rows[y])) bad++;
  }
  const col = new Int8Array(h);
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) col[y] = grid[y * w + x];
    if (!clueEq(lineClueOf(col, h, v => v === 1), cols[x])) bad++;
  }
  return bad;
}

// Run BP in chunks. fixed: Int8Array (0 free, 1 filled, 2 empty) respected as hard weights.
// Returns {best, final, bestBad}: best = snapshot at the lowest bad-line count, final = last state.
// Runs the full sweep count (BP trajectories oscillate; early stopping loses good basins),
// stopping only when the rounded grid satisfies every clue. Deterministic throughout.
function runBP(p, auts, fixed, maxSweeps, work, damp) {
  const { w, h } = p;
  const N = w * h;
  const mr = new Float64Array(N), mc = new Float64Array(N);
  const maxL = Math.max(w, h);
  let maxS = 0;
  for (const a of auts.rows) maxS = Math.max(maxS, a.S);
  for (const a of auts.cols) maxS = Math.max(maxS, a.S);
  const alpha = new Float64Array((maxL + 1) * maxS);
  const beta = new Float64Array((maxL + 1) * maxS);
  const w1 = new Float64Array(maxL), marg = new Float64Array(maxL);
  const rounded = new Int8Array(N);
  const CHUNK = 10;
  let bestBad = Infinity, stall = 0;
  let bestProb = null;
  const snaps = [];
  const snapshot = () => {
    const pr = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      if (fixed[i] === 1) pr[i] = 1;
      else if (fixed[i] === 2) pr[i] = 0;
      else pr[i] = 1 / (1 + Math.exp(-clampLogit(mr[i] + mc[i])));
    }
    return pr;
  };
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        w1[x] = fixed[i] === 1 ? 1e13 : fixed[i] === 2 ? 1e-13 : Math.exp(clampLogit(mc[i]));
      }
      work.n += 6;
      lineMarginals(auts.rows[y], w, w1, alpha, beta, marg);
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (fixed[i]) continue;
        const m = marg[x] < 1e-12 ? 1e-12 : marg[x] > 1 - 1e-12 ? 1 - 1e-12 : marg[x];
        mr[i] = damp * mr[i] + (1 - damp) * (Math.log(m / (1 - m)) - mc[i]);
      }
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) {
        const i = y * w + x;
        w1[y] = fixed[i] === 1 ? 1e13 : fixed[i] === 2 ? 1e-13 : Math.exp(clampLogit(mr[i]));
      }
      work.n += 6;
      lineMarginals(auts.cols[x], h, w1, alpha, beta, marg);
      for (let y = 0; y < h; y++) {
        const i = y * w + x;
        if (fixed[i]) continue;
        const m = marg[y] < 1e-12 ? 1e-12 : marg[y] > 1 - 1e-12 ? 1 - 1e-12 : marg[y];
        mc[i] = damp * mc[i] + (1 - damp) * (Math.log(m / (1 - m)) - mr[i]);
      }
    }
    if ((sweep + 1) % CHUNK === 0 || sweep === maxSweeps - 1) {
      for (let i = 0; i < N; i++) rounded[i] = (mr[i] + mc[i]) >= 0 ? 1 : 2;
      for (let i = 0; i < N; i++) if (fixed[i]) rounded[i] = fixed[i];
      const bad = countBad(p, rounded);
      if (bad < bestBad) { bestBad = bad; bestProb = snapshot(); stall = 0; }
      else stall++;
      if ((sweep + 1) % 60 === 0) snaps.push({ prob: snapshot(), bad });
      if (bad === 0) break;
      if (bestBad <= 16 && stall >= 3) break;
      if (stall >= 10 && sweep + 1 >= 200) break;
    }
  }
  const finalProb = snapshot();
  const finalBad = countBad(p, roundedOfProb(finalProb, fixed, N));
  const candidates = [{ prob: finalProb, bad: finalBad }];
  if (bestProb && bestBad !== finalBad) candidates.push({ prob: bestProb, bad: bestBad });
  for (const s of snaps) if (s.bad !== finalBad && s.bad !== bestBad) candidates.push(s);
  candidates.sort((a, b) => a.bad - b.bad);
  return { best: bestProb ?? finalProb, final: finalProb, bestBad, candidates };
}

function roundedOfProb(prob, fixed, N) {
  const g = new Int8Array(N);
  for (let i = 0; i < N; i++) g[i] = prob[i] >= 0.5 ? 1 : 2;
  for (let i = 0; i < N; i++) if (fixed[i]) g[i] = fixed[i];
  return g;
}

// ---- Exact DFS guided by BP probabilities ---------------------------------
function pickBranchCell(p, grid, prob) {
  const { w, h } = p;
  let bestLineCount = Infinity, bestCell = -1, bestScore = Infinity;
  const rowCnt = new Int32Array(h), colCnt = new Int32Array(w);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (grid[y * w + x] === 0) { rowCnt[y]++; colCnt[x]++; }
  for (let y = 0; y < h; y++) if (rowCnt[y] > 0 && rowCnt[y] < bestLineCount) bestLineCount = rowCnt[y];
  for (let x = 0; x < w; x++) if (colCnt[x] > 0 && colCnt[x] < bestLineCount) bestLineCount = colCnt[x];
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== 0) continue;
    const y = (i / w) | 0, x = i % w;
    if (rowCnt[y] !== bestLineCount && colCnt[x] !== bestLineCount) continue;
    const s = Math.abs(prob[i] - 0.5);
    if (s < bestScore) { bestScore = s; bestCell = i; }
  }
  return bestCell;
}

// Limited probing: try candidate cells both ways; a contradicting value fixes the other.
function probeNode(p, grid, prob, scr, work, maxCells, budget) {
  const { w, h } = p;
  for (let round = 0; round < 4; round++) {
    const cell0 = pickBranchCell(p, grid, prob);
    if (cell0 < 0) return 'solved';
    // candidates: unknown cells on the lines with the fewest unknowns, most uncertain first
    const rowCnt = new Int32Array(h), colCnt = new Int32Array(w);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (grid[y * w + x] === 0) { rowCnt[y]++; colCnt[x]++; }
    let minCnt = Infinity;
    for (let y = 0; y < h; y++) if (rowCnt[y] > 0 && rowCnt[y] < minCnt) minCnt = rowCnt[y];
    for (let x = 0; x < w; x++) if (colCnt[x] > 0 && colCnt[x] < minCnt) minCnt = colCnt[x];
    const cand = [];
    const seen = new Uint8Array(grid.length);
    for (let y = 0; y < h; y++) if (rowCnt[y] === minCnt) {
      for (let x = 0; x < w; x++) { const i = y * w + x; if (grid[i] === 0 && !seen[i]) { seen[i] = 1; cand.push(i); } }
    }
    for (let x = 0; x < w; x++) if (colCnt[x] === minCnt) {
      for (let y = 0; y < h; y++) { const i = y * w + x; if (grid[i] === 0 && !seen[i]) { seen[i] = 1; cand.push(i); } }
    }
    cand.sort((a, b) => Math.abs(prob[a] - 0.5) - Math.abs(prob[b] - 0.5));
    let changed = false;
    for (const cell of cand.slice(0, maxCells)) {
      if (grid[cell] !== 0) continue;
      if (budget && work.n > budget.cap) { budget.incomplete = true; return 'stuck'; }
      let contra1 = false, contra2 = false, g1 = null, g2 = null;
      for (const v of [1, 2]) {
        const g = grid.slice(); g[cell] = v;
        const dr = new Uint8Array(h), dc = new Uint8Array(w);
        dr[(cell / w) | 0] = 1; dc[cell % w] = 1;
        const st = propagate(p, g, dr, dc, scr, work);
        if (st === 'solved') { grid.set(g); return 'solved'; }
        if (st === 'contra') { if (v === 1) contra1 = true; else contra2 = true; }
        else if (v === 1) g1 = g; else g2 = g;
      }
      if (contra1 && contra2) return 'contra';
      if (contra1) { grid.set(g2); changed = true; }
      else if (contra2) { grid.set(g1); changed = true; }
      else if (g1 && g2) {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === 0 && g1[i] !== 0 && g1[i] === g2[i]) { grid[i] = g1[i]; changed = true; }
        }
        if (changed) {
          const dr = new Uint8Array(h).fill(1), dc = new Uint8Array(w).fill(1);
          const st = propagate(p, grid, dr, dc, scr, work);
          if (st !== 'stuck') return st;
        }
      }
    }
    if (!changed) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contra';
}

// Full probing: every unknown cell tried both ways (most uncertain first); a contradicting
// value fixes the other, cells both trials agree on are fixed, repeat until nothing moves.
function probeFull(p, grid, prob, scr, work, budget, order) {
  const { w, h } = p;
  const dr = scr.dr, dc = scr.dc;
  for (let moved = true; moved;) {
    moved = false;
    for (const cell of order) {
      if (grid[cell] !== 0) continue;
      if (work.n > budget.cap) { budget.incomplete = true; return 'stuck'; }
      let g1 = null, g2 = null, contra1 = false, contra2 = false;
      for (const v of [1, 2]) {
        const g = grid.slice(); g[cell] = v;
        dr.fill(0, 0, h); dc.fill(0, 0, w);
        dr[(cell / w) | 0] = 1; dc[cell % w] = 1;
        const st = propagate(p, g, dr, dc, scr, work);
        if (st === 'solved') { grid.set(g); return 'solved'; }
        if (st === 'contra') { if (v === 1) contra1 = true; else contra2 = true; }
        else if (v === 1) g1 = g; else g2 = g;
      }
      if (contra1 && contra2) return 'contra';
      if (contra1) { grid.set(g2); moved = true; continue; }
      if (contra2) { grid.set(g1); moved = true; continue; }
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === 0 && g1[i] !== 0 && g1[i] === g2[i]) { grid[i] = g1[i]; changed = true; }
      }
      if (changed) {
        moved = true;
        dr.fill(1, 0, h); dc.fill(1, 0, w);
        const st = propagate(p, grid, dr, dc, scr, work);
        if (st !== 'stuck') return st;
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contra';
}

// Placement counting/enumeration over the flat block automaton (state off[j]+r).
// Filled: r<clue[j] -> +1. Empty: r==0 -> same, r==clue[j] -> off[j+1].
// Accept at end: state off[k] (all blocks closed) or off[k]-1 (last block ends at L).
function countPlacements(aut, line, L, cap) {
  const { clue, k, off, S } = aut;
  let cur = new Float64Array(S), nxt = new Float64Array(S);
  cur[0] = 1;
  for (let i = 0; i < L; i++) {
    nxt.fill(0);
    const c = line[i];
    for (let j = 0; j <= k; j++) {
      const base = off[j];
      const maxR = j < k ? clue[j] : 0;
      for (let r = 0; r <= maxR; r++) {
        const s = base + r, v = cur[s];
        if (!v) continue;
        if (c !== 2 && r < maxR) nxt[s + 1] = Math.min(cap, nxt[s + 1] + v);
        if (c !== 1) {
          if (r === 0) nxt[s] = Math.min(cap, nxt[s] + v);
          else if (r === maxR && j < k) nxt[off[j + 1]] = Math.min(cap, nxt[off[j + 1]] + v);
        }
      }
    }
    const t = cur; cur = nxt; nxt = t;
  }
  let total = cur[off[k]];
  if (k > 0) total += cur[off[k] - 1];
  return Math.min(cap, total);
}

function enumPlacements(aut, line, L, limit) {
  const { clue, k, off, S } = aut;
  const can = new Uint8Array((L + 1) * S);
  can[L * S + off[k]] = 1;
  if (k > 0) can[L * S + off[k] - 1] = 1;
  for (let i = L - 1; i >= 0; i--) {
    const c = line[i];
    for (let j = 0; j <= k; j++) {
      const base = off[j];
      const maxR = j < k ? clue[j] : 0;
      for (let r = 0; r <= maxR; r++) {
        const s = base + r;
        let ok = 0;
        if (c !== 2 && r < maxR && can[(i + 1) * S + s + 1]) ok = 1;
        if (!ok && c !== 1) {
          if (r === 0 && can[(i + 1) * S + s]) ok = 1;
          else if (r === maxR && j < k && can[(i + 1) * S + off[j + 1]]) ok = 1;
        }
        can[i * S + s] = ok;
      }
    }
  }
  const out = [];
  const cur = new Int8Array(L);
  const rec = (i, s) => {
    if (out.length >= limit) return;
    if (i === L) { out.push(cur.slice()); return; }
    // decode state
    let j = 0;
    while (j < k && s >= off[j + 1]) j++;
    const r = s - off[j];
    const maxR = j < k ? clue[j] : 0;
    const c = line[i];
    if (c !== 2 && r < maxR && can[(i + 1) * S + s + 1]) { cur[i] = 1; rec(i + 1, s + 1); }
    if (out.length >= limit) return;
    if (c !== 1) {
      if (r === 0 && can[(i + 1) * S + s]) { cur[i] = 2; rec(i + 1, s); }
      else if (r === maxR && j < k && can[(i + 1) * S + off[j + 1]]) { cur[i] = 2; rec(i + 1, off[j + 1]); }
    }
  };
  if (can[0]) rec(0, 0);
  return out;
}

function dfs(p, grid, prob, scr, work, budget, depth, order, auts) {
  if (work.n > budget.cap) { budget.incomplete = true; return null; }
  budget.nodes++;
  const { w, h } = p;
  let unk = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) unk++;
  let st = 'stuck';
  if (unk <= 260) st = probeFull(p, grid, prob, scr, work, budget, order);
  else if (unk <= 650) st = probeNode(p, grid, prob, scr, work, 20, budget);
  if (st === 'solved') return grid;
  if (st === 'contra') return null;
  if (budget.incomplete) return null;
  // Placement branching: among the lines with the fewest unknowns, branch over the
  // placements of the line with the fewest consistent placements when that count is
  // small — far stronger than single-cell branching on hard instances.
  if (auts) {
    const rowCnt = new Int32Array(h), colCnt = new Int32Array(w);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (grid[y * w + x] === 0) { rowCnt[y]++; colCnt[x]++; }
    const candLines = [];
    for (let y = 0; y < h; y++) if (rowCnt[y] > 0) candLines.push({ kind: 0, idx: y, cnt: rowCnt[y] });
    for (let x = 0; x < w; x++) if (colCnt[x] > 0) candLines.push({ kind: 1, idx: x, cnt: colCnt[x] });
    candLines.sort((a, b) => a.cnt - b.cnt);
    let best = null;
    const line = scr.line;
    for (const cl of candLines.slice(0, 6)) {
      const L = cl.kind === 0 ? w : h;
      for (let i = 0; i < L; i++) line[i] = cl.kind === 0 ? grid[cl.idx * w + i] : grid[i * w + cl.idx];
      work.n += 2;
      const c = countPlacements(cl.kind === 0 ? auts.rows[cl.idx] : auts.cols[cl.idx], line.subarray(0, L), L, 65);
      if (c === 0) return null;
      if (c > 1 && (!best || c < best.c)) best = { ...cl, c, L };
      if (best && best.c <= 4) break;
    }
    if (best && best.c <= 64) {
      const { kind, idx, L } = best;
      for (let i = 0; i < L; i++) line[i] = kind === 0 ? grid[idx * w + i] : grid[i * w + idx];
      const placements = enumPlacements(kind === 0 ? auts.rows[idx] : auts.cols[idx], line.subarray(0, L), L, 64);
      const scored = placements.map(pl => {
        let s = 0;
        for (let i = 0; i < L; i++) {
          const gi = kind === 0 ? idx * w + i : i * w + idx;
          const pr = prob[gi] < 0.000001 ? 0.000001 : prob[gi] > 0.999999 ? 0.999999 : prob[gi];
          s += pl[i] === 1 ? Math.log(pr) : Math.log(1 - pr);
        }
        return { pl, s };
      }).sort((a, b) => b.s - a.s);
      for (const { pl } of scored) {
        const g = grid.slice();
        const dr = new Uint8Array(h), dc = new Uint8Array(w);
        for (let i = 0; i < L; i++) {
          const gi = kind === 0 ? idx * w + i : i * w + idx;
          g[gi] = pl[i];
          if (kind === 0) dc[i] = 1; else dr[i] = 1;
        }
        if (kind === 0) dr[idx] = 1; else dc[idx] = 1;
        st = propagate(p, g, dr, dc, scr, work);
        if (st === 'solved') return g;
        if (st === 'contra') continue;
        const r = dfs(p, g, prob, scr, work, budget, depth + 1, order, auts);
        if (r) return r;
        if (budget.incomplete) return null;
      }
      return null;
    }
  }
  const cell = pickBranchCell(p, grid, prob);
  if (cell < 0) return verify(p, grid) ? grid : null;
  const vals = prob[cell] >= 0.5 ? [1, 2] : [2, 1];
  for (const v of vals) {
    const g = grid.slice(); g[cell] = v;
    const dr = new Uint8Array(h), dc = new Uint8Array(w);
    dr[(cell / w) | 0] = 1; dc[cell % w] = 1;
    st = propagate(p, g, dr, dc, scr, work);
    if (st === 'solved') return g;
    if (st === 'contra') continue;
    const r = dfs(p, g, prob, scr, work, budget, depth + 1, order, auts);
    if (r) return r;
    if (budget.incomplete) return null;
  }
  return null;
}

function attemptDFS(p, fixed, prob, scr, work, cap, auts) {
  const { w, h } = p;
  const grid = fixed.slice();
  const dr = new Uint8Array(h).fill(1), dc = new Uint8Array(w).fill(1);
  const st = propagate(p, grid, dr, dc, scr, work);
  if (st === 'solved') return { grid, complete: true };
  if (st === 'contra') return { grid: null, complete: true };
  const budget = { cap, nodes: 0, incomplete: false };
  const order = [];
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) order.push(i);
  order.sort((a, b) => Math.abs(prob[a] - 0.5) - Math.abs(prob[b] - 0.5));
  const r = dfs(p, grid, prob, scr, work, budget, 0, order, auts);
  return { grid: r, complete: !budget.incomplete };
}

// ---- Min-conflicts local search --------------------------------------------
// Line cost = min cell flips to satisfy the clue (DP over the block automaton with
// forward/backward min-cost tables, giving exact flip deltas in O(S) per cell).
// Deterministic PRNG seeded from the puzzle content. The best grid found is then
// handed to exact residual search with only bad-line cells left free.
function lineTables(aut, line, L, F, B) {
  const { clue, k, off, S } = aut;
  const INF = 1e9;
  for (let s = 0; s < S; s++) F[s] = INF;
  F[0] = 0;
  for (let i = 0; i < L; i++) {
    const c = line[i];
    for (let s = 0; s < S; s++) F[(i + 1) * S + s] = INF;
    for (let j = 0; j <= k; j++) {
      const maxR = j < k ? clue[j] : 0;
      for (let r = 0; r <= maxR; r++) {
        const s = off[j] + r, v = F[i * S + s];
        if (v >= INF) continue;
        if (r < maxR) { const t = s + 1; F[(i + 1) * S + t] = Math.min(F[(i + 1) * S + t], v + (c === 1 ? 0 : 1)); }
        if (r === 0) { F[(i + 1) * S + s] = Math.min(F[(i + 1) * S + s], v + (c === 2 ? 0 : 1)); }
        else if (r === maxR && j < k) { const t = off[j + 1]; F[(i + 1) * S + t] = Math.min(F[(i + 1) * S + t], v + (c === 2 ? 0 : 1)); }
      }
    }
  }
  for (let s = 0; s < S; s++) B[L * S + s] = INF;
  B[L * S + off[k]] = 0;
  if (k > 0) B[L * S + off[k] - 1] = 0;
  for (let i = L - 1; i >= 0; i--) {
    const c = line[i];
    for (let j = 0; j <= k; j++) {
      const maxR = j < k ? clue[j] : 0;
      for (let r = 0; r <= maxR; r++) {
        const s = off[j] + r;
        let v = INF;
        if (r < maxR) v = Math.min(v, (c === 1 ? 0 : 1) + B[(i + 1) * S + s + 1]);
        if (r === 0) v = Math.min(v, (c === 2 ? 0 : 1) + B[(i + 1) * S + s]);
        else if (r === maxR && j < k) v = Math.min(v, (c === 2 ? 0 : 1) + B[(i + 1) * S + off[j + 1]]);
        B[i * S + s] = v;
      }
    }
  }
  return Math.min(F[L * S + off[k]], k > 0 ? F[L * S + off[k] - 1] : INF);
}

function flipCost(aut, line, L, F, B, i) {
  const { clue, k, off, S } = aut;
  const c = line[i] === 1 ? 2 : 1;
  let best = 1e9;
  for (let j = 0; j <= k; j++) {
    const maxR = j < k ? clue[j] : 0;
    for (let r = 0; r <= maxR; r++) {
      const s = off[j] + r, f = F[i * S + s];
      if (f >= 1e9) continue;
      if (c === 1 && r < maxR) best = Math.min(best, f + B[(i + 1) * S + s + 1]);
      if (c === 2) {
        if (r === 0) best = Math.min(best, f + B[(i + 1) * S + s]);
        else if (r === maxR && j < k) best = Math.min(best, f + B[(i + 1) * S + off[j + 1]]);
      }
    }
  }
  return best;
}

function localSearch(p, auts, startGrid, work, capEnd, seedInit) {
  const { w, h } = p;
  const N = w * h;
  let seed = seedInit >>> 0 || 1;
  const rnd = () => { seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5; seed >>>= 0; return seed / 4294967296; };
  const grid = startGrid.slice();
  const maxL = Math.max(w, h);
  let maxS = 0;
  for (const a of auts.rows) maxS = Math.max(maxS, a.S);
  for (const a of auts.cols) maxS = Math.max(maxS, a.S);
  const F = new Float64Array((maxL + 1) * maxS), B = new Float64Array((maxL + 1) * maxS);
  const F2 = new Float64Array((maxL + 1) * maxS), B2 = new Float64Array((maxL + 1) * maxS);
  const line = new Int8Array(maxL);
  const rowCost = new Int32Array(h), colCost = new Int32Array(w);
  const tabu = new Int32Array(N);
  const computeCosts = () => {
    let total = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) line[x] = grid[y * w + x];
      rowCost[y] = lineTables(auts.rows[y], line, w, F, B);
      total += rowCost[y];
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) line[y] = grid[y * w + x];
      colCost[x] = lineTables(auts.cols[x], line, h, F, B);
      total += colCost[x];
    }
    work.n += 300;
    return total;
  };
  let total = computeCosts();
  let best = total, bestGrid = grid.slice();
  let sinceImprove = 0;
  for (let step = 0; total > 0 && work.n < capEnd; step++) {
    work.n += 65;
    const bad = [];
    for (let y = 0; y < h; y++) if (rowCost[y] > 0) bad.push(y);
    for (let x = 0; x < w; x++) if (colCost[x] > 0) bad.push(h + x);
    const pick = bad[Math.floor(rnd() * bad.length)];
    const isRow = pick < h;
    const idx = isRow ? pick : pick - h;
    const L = isRow ? w : h;
    const aut = isRow ? auts.rows[idx] : auts.cols[idx];
    for (let i = 0; i < L; i++) line[i] = isRow ? grid[idx * w + i] : grid[i * w + idx];
    const baseCost = lineTables(aut, line, L, F, B);
    const cands = [];
    for (let i = 0; i < L; i++) {
      cands.push({ i, dRow: flipCost(aut, line, L, F, B, i) - baseCost });
    }
    cands.sort((a, b) => a.dRow - b.dRow);
    let chosen = null;
    if (rnd() < 0.08) {
      chosen = cands[Math.floor(rnd() * cands.length)];
    } else {
      let bestDelta = Infinity;
      for (const c of cands.slice(0, 12)) {
        const gi = isRow ? idx * w + c.i : c.i * w + idx;
        if (tabu[gi] > step && total + c.dRow >= best) continue;
        const ox = gi % w, oy = (gi / w) | 0;
        const aut2 = isRow ? auts.cols[ox] : auts.rows[oy];
        const L2 = isRow ? h : w;
        const pos2 = isRow ? oy : ox;
        for (let t = 0; t < L2; t++) line[t] = isRow ? grid[t * w + ox] : grid[oy * w + t];
        const base2 = lineTables(aut2, line, L2, F2, B2);
        const delta = c.dRow + flipCost(aut2, line, L2, F2, B2, pos2) - base2;
        if (delta < bestDelta) { bestDelta = delta; chosen = c; }
      }
      if (!chosen) chosen = cands[0];
    }
    const gi = isRow ? idx * w + chosen.i : chosen.i * w + idx;
    grid[gi] = grid[gi] === 1 ? 2 : 1;
    tabu[gi] = step + 7;
    const gx = gi % w, gy = (gi / w) | 0;
    for (let x = 0; x < w; x++) line[x] = grid[gy * w + x];
    const nr = lineTables(auts.rows[gy], line, w, F, B);
    total += nr - rowCost[gy]; rowCost[gy] = nr;
    for (let y = 0; y < h; y++) line[y] = grid[y * w + gx];
    const nc = lineTables(auts.cols[gx], line, h, F, B);
    total += nc - colCost[gx]; colCost[gx] = nc;
    if (total < best) { best = total; bestGrid = grid.slice(); sinceImprove = 0; }
    else sinceImprove++;
    if (sinceImprove > 2500) {
      grid.set(bestGrid);
      // perturb: flip random cells on bad lines of the best grid
      total = computeCosts();
      const badCells = [];
      for (let y = 0; y < h; y++) if (rowCost[y] > 0) for (let x = 0; x < w; x++) badCells.push(y * w + x);
      for (let x = 0; x < w; x++) if (colCost[x] > 0) for (let y = 0; y < h; y++) badCells.push(y * w + x);
      const flips = 4 + Math.floor(rnd() * 16);
      for (let f = 0; f < flips && badCells.length; f++) {
        const i = badCells[Math.floor(rnd() * badCells.length)];
        grid[i] = grid[i] === 1 ? 2 : 1;
      }
      total = computeCosts();
      sinceImprove = 0;
    }
  }
  return { grid: bestGrid, cost: best, rowCost, colCost };
}

// Exact residual search around an LS grid: cells outside bad lines (expanded by
// radius) are fixed to the LS values; DFS/SAT solve the rest.
function lsResidual(p, auts, ls, prob, scr, work, capEnd) {
  const { w, h } = p;
  if (ls.cost === 0) return verify(p, ls.grid) ? ls.grid : null;
  const { rowCost, colCost } = ls;
  for (const radius of [0, 1, 2, 3]) {
    if (work.n > capEnd) return null;
    const expR = new Uint8Array(h), expC = new Uint8Array(w);
    for (let y = 0; y < h; y++) if (rowCost[y] > 0) for (let d = -radius; d <= radius; d++) if (y + d >= 0 && y + d < h) expR[y + d] = 1;
    for (let x = 0; x < w; x++) if (colCost[x] > 0) for (let d = -radius; d <= radius; d++) if (x + d >= 0 && x + d < w) expC[x + d] = 1;
    const fixed = new Int8Array(w * h);
    let freeCount = 0;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (expR[y] || expC[x]) freeCount++;
      else fixed[i] = ls.grid[i];
    }
    if (freeCount > 2500 && radius < 3) continue;
    const att = attemptDFS(p, fixed, prob, scr, work, Math.min(capEnd, work.n + 150000), auts);
    if (att.grid) return att.grid;
    if (!att.complete) {
      // DFS exploded on this radius: try SAT with the same fixing
      const satEnc = encodeSAT(p);
      work.n += Math.floor(satEnc.clauses.length / 3);
      const r = satCall(p, satEnc, prob, fixed, work, 30000, capEnd - work.n);
      if (r.grid) return r.grid;
      return null;
    }
  }
  return null;
}

// ---- CDCL SAT stage --------------------------------------------------------
// Block-start encoding: cell vars 1..N, per line per block a start variable per feasible
// start position. Exactly-one start per block (sequential counter), start implies its
// cells filled and neighbours empty, filled cell implies a covering start, block order
// via threshold variables. CDCL with watched literals, 1UIP learning, VSIDS, phase
// saving, Luby restarts, learnt-clause minimization and LBD-based deletion. Decisions
// branch on cell variables only; BP probabilities seed phases and activities.
function encodeSAT(p) {
  const { w, h, rows, cols } = p;
  const N = w * h;
  let nVars = N;
  const clauses = [];
  const add = (...lits) => clauses.push(lits);
  function encodeLine(cells, clue) {
    const L = cells.length, k = clue.length;
    if (k === 0) { for (const c of cells) add(-c); return; }
    const cpre = [0];
    for (let j = 0; j < k; j++) cpre.push(cpre[j] + clue[j]);
    const starts = [];
    for (let j = 0; j < k; j++) {
      const sMin = cpre[j] + j;
      const sMax = L - (cpre[k] - cpre[j] + (k - 1 - j));
      const arr = [];
      for (let s = sMin; s <= sMax; s++) arr.push(++nVars);
      starts.push({ arr, sMin });
      add(...arr);
      if (arr.length > 1) {
        const aux = [];
        for (let a = 0; a < arr.length - 1; a++) aux.push(++nVars);
        add(-arr[0], aux[0]);
        add(-arr[arr.length - 1], -aux[aux.length - 1]);
        for (let a = 1; a < arr.length - 1; a++) {
          add(-arr[a], aux[a]);
          add(-aux[a - 1], aux[a]);
          add(-arr[a], -aux[a - 1]);
        }
      }
      for (let a = 0; a < arr.length; a++) {
        const s = sMin + a, sv = arr[a], len = clue[j];
        for (let c = s; c < s + len; c++) add(-sv, cells[c]);
        if (s > 0) add(-sv, -cells[s - 1]);
        if (s + len < L) add(-sv, -cells[s + len]);
      }
      if (j > 0) {
        const prev = starts[j - 1], plen = clue[j - 1];
        const thr = new Map();
        const getT = t => { if (!thr.has(t)) thr.set(t, ++nVars); return thr.get(t); };
        for (let a = 0; a < prev.arr.length; a++) {
          const ps = prev.sMin + a;
          add(-prev.arr[a], getT(ps));
          if (a > 0) {
            add(-getT(prev.sMin + a - 1), getT(ps));
            add(-getT(ps), getT(prev.sMin + a - 1), prev.arr[a]);
          } else {
            add(-getT(ps), prev.arr[a]);
          }
        }
        for (let b = 0; b < arr.length; b++) {
          const q = sMin + b;
          const t = q - plen - 1;
          if (t >= prev.sMin) add(-arr[b], getT(Math.min(t, prev.sMin + prev.arr.length - 1)));
        }
      }
    }
    for (let c = 0; c < L; c++) {
      const covering = [];
      for (let j = 0; j < k; j++) {
        const { arr, sMin } = starts[j], len = clue[j];
        for (let a = 0; a < arr.length; a++) {
          const s = sMin + a;
          if (s <= c && c < s + len) covering.push(arr[a]);
        }
      }
      if (covering.length === 0) add(-cells[c]);
      else add(-cells[c], ...covering);
    }
  }
  for (let y = 0; y < h; y++) { const cells = []; for (let x = 0; x < w; x++) cells.push(y * w + x + 1); encodeLine(cells, rows[y]); }
  for (let x = 0; x < w; x++) { const cells = []; for (let y = 0; y < h; y++) cells.push(y * w + x + 1); encodeLine(cells, cols[x]); }
  return { nVars, clauses };
}

function solveSAT(nVars, clauses, conflictCap, phaseHint, actHint, nCells, fixedVars) {
  // On a level-0 conflict, extract the set of fixed (unit-assumption) variables in
  // the conflict's reason graph: those fixings are jointly inconsistent.
  const extractCore = confCi => {
    const core = [];
    const seenV = new Uint8Array(nVars + 1);
    const stack = [];
    const off = cOff[confCi], len = cLen[confCi];
    for (let t = 0; t < len; t++) stack.push(Math.abs(pool[off + t]));
    while (stack.length) {
      const v = stack.pop();
      if (seenV[v]) continue;
      seenV[v] = 1;
      if (fixedVars && fixedVars.has(v)) { core.push(v); continue; }
      const rc = reason[v];
      if (rc >= 0) {
        const roff = cOff[rc], rlen = cLen[rc];
        for (let t = 0; t < rlen; t++) stack.push(Math.abs(pool[roff + t]));
      }
    }
    return core;
  };
  const V = nVars;
  const val = new Int8Array(V + 1);
  const level = new Int32Array(V + 1);
  const reason = new Int32Array(V + 1).fill(-1);
  const phase = new Int8Array(V + 1);
  const activity = new Float64Array(V + 1);
  for (let v = 1; v <= V; v++) { phase[v] = phaseHint && phaseHint[v] ? 1 : -1; activity[v] = actHint ? actHint[v] : 0; }
  const pool = [];
  const cOff = [], cLen = [], cDel = [], cLbd = [];
  const watches = new Map();
  const wlist = lit => { let a = watches.get(lit); if (!a) { a = []; watches.set(lit, a); } return a; };
  function addClause(lits, lbd) {
    const idx = cOff.length;
    cOff.push(pool.length); cLen.push(lits.length); cDel.push(0); cLbd.push(lbd || 0);
    for (const l of lits) pool.push(l);
    if (lits.length >= 2) { wlist(lits[0]).push(idx); wlist(lits[1]).push(idx); }
    return idx;
  }
  for (const c of clauses) addClause(c, 0);
  const litVal = l => { const v = val[Math.abs(l)]; return l > 0 ? v : -v; };
  const trail = [], trailLim = [];
  let qhead = 0, decLevel = 0;
  let conflicts = 0, propagations = 0;
  let varInc = 1;
  const heap = [], heapPos = new Int32Array(V + 1).fill(-1);
  const hSwap = (a, b) => { const va = heap[a], vb = heap[b]; heap[a] = vb; heap[b] = va; heapPos[va] = b; heapPos[vb] = a; };
  const hUp = i => { while (i > 0) { const par = (i - 1) >> 1; if (activity[heap[par]] >= activity[heap[i]]) break; hSwap(par, i); i = par; } };
  const hDown = i => { for (;;) { let l = i * 2 + 1, r = l + 1, m = i; if (l < heap.length && activity[heap[l]] > activity[heap[m]]) m = l; if (r < heap.length && activity[heap[r]] > activity[heap[m]]) m = r; if (m === i) break; hSwap(i, m); i = m; } };
  const hPush = v => { if (heapPos[v] >= 0) { hUp(heapPos[v]); return; } heapPos[v] = heap.length; heap.push(v); hUp(heap.length - 1); };
  const hPop = () => { const top = heap[0]; const last = heap.pop(); heapPos[top] = -1; if (heap.length) { heap[0] = last; heapPos[last] = 0; hDown(0); } return top; };
  for (let v = 1; v <= nCells; v++) hPush(v);
  function enqueue(lit, rsn) {
    const v = Math.abs(lit), want = lit > 0 ? 1 : -1;
    if (val[v] !== 0) return val[v] === want;
    val[v] = want; level[v] = decLevel; reason[v] = rsn;
    trail.push(lit);
    return true;
  }
  function propagate() {
    while (qhead < trail.length) {
      const p = trail[qhead++];
      propagations++;
      const ws = watches.get(-p);
      if (!ws) continue;
      let i = 0, j = 0;
      while (i < ws.length) {
        const ci = ws[i++];
        if (cDel[ci]) continue;
        const off = cOff[ci], len = cLen[ci];
        if (pool[off] === -p) { pool[off] = pool[off + 1]; pool[off + 1] = -p; }
        if (litVal(pool[off]) === 1) { ws[j++] = ci; continue; }
        let found = false;
        for (let t = 2; t < len; t++) {
          if (litVal(pool[off + t]) !== -1) {
            const tmp = pool[off + 1]; pool[off + 1] = pool[off + t]; pool[off + t] = tmp;
            wlist(pool[off + 1]).push(ci);
            found = true; break;
          }
        }
        if (found) continue;
        ws[j++] = ci;
        const firstVal = litVal(pool[off]);
        if (firstVal === -1) {
          while (i < ws.length) ws[j++] = ws[i++];
          ws.length = j;
          return ci;
        }
        if (!enqueue(pool[off], ci)) {
          while (i < ws.length) ws[j++] = ws[i++];
          ws.length = j;
          return ci;
        }
      }
      ws.length = j;
    }
    return -1;
  }
  function cancelUntil(lvl) {
    if (decLevel <= lvl) return;
    const target = trailLim[lvl];
    for (let i = trail.length - 1; i >= target; i--) {
      const v = Math.abs(trail[i]);
      phase[v] = val[v];
      val[v] = 0; reason[v] = -1;
      if (v <= nCells) hPush(v);
    }
    trail.length = target;
    qhead = Math.min(qhead, target);
    trailLim.length = lvl;
    decLevel = lvl;
  }
  const seen = new Uint8Array(V + 1);
  function analyze(confCi) {
    const learnt = [0];
    let pathC = 0, p = 0;
    let idx = trail.length - 1;
    let ci = confCi;
    let backLevel = 0;
    do {
      const off = cOff[ci], len = cLen[ci];
      for (let t = (p === 0 ? 0 : 1); t < len; t++) {
        const q = pool[off + t], v = Math.abs(q);
        if (!seen[v] && level[v] > 0) {
          seen[v] = 1;
          activity[v] += varInc;
          if (activity[v] > 1e100) { for (let vv = 1; vv <= V; vv++) activity[vv] *= 1e-100; varInc *= 1e-100; }
          if (heapPos[v] >= 0) hUp(heapPos[v]);
          if (level[v] >= decLevel) pathC++;
          else { learnt.push(q); if (level[v] > backLevel) backLevel = level[v]; }
        }
      }
      while (!seen[Math.abs(trail[idx--])]);
      p = trail[idx + 1];
      seen[Math.abs(p)] = 0;
      pathC--;
      ci = reason[Math.abs(p)];
    } while (pathC > 0);
    learnt[0] = -p;
    for (let t = 1; t < learnt.length; t++) seen[Math.abs(learnt[t])] = 0;
    // learnt clause minimization (sequential, sound): drop a literal whose reason
    // clause is covered by the literals kept so far.
    {
      const inLearn = new Set();
      for (const l of learnt) inLearn.add(Math.abs(l));
      const kept = [learnt[0]];
      for (let t = 1; t < learnt.length; t++) {
        const v = Math.abs(learnt[t]);
        const rc = reason[v];
        let redundant = rc >= 0;
        if (redundant) {
          const roff = cOff[rc], rlen = cLen[rc];
          for (let u = 0; u < rlen; u++) {
            const rv = Math.abs(pool[roff + u]);
            if (rv !== v && level[rv] > 0 && !inLearn.has(rv)) { redundant = false; break; }
          }
        }
        if (redundant) inLearn.delete(v);
        else kept.push(learnt[t]);
      }
      learnt.length = 0;
      for (const l of kept) learnt.push(l);
    }
    if (learnt.length > 2) {
      let mi = 1;
      for (let t = 2; t < learnt.length; t++) if (level[Math.abs(learnt[t])] > level[Math.abs(learnt[mi])]) mi = t;
      const tmp = learnt[1]; learnt[1] = learnt[mi]; learnt[mi] = tmp;
    }
    const lbdSet = new Set();
    for (const l of learnt) lbdSet.add(level[Math.abs(l)]);
    varInc *= 1 / 0.95;
    return { learnt, backLevel, lbd: lbdSet.size };
  }
  for (const c of clauses) if (c.length === 1) { if (!enqueue(c[0], -1)) return { sat: false, conflicts, propagations }; }
  let confl = propagate();
  if (confl >= 0) return { sat: false, conflicts, propagations, core: extractCore(confl) };
  const luby = i => { let k = 1; while ((1 << k) - 1 < i) k++; if (i === (1 << k) - 1) return 1 << (k - 1); return luby(i - (1 << (k - 1)) + 1); };
  let restartCount = 0, conflictsAtRestart = 0, learntCount = 0;
  while (true) {
    confl = propagate();
    if (confl >= 0) {
      conflicts++;
      if (decLevel === 0) return { sat: false, conflicts, propagations, core: extractCore(confl) };
      const { learnt, backLevel, lbd } = analyze(confl);
      cancelUntil(backLevel);
      const ci = addClause(learnt, lbd);
      learntCount++;
      enqueue(learnt[0], ci);
      if (conflicts >= conflictCap) return { sat: null, conflicts, propagations };
      if (conflicts - conflictsAtRestart >= 100 * luby(restartCount + 1)) {
        cancelUntil(0); restartCount++; conflictsAtRestart = conflicts;
      }
      if (learntCount > 20000) {
        for (let ci2 = clauses.length; ci2 < cOff.length; ci2++) {
          if (!cDel[ci2] && cLen[ci2] > 2 && cLbd[ci2] > 6) {
            let isReason = false;
            for (let t = 0; t < cLen[ci2]; t++) { const v = Math.abs(pool[cOff[ci2] + t]); if (val[v] !== 0 && reason[v] === ci2) { isReason = true; break; } }
            if (!isReason) cDel[ci2] = 1;
          }
        }
        learntCount = 0;
        for (let ci2 = clauses.length; ci2 < cOff.length; ci2++) if (!cDel[ci2]) learntCount++;
      }
    } else {
      let v = 0;
      while (heap.length) { const cand = hPop(); if (val[cand] === 0) { v = cand; break; } }
      if (v === 0) return { sat: true, val, conflicts, propagations };
      trailLim.push(trail.length);
      decLevel++;
      enqueue(phase[v] > 0 ? v : -v, -1);
    }
  }
}

// One SAT call with a given fixed-cell set (0 = free) and BP hints. Work charging is
// calibrated to measured time (1 unit ~ 13 us).
function satCall(p, satEnc, prob, fixSet, work, conflictCap, budgetUnits) {
  if (budgetUnits !== undefined) conflictCap = Math.min(conflictCap, Math.max(500, Math.floor(budgetUnits / 16)));
  const N = p.w * p.h;
  const phaseHint = new Int8Array(satEnc.nVars + 1);
  const actHint = new Float64Array(satEnc.nVars + 1);
  for (let i = 0; i < N; i++) {
    phaseHint[i + 1] = prob[i] >= 0.5 ? 1 : 0;
    actHint[i + 1] = 2 + 8 * (1 - Math.abs(prob[i] - 0.5) * 2);
  }
  for (let v = N + 1; v <= satEnc.nVars; v++) actHint[v] = 0.1;
  const cls = satEnc.clauses.slice();
  for (let i = 0; i < N; i++) {
    if (fixSet[i] === 1) cls.push([i + 1]);
    else if (fixSet[i] === 2) cls.push([-(i + 1)]);
  }
  const fixedVars = new Set();
  for (let i = 0; i < N; i++) if (fixSet[i]) fixedVars.add(i + 1);
  const r = solveSAT(satEnc.nVars, cls, conflictCap, phaseHint, actHint, N, fixedVars);
  work.n += 3000 + r.conflicts * 8 + Math.floor(r.propagations / 80);
  if (r.sat) {
    const g = new Int8Array(N);
    for (let i = 0; i < N; i++) g[i] = r.val[i + 1] === 1 ? 1 : 2;
    if (verify(p, g)) return { grid: g, sat: true };
  }
  return { grid: null, sat: r.sat, core: r.core };
}

// Core-guided unfixing: fix a candidate grid (BP/LS), and whenever SAT proves the
// fixing inconsistent at level 0, unfix the core cells (least confident first, at
// least one) and retry. Wrong confident cells are removed by proof, not by region.
function satCoreLoop(p, satEnc, prob, fixSet0, forced, work, capEnd) {
  const fixSet = fixSet0.slice();
  for (let iter = 0; iter < 800 && work.n < capEnd; iter++) {
    const r = satCall(p, satEnc, prob, fixSet, work, 25000, capEnd - work.n);
    if (r.grid) return r.grid;
    if (r.sat === null) {
      // Fixing is UP-consistent but search hit the cap: one longer run.
      const r2 = satCall(p, satEnc, prob, fixSet, work, 150000, capEnd - work.n);
      return r2.grid;
    }
    if (r.sat !== false || !r.core || !r.core.length) return null;
    const coreCells = r.core.map(v => v - 1).filter(i => !forced[i]);
    if (!coreCells.length) return null;
    coreCells.sort((a, b) => Math.abs(prob[a] - 0.5) - Math.abs(prob[b] - 0.5));
    const drop = Math.max(1, Math.ceil(coreCells.length / 3));
    for (let t = 0; t < drop; t++) fixSet[coreCells[t]] = 0;
  }
  return null;
}

function fixByThreshold(prob, forced, thr, skipMask) {
  const f = forced.slice();
  for (let i = 0; i < f.length; i++) {
    if (f[i]) continue;
    if (skipMask && skipMask[i]) continue;
    if (prob[i] > thr) f[i] = 1;
    else if (prob[i] < 1 - thr) f[i] = 2;
  }
  return f;
}

// SAT portfolio: BP-confident fixing helps some instances and poisons others (a wrong
// confident cell makes the fixed set UNSAT), so try several fixings in order: none,
// two-BP agreement, then a relaxing threshold ladder, then bad-region unfixing.
function satPortfolio(p, satEnc, probA, probB, forced, work, capEnd) {
  const N = p.w * p.h;
  const tryFix = (fixSet, prob, cap) => {
    if (work.n > capEnd) return null;
    const r = satCall(p, satEnc, prob, fixSet, work, cap, capEnd - work.n);
    return r;
  };
  // 1. No BP fixing: BP only guides phases/activities.
  let r = tryFix(forced, probA, 20000);
  if (r && r.grid) return r.grid;
  // 2. Cells both BP runs agree on confidently.
  if (probB) {
    const agree = forced.slice();
    for (let i = 0; i < N; i++) {
      if (agree[i]) continue;
      if (probA[i] > 0.99 && probB[i] > 0.99) agree[i] = 1;
      else if (probA[i] < 0.01 && probB[i] < 0.01) agree[i] = 2;
    }
    r = tryFix(agree, probA, 20000);
    if (r && r.grid) return r.grid;
  }
  // 3. Core-guided unfixing from the confident fixing.
  {
    const g = satCoreLoop(p, satEnc, probA, fixByThreshold(probA, forced, 0.995, null), forced, work, capEnd);
    if (g) return g;
  }
  // 4. Bad-line region unfixed at high threshold.
  for (const radius of [0, 1, 2, 3]) {
    r = tryFix(fixByThreshold(probA, forced, 0.995, badRegionMask(p, probA, radius)), probA, 20000);
    if (!r) return null;
    if (r.grid) return r.grid;
  }
  // 5. Longer no-fixing run.
  r = tryFix(forced, probA, 80000);
  if (r && r.grid) return r.grid;
  return null;
}

// Cells on lines the BP rounding violates (expanded by radius): the region where the
// BP basin is likely wrong, used to unfix SAT/DFS assumptions there.
function badRegionMask(p, prob, radius) {
  const { w, h, rows, cols } = p;
  const g = new Int8Array(w * h);
  for (let i = 0; i < g.length; i++) g[i] = prob[i] >= 0.5 ? 1 : 2;
  const badR = new Uint8Array(h), badC = new Uint8Array(w);
  for (let y = 0; y < h; y++) {
    if (!clueEq(lineClueOf(g.subarray(y * w, (y + 1) * w), w, v => v === 1), rows[y])) badR[y] = 1;
  }
  const col = new Int8Array(h);
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) col[y] = g[y * w + x];
    if (!clueEq(lineClueOf(col, h, v => v === 1), cols[x])) badC[x] = 1;
  }
  const expR = new Uint8Array(h), expC = new Uint8Array(w);
  for (let y = 0; y < h; y++) if (badR[y]) for (let d = -radius; d <= radius; d++) if (y + d >= 0 && y + d < h) expR[y + d] = 1;
  for (let x = 0; x < w; x++) if (badC[x]) for (let d = -radius; d <= radius; d++) if (x + d >= 0 && x + d < w) expC[x + d] = 1;
  const mask = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (expR[y] || expC[x]) mask[y * w + x] = 1;
  return mask;
}

// BP-guided decimation branching (fallback when plain fixing fails).
function decimate(p, auts, fixed, scr, work, cap, depth) {
  if (work.n > cap || depth > 5) return null;
  const prob = runBP(p, auts, fixed, 100, work, 0.5).best;
  const f2 = fixed.slice();
  for (let i = 0; i < f2.length; i++) {
    if (!f2[i]) { if (prob[i] > 0.995) f2[i] = 1; else if (prob[i] < 0.005) f2[i] = 2; }
  }
  const att = attemptDFS(p, f2, prob, scr, work, cap, auts);
  if (att.grid) return att.grid;
  // branch on the most uncertain unfixed cell
  let cell = -1, bs = Infinity;
  for (let i = 0; i < f2.length; i++) {
    if (f2[i]) continue;
    const s = Math.abs(prob[i] - 0.5);
    if (s < bs) { bs = s; cell = i; }
  }
  if (cell < 0) return null;
  const order = prob[cell] >= 0.5 ? [1, 2] : [2, 1];
  for (const v of order) {
    const f3 = f2.slice(); f3[cell] = v;
    const r = decimate(p, auts, f3, scr, work, cap, depth + 1);
    if (r) return r;
    if (work.n > cap) return null;
  }
  return null;
}

function solveInstance(p, work, cap) {
  const { w, h, rows, cols } = p;
  const N = w * h;
  const maxK = Math.max(1, ...rows.map(r => r.length), ...cols.map(c => c.length));
  const scr = makeScratch(Math.max(w, h), maxK);
  const auts = { rows: rows.map(buildAutomaton), cols: cols.map(buildAutomaton) };
  const startWork = work.n;
  const myCap = startWork + cap;

  // Stage A: exact propagation from empty.
  const grid0 = new Int8Array(N);
  let st = propagate(p, grid0, new Uint8Array(h).fill(1), new Uint8Array(w).fill(1), scr, work);
  if (st === 'solved') return grid0;
  const forced = grid0.slice();

  // Stage B: belief propagation. BP trajectories oscillate on hard instances, so keep
  // both the best-bad-line snapshot and the final state as candidates.
  const sweeps = cap < 120000 ? 50 : N <= 900 ? 140 : 220;
  const slice = frac => startWork + Math.floor(cap * frac);
  const roundedOf = prob => {
    const g = new Int8Array(N);
    for (let i = 0; i < N; i++) g[i] = prob[i] >= 0.5 ? 1 : 2;
    return g;
  };
  // Fix confident cells from a BP candidate, DFS; on a proven dead end, unfix the
  // bad-line region (lines the rounding violates, expanded by radius) and DFS again.
  const fixedOf = prob => {
    const fixed = forced.slice();
    for (let i = 0; i < N; i++) {
      if (!fixed[i]) {
        if (prob[i] > 0.995) fixed[i] = 1;
        else if (prob[i] < 0.005) fixed[i] = 2;
      }
    }
    return fixed;
  };
  const attemptCandidate = (prob, capEnd) => {
    const rounded = roundedOf(prob);
    if (verify(p, rounded)) return { grid: rounded, complete: true };
    const att = attemptDFS(p, fixedOf(prob), prob, scr, work, capEnd, auts);
    return { grid: att.grid, complete: att.complete };
  };
  const regionAttempt = (prob, capEnd) => {
    const rounded = roundedOf(prob);
    const fixed = fixedOf(prob);
    const badR = new Uint8Array(h), badC = new Uint8Array(w);
    for (let y = 0; y < h; y++) {
      if (!clueEq(lineClueOf(rounded.subarray(y * w, (y + 1) * w), w, v => v === 1), rows[y])) badR[y] = 1;
    }
    const col = new Int8Array(h);
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) col[y] = rounded[y * w + x];
      if (!clueEq(lineClueOf(col, h, v => v === 1), cols[x])) badC[x] = 1;
    }
    for (const radius of [0, 1, 2, 3]) {
      if (work.n > capEnd) break;
      const expR = new Uint8Array(h), expC = new Uint8Array(w);
      for (let y = 0; y < h; y++) if (badR[y]) for (let d = -radius; d <= radius; d++) if (y + d >= 0 && y + d < h) expR[y + d] = 1;
      for (let x = 0; x < w; x++) if (badC[x]) for (let d = -radius; d <= radius; d++) if (x + d >= 0 && x + d < w) expC[x + d] = 1;
      const f2 = fixed.slice();
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        if (expR[y] || expC[x]) f2[y * w + x] = forced[y * w + x];
      }
      const att = attemptDFS(p, f2, prob, scr, work, Math.min(capEnd, work.n + 160000), auts);
      if (att.grid) return att.grid;
    }
    return null;
  };

  const bpA = runBP(p, auts, forced, sweeps, work, 0.5);
  // Quick attempt on BP-A's best candidate first: most instances solve here.
  const completeCands = [];
  let anyIncomplete = false;
  {
    const att = attemptCandidate(bpA.candidates[0].prob, Math.min(slice(0.45), work.n + 90000));
    if (att.grid) return att.grid;
    if (att.complete) completeCands.push(bpA.candidates[0]);
    else anyIncomplete = true;
  }
  // CDCL SAT under BP-confident fixing: learns on the residual problem, decisive where
  // plain DFS explodes. Encoded lazily once, reused by later SAT stages.
  let satEnc = null;
  const getSatEnc = () => {
    if (!satEnc) { satEnc = encodeSAT(p); work.n += Math.floor(satEnc.clauses.length / 3); }
    return satEnc;
  };
  if (work.n < slice(0.6)) {
    const r = satCall(p, getSatEnc(), bpA.candidates[0].prob, forced, work, 20000, slice(0.6) - work.n);
    if (r.grid) return r.grid;
  }
  let lsSeed = (w * 1000003 + h * 9176) >>> 0;
  for (const c of rows) for (const v of c) lsSeed = (lsSeed * 31 + v) >>> 0;
  for (const c of cols) for (const v of c) lsSeed = (lsSeed * 31 + v) >>> 0;
  if (bpA.candidates[0].bad > 25 && work.n < slice(0.66)) {
    const bpD = runBP(p, auts, forced, Math.floor(sweeps * 1.5), work, 0.3);
    if (bpD.candidates[0].bad < bpA.candidates[0].bad) {
      const att = attemptCandidate(bpD.candidates[0].prob, Math.min(slice(0.66), work.n + 60000));
      if (att.grid) return att.grid;
      const ls = localSearch(p, auts, roundedOf(bpD.candidates[0].prob), work, slice(0.72), (lsSeed ^ 0x51ab) >>> 0);
      if (ls.cost === 0 && verify(p, ls.grid)) return ls.grid;
      const g = satCoreLoop(p, getSatEnc(), bpD.candidates[0].prob, ls.grid, forced, work, slice(0.78));
      if (g) return g;
    }
  }
  // Min-conflicts local search from the BP rounding, then exact residual search.
  if (work.n < slice(0.72)) {
    const ls = localSearch(p, auts, roundedOf(bpA.candidates[0].prob), work, slice(0.72), lsSeed);
    if (ls.cost === 0 && verify(p, ls.grid)) return ls.grid;
    const g = satCoreLoop(p, getSatEnc(), bpA.candidates[0].prob, ls.grid, forced, work, slice(0.8));
    if (g) return g;
    const g2 = lsResidual(p, auts, ls, bpA.candidates[0].prob, scr, work, slice(0.84));
    if (g2) return g2;
  }
  // BP without propagation-forced weights: a different trajectory/basin on hard instances.
  const bpC = runBP(p, auts, new Int8Array(N), Math.floor(sweeps * 0.8), work, 0.5);
  const allCands = [...bpA.candidates.slice(1), ...bpC.candidates].sort((a, b) => a.bad - b.bad);
  const seenBad = new Set([bpA.candidates[0].bad]);
  const cands = allCands.filter(c => (seenBad.has(c.bad) ? false : (seenBad.add(c.bad), true)));
  // Pass 1: direct attempts only (fix confident + DFS), small per-candidate budget so
  // every candidate gets a chance before any one of them burns the slice.
  for (let ci = 0; ci < cands.length; ci++) {
    if (work.n > slice(0.74)) break;
    const att = attemptCandidate(cands[ci].prob, Math.min(slice(0.74), work.n + 70000));
    if (att.grid) return att.grid;
    if (att.complete) completeCands.push(cands[ci]);
    else anyIncomplete = true;
  }
  // Second local search from the BP-C basin.
  if (work.n < slice(0.88)) {
    const ls = localSearch(p, auts, roundedOf(bpC.candidates[0].prob), work, slice(0.88), (lsSeed ^ 0x9e3779b9) >>> 0);
    if (ls.cost === 0 && verify(p, ls.grid)) return ls.grid;
    const g = satCoreLoop(p, getSatEnc(), bpC.candidates[0].prob, ls.grid, forced, work, slice(0.93));
    if (g) return g;
  }
  // Pass 1.5: SAT portfolio across both BP basins.
  if (work.n < slice(0.96)) {
    const g = satPortfolio(p, getSatEnc(), bpA.candidates[0].prob, bpC.candidates[0].prob, forced, work, slice(0.96));
    if (g) return g;
  }
  // Pass 2: if DFS exploded, BP decimation branching (re-runs BP under branched cells).
  if (anyIncomplete && work.n <= slice(0.95)) {
    const r = decimate(p, auts, forced, scr, work, slice(0.95), 0);
    if (r) return r;
  }
  // Pass 3: for candidates proven dead under their fixed cells, unfix the bad-line
  // region first, then least-confident fixed cells in batches.
  for (const c of completeCands) {
    if (work.n > slice(0.97)) break;
    const prob = c.prob;
    const grid = regionAttempt(prob, slice(0.97));
    if (grid) return grid;
    const fixed = fixedOf(prob);
    const bpFixed = [];
    for (let i = 0; i < N; i++) if (fixed[i] && !forced[i]) bpFixed.push(i);
    bpFixed.sort((a, b) => Math.abs(prob[a] - 0.5) - Math.abs(prob[b] - 0.5));
    for (const batch of [120, 400, 1000]) {
      if (work.n > slice(0.97)) break;
      const f2 = fixed.slice();
      for (let j = 0; j < Math.min(batch, bpFixed.length); j++) f2[bpFixed[j]] = 0;
      const att = attemptDFS(p, f2, prob, scr, work, Math.min(slice(0.97), work.n + 120000), auts);
      if (att.grid) return att.grid;
      if (!att.complete) break;
    }
  }

  // Stronger damping trajectory as a further basin.
  if (work.n <= slice(0.98)) {
    const bpB = runBP(p, auts, forced, Math.floor(sweeps * 0.8), work, 0.7);
    const att = attemptCandidate(bpB.candidates[0].prob, slice(0.98));
    if (att.grid) return att.grid;
    if (att.complete) {
      const grid = regionAttempt(bpB.candidates[0].prob, slice(0.99));
      if (grid) return grid;
    }
  }

  // Stage F: BP decimation branching from propagation-forced cells only.
  if (work.n <= myCap) {
    const r = decimate(p, auts, forced, scr, work, myCap, 0);
    if (r) return r;
  }

  // Stage G: pure exact DFS from forced cells (small instances / BP failure).
  if (work.n <= myCap) {
    const att = attemptDFS(p, forced, bpA.best, scr, work, myCap, auts);
    if (att.grid) return att.grid;
  }

  // Stage H: long SAT run with only propagation-forced cells fixed.
  if (work.n < myCap) {
    const r = satCall(p, getSatEnc(), bpA.best, forced, work, 200000, myCap - work.n);
    if (r.grid) return r.grid;
  }

  // Fallback: best BP rounding (format-valid; earns 0 unless it happens to satisfy).
  return roundedOf(bpA.best);
}

function writeSolution(id, p, grid) {
  const rowsOut = [];
  for (let y = 0; y < p.h; y++) {
    let s = '';
    for (let x = 0; x < p.w; x++) s += grid[y * p.w + x] === 1 ? '#' : '.';
    rowsOut.push(s);
  }
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), rowsOut.join('\n') + '\n');
}

function main() {
  const ids = readdirSync(IN).sort();
  const items = [];
  for (const id of ids) {
    try {
      const p = parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
      if (p.w > 0 && p.h > 0) items.push({ id, p });
    } catch { /* unreadable instance: cannot answer in format without its size */ }
  }
  // Smallest instances first (they solve cheaply), with area-weighted fair-share
  // caps so the large tier keeps deep-search budget. Deterministic work budget
  // calibrated to measured time: worst set near 27 s locally under the 60 s wall.
  items.sort((a, b) => (a.p.w * a.p.h - b.p.w * b.p.h) || (a.id < b.id ? -1 : 1));
  const work = { n: 0 };
  const GLOBAL_CAP = 1500000;
  const suffixN = new Array(items.length + 1).fill(0);
  for (let i = items.length - 1; i >= 0; i--) suffixN[i] = suffixN[i + 1] + items[i].p.w * items[i].p.h;
  for (let ii = 0; ii < items.length; ii++) {
    const { id, p } = items[ii];
    const N = p.w * p.h;
    let grid = null;
    try {
      const remaining = GLOBAL_CAP - work.n;
      const left = items.length - ii;
      let cap;
      if (remaining <= 0) cap = 25000;
      else {
        cap = Math.floor(remaining * 2.2 * N / Math.max(1, suffixN[ii]));
        cap = Math.min(cap, remaining - 50000 * (left - 1));
        cap = Math.max(50000, Math.min(remaining, cap));
      }
      grid = solveInstance(p, work, cap);
    } catch {
      grid = null;
    }
    if (!grid) {
      grid = new Int8Array(N).fill(2);
    }
    writeSolution(id, p, grid);
  }
}

main();
